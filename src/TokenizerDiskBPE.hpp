#pragma once
// Included by Tokenizer.cpp: shares the exact UTF-8 splitting and merge rules.
#include "TokenizerCountsSpool.hpp"
#include "TokenizerMemoryBudget.hpp"
#include <sqlite3.h>

namespace tokenizer_disk {
struct Database {
    sqlite3 *db = nullptr;
    explicit Database(const std::string &path) {
        const auto result =
            sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr);
        if (result != SQLITE_OK) {
            const std::string error = db ? sqlite3_errmsg(db) : "open failed";
            if (db)
                sqlite3_close(db);
            db = nullptr;
            throw std::runtime_error("BPE database: " + error);
        }
        sqlite3_busy_timeout(db, 1000);
    }
    ~Database() {
        if (db)
            sqlite3_close(db);
    }
    void sql(const char *text) {
        if (sqlite3_exec(db, text, nullptr, nullptr, nullptr) != SQLITE_OK)
            throw std::runtime_error(std::string("BPE database: ") + sqlite3_errmsg(db));
    }
};
struct Statement {
    sqlite3_stmt *stmt = nullptr;
    Database &owner;
    Statement(Database &db, const char *text) : owner(db) {
        if (sqlite3_prepare_v2(db.db, text, -1, &stmt, nullptr) != SQLITE_OK)
            throw std::runtime_error(std::string("BPE statement: ") + sqlite3_errmsg(db.db));
    }
    ~Statement() { sqlite3_finalize(stmt); }
    void integer(int index, int64_t value) { check(sqlite3_bind_int64(stmt, index, value)); }
    void blob(int index, const std::string &value) {
        check(sqlite3_bind_blob(stmt, index, value.data(), static_cast<int>(value.size()),
                                SQLITE_TRANSIENT));
    }
    void check(int code) {
        if (code != SQLITE_OK)
            throw std::runtime_error(std::string("BPE statement: ") + sqlite3_errmsg(owner.db));
    }
    bool next() {
        const int code = sqlite3_step(stmt);
        if (code == SQLITE_ROW)
            return true;
        if (code == SQLITE_DONE)
            return false;
        check(code);
        return false;
    }
    void run() {
        if (next())
            throw std::runtime_error("BPE statement: unexpected row");
        reset();
    }
    void reset() {
        check(sqlite3_reset(stmt));
        check(sqlite3_clear_bindings(stmt));
    }
    int64_t number(int column) { return sqlite3_column_int64(stmt, column); }
    std::string bytes(int column) {
        const auto *p = static_cast<const char *>(sqlite3_column_blob(stmt, column));
        const auto n = sqlite3_column_bytes(stmt, column);
        return n ? std::string(p, n) : std::string{};
    }
};
using Pair = std::pair<uint32_t, uint32_t>;
std::string encode(const std::vector<uint32_t> &pieces) {
    std::string bytes;
    bytes.reserve(pieces.size() * 4);
    for (auto piece : pieces)
        for (unsigned i = 0; i < 4; ++i)
            bytes.push_back(static_cast<char>(piece >> (i * 8)));
    return bytes;
}
std::vector<uint32_t> decode(const std::string &bytes) {
    if (bytes.size() % 4)
        throw std::runtime_error("BPE database: invalid word pieces");
    std::vector<uint32_t> pieces;
    pieces.reserve(bytes.size() / 4);
    for (size_t offset = 0; offset < bytes.size(); offset += 4) {
        uint32_t value = 0;
        for (unsigned i = 0; i < 4; ++i)
            value |= uint32_t(static_cast<unsigned char>(bytes[offset + i])) << (i * 8);
        if (!value)
            throw std::runtime_error("BPE database: invalid symbol ID");
        pieces.push_back(value);
    }
    return pieces;
}
// Sorted packed keys use 8 bytes/pair; no node allocations per occurrence.
std::vector<uint64_t> pairKeys(const std::vector<uint32_t> &pieces) {
    std::vector<uint64_t> result;
    if (pieces.empty())
        return result;
    result.reserve(pieces.size() - 1);
    for (size_t i = 0; i + 1 < pieces.size(); ++i)
        result.push_back((uint64_t(pieces[i]) << 32) | pieces[i + 1]);
    std::sort(result.begin(), result.end());
    return result;
}
Pair unpackPair(uint64_t key) { return {uint32_t(key >> 32), uint32_t(key)}; }
int64_t consumePair(const std::vector<uint64_t> &pairs, size_t &cursor, uint64_t key) {
    const auto begin = cursor;
    while (cursor < pairs.size() && pairs[cursor] == key)
        ++cursor;
    return static_cast<int64_t>(cursor - begin);
}
void applyPair(std::vector<uint32_t> &pieces, uint32_t a, uint32_t b, uint32_t merged) {
    size_t out = 0;
    for (size_t i = 0; i < pieces.size();) {
        if (i + 1 < pieces.size() && pieces[i] == a && pieces[i + 1] == b) {
            pieces[out++] = merged;
            i += 2;
        } else
            pieces[out++] = pieces[i++];
    }
    pieces.resize(out);
}
}

size_t
Tokenizer::learnBPEFromSpool(TokenizerCountsSpool &counts, const std::string &path,
                             const std::string &input_identity, int num_merges, int threads,
                             const std::function<void(const std::string &, size_t)> &committed) {
    using namespace tokenizer_disk;
    if (num_merges < 0 || threads < 0 || threads > 64)
        throw std::invalid_argument("Invalid disk BPE merge/thread budget");
    TokenizerMemoryBudget::ReleaseOnExit release_heap;
    const size_t thread_count = TokenizerMemoryBudget::workers(
        threads ? size_t(threads) : std::max<size_t>(1, std::thread::hardware_concurrency()));
    // Preparation and indexing stream scalar IDs on the caller. Start workers
    // only when a merge has words to transform, and release them before return.
    std::unique_ptr<BPEParallelExecutor> executor;
    std::cerr << "[BPE disque] low-memory workers=" << thread_count << " (requested=" << threads
              << ") cache=8 MiB blocks<=256 words / 256 KiB decoded; commits<=64 blocks / ~1s"
              << std::endl;
    Database db(path);
    // Bounded page cache, disk temporary indexes, and full transaction durability.
    // SQLite rolls back a killed batch; cursor, words, pair counts and tokenizer
    // are always committed in the same transaction.
    db.sql(
        "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA temp_store=FILE; PRAGMA mmap_size=0; PRAGMA threads=1; PRAGMA cache_spill=ON; PRAGMA foreign_keys=ON;");
    db.sql(
        ("PRAGMA cache_size=-" + std::to_string(TokenizerMemoryBudget::sqlite_cache_kib)).c_str());
    db.sql("CREATE TABLE IF NOT EXISTS meta(id INTEGER PRIMARY KEY, value BLOB NOT NULL);");
    const auto identity =
        sha256("disk-bpe-v1:" + input_identity + ":" + std::to_string(counts.position()) + ":" +
               std::to_string(num_merges) + ":" + to_json().dump());
    json state;
    {
        Statement read(db, "SELECT value FROM meta WHERE id=1");
        if (read.next())
            state = json::parse(read.bytes(0));
    }
    if (state.is_null() || state.value("identity", std::string{}) != identity) {
        db.sql(
            "BEGIN IMMEDIATE; DELETE FROM meta; DROP TABLE IF EXISTS postings; DROP TABLE IF EXISTS pairs; DROP TABLE IF EXISTS words; DROP TABLE IF EXISTS symbols; DROP TABLE IF EXISTS rules;");
        db.sql(
            "CREATE TABLE symbols(id INTEGER PRIMARY KEY, symbol BLOB NOT NULL UNIQUE, kind INTEGER NOT NULL);"
            "CREATE TABLE words(id INTEGER PRIMARY KEY, frequency INTEGER NOT NULL, pieces BLOB NOT NULL);"
            "CREATE TABLE pairs(a INTEGER NOT NULL,b INTEGER NOT NULL,n INTEGER NOT NULL CHECK(typeof(n)='integer' AND n>=0),PRIMARY KEY(a,b)) WITHOUT ROWID;"
            "CREATE INDEX best_pair ON pairs(n DESC);"
            "CREATE TABLE postings(a INTEGER NOT NULL,b INTEGER NOT NULL,word INTEGER NOT NULL,PRIMARY KEY(a,b,word)) WITHOUT ROWID;"
            "CREATE TABLE rules(a INTEGER NOT NULL,b INTEGER NOT NULL,PRIMARY KEY(a,b)) WITHOUT ROWID;");
        state = {{"identity", identity}, {"phase", "prepare"}, {"imported", 0},
                 {"words", 0},           {"cursor", 0},        {"learned", 0}};
    } else {
        Statement tokenizer(db, "SELECT value FROM meta WHERE id=2");
        if (!tokenizer.next())
            throw std::runtime_error("BPE database: missing tokenizer state");
        from_json(json::parse(tokenizer.bytes(0)));
        db.sql("BEGIN IMMEDIATE;");
        std::cerr << "[BPE disque] reprise phase=" << state.at("phase")
                  << " mots=" << state.at("imported") << " curseur=" << state.at("cursor")
                  << " fusions=" << state.at("learned") << std::endl;
    }
    Statement save(
        db,
        "INSERT INTO meta(id,value) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET value=excluded.value");
    Statement save_tokenizer(
        db,
        "INSERT INTO meta(id,value) VALUES(2,?) ON CONFLICT(id) DO UPDATE SET value=excluded.value");
    bool first_checkpoint = true;
    size_t pending_blocks = 0;
    auto last_commit = std::chrono::steady_clock::now(), last_report = last_commit;
    std::function<void()> before_commit = [] {};
    auto checkpoint = [&](const std::string &phase, size_t cursor, bool force = false) {
        const bool phase_changed = state.at("phase") != phase;
        state["phase"] = phase;
        state["cursor"] = cursor;
        const auto now = std::chrono::steady_clock::now();
        const bool commit = first_checkpoint || force || phase_changed || cursor == 0 ||
                            ++pending_blocks >= TokenizerMemoryBudget::bpe_commit_max_blocks ||
                            now - last_commit >= std::chrono::milliseconds(
                                                     TokenizerMemoryBudget::bpe_commit_interval_ms);
        if (commit) {
            // Work buffers stay small. Several blocks share one durable commit,
            // avoiding a disk barrier and rewriting hot pages for every 256 words.
            before_commit();
            if (first_checkpoint || phase_changed || cursor == 0) {
                save_tokenizer.blob(1, to_json().dump());
                save_tokenizer.run();
            }
            save.blob(1, state.dump());
            save.run();
            db.sql("COMMIT;");
            first_checkpoint = false;
            pending_blocks = 0;
            last_commit = std::chrono::steady_clock::now();
            if (committed)
                committed(phase, cursor);
            db.sql("BEGIN IMMEDIATE;");
        }
        if (now - last_report >= std::chrono::seconds(2)) {
            std::cerr << "[BPE disque] phase=" << phase << " curseur=" << cursor
                      << " fusions=" << state.at("learned") << "/" << num_merges << std::endl;
            last_report = now;
        }
    };
    // Establish the identity before starting a potentially long reduction.
    checkpoint(state.at("phase").get<std::string>(), state.at("cursor").get<size_t>());
    if (state.at("phase") == "done") {
        db.sql("COMMIT;");
        return state.at("imported").get<size_t>();
    }
    std::vector<std::string> symbols(1);
    std::unordered_map<std::string, uint32_t> symbol_ids;
    {
        Statement read(db, "SELECT id,symbol FROM symbols ORDER BY id");
        while (read.next()) {
            if (read.number(0) != int64_t(symbols.size()))
                throw std::runtime_error("BPE database: inconsistent symbol IDs");
            symbols.push_back(read.bytes(1));
            symbol_ids.emplace(symbols.back(), uint32_t(symbols.size() - 1));
        }
    }
    Statement add_symbol(db, "INSERT INTO symbols(id,symbol,kind) VALUES(?,?,?)");
    auto symbol_id = [&](const std::string &symbol, int kind) {
        auto found = symbol_ids.find(symbol);
        if (found != symbol_ids.end())
            return found->second;
        if (symbols.size() > UINT32_MAX)
            throw std::runtime_error("BPE database: too many symbols");
        const auto id = uint32_t(symbols.size());
        symbols.push_back(symbol);
        symbol_ids.emplace(symbol, id);
        add_symbol.integer(1, id);
        add_symbol.blob(2, symbol);
        add_symbol.integer(3, kind);
        add_symbol.run();
        return id;
    };
    Statement insert_word(db, "INSERT INTO words(id,frequency,pieces) VALUES(?,?,?)");
    std::vector<std::pair<std::pair<std::string, std::string>, int>> ordered(bpeMerges.begin(),
                                                                             bpeMerges.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        return a.second != b.second ? a.second < b.second : a.first < b.first;
    });
    if (state.at("phase") == "prepare") {
        struct Input {
            std::string word;
            size_t frequency;
        };
        std::vector<Input> block;
        size_t block_bytes = 0, seen = 0;
        const auto skip = state.at("imported").get<size_t>();
        std::unique_ptr<TokenizerScanProgress> preparing;
        auto flush = [&] {
            if (block.empty())
                return;
            for (const auto &item : block) {
                if (item.frequency > size_t(INT64_MAX))
                    throw std::overflow_error("BPE frequency exceeds disk integer range");
                if (!isBpeWord(item.word)) {
                    symbol_id(item.word, 1);
                    continue;
                }
                std::vector<uint32_t> ids;
                ids.reserve(item.word.size());
                // Convert directly to IDs, keeping at most one temporary symbol
                // string instead of a vector of strings for every input byte.
                forEachInitialBpeSymbol(item.word, [&](const std::string &piece) {
                    ids.push_back(symbol_id(piece, 0));
                });
                for (const auto &rule : ordered) {
                    const auto a = symbol_ids.find(rule.first.first),
                               b = symbol_ids.find(rule.first.second);
                    const auto merged = mergeBpeSymbols(rule.first.first, rule.first.second);
                    if (a != symbol_ids.end() && b != symbol_ids.end() && vocab.count(merged)) {
                        // Insert may rehash symbol_ids, so preserve the input IDs.
                        const auto left = a->second, right = b->second;
                        applyPair(ids, left, right, symbol_id(merged, 2));
                    }
                }
                const auto id = state.at("words").get<size_t>() + 1;
                state["words"] = id;
                insert_word.integer(1, int64_t(id));
                insert_word.integer(2, int64_t(item.frequency));
                insert_word.blob(3, encode(ids));
                insert_word.run();
            }
            state["imported"] = seen;
            checkpoint("prepare", seen);
            block.clear();
            block_bytes = 0;
            preparing->update(seen, thread_count);
        };
        counts.visitCounts(
            [&](const std::string &word, size_t frequency) {
                if (seen < skip) {
                    ++seen;
                    return;
                }
                if (!block.empty() &&
                    block_bytes + word.size() > TokenizerMemoryBudget::bpe_source_bytes)
                    flush();
                ++seen;
                block.push_back({word, frequency});
                block_bytes += word.size();
                if (block.size() >= TokenizerMemoryBudget::bpe_block_words ||
                    block_bytes >= TokenizerMemoryBudget::bpe_source_bytes)
                    flush();
            },
            [&](size_t groups) {
                if (committed)
                    committed("reduce", groups);
                if (groups == 1 || groups % 64 == 0)
                    std::cerr << "[BPE disque] réduction groupe=" << groups << std::endl;
            },
            [&](size_t total) {
                preparing = std::make_unique<TokenizerScanProgress>(
                    total, thread_count, "BPE disque préparation", "tokens", "threads");
                preparing->update(skip, thread_count);
            });
        flush();
        checkpoint("prepare", seen, true);
        preparing->finish();
        // Same vocabulary insertion order and capacity semantics as RAM BPE.
        Statement units(db, "SELECT symbol FROM symbols WHERE kind=? ORDER BY symbol");
        for (int kind : {1, 0}) {
            units.integer(1, kind);
            while (units.next()) {
                if (vocab.size() >= maxVocab)
                    setMaxVocab(vocab.size() + 1);
                addToken(units.bytes(0));
            }
            units.reset();
        }
        if (num_merges)
            setMaxVocab(std::max(maxVocab, vocab.size() + size_t(num_merges)));
        checkpoint("index", 0);
    }
    Statement delta(
        db, "INSERT INTO pairs(a,b,n) VALUES(?,?,?) ON CONFLICT(a,b) DO UPDATE SET n=n+excluded.n");
    // Negative deltas use UPDATE: an INSERT with a negative value would violate
    // CHECK before SQLite reaches its conflict handler.
    Statement subtract(db, "UPDATE pairs SET n=n-? WHERE a=? AND b=?");
    Statement post_add(db, "INSERT OR IGNORE INTO postings(a,b,word) VALUES(?,?,?)");
    Statement post_remove(db, "DELETE FROM postings WHERE a=? AND b=? AND word=?");
    Statement remove_selected(db, "DELETE FROM postings WHERE a=? AND b=? AND word>? AND word<=?");
    Pair active_pair{0, 0};
    // Common pair totals are shared by millions of words. Coalesce their deltas
    // before touching the on-disk count/index, with a fixed bound on the map.
    std::unordered_map<uint64_t, int64_t> pending_pairs;
    pending_pairs.reserve(TokenizerMemoryBudget::bpe_pending_pairs);
    auto flush_pairs = [&] {
        for (const auto &entry : pending_pairs) {
            const auto pair = unpackPair(entry.first);
            const auto amount = entry.second;
            if (amount > 0) {
                delta.integer(1, pair.first);
                delta.integer(2, pair.second);
                delta.integer(3, amount);
                delta.run();
            }
            if (amount < 0) {
                subtract.integer(1, -amount);
                subtract.integer(2, pair.first);
                subtract.integer(3, pair.second);
                subtract.run();
            }
        }
        pending_pairs.clear();
    };
    before_commit = flush_pairs;
    auto update = [&](Pair pair, int64_t diff, int64_t frequency, int64_t word, bool was,
                      bool now) {
        if (diff && (frequency <= 0 || std::abs(diff) > INT64_MAX / frequency))
            throw std::overflow_error("BPE pair count overflow");
        if (diff) {
            const auto amount = diff * frequency;
            const auto key = (uint64_t(pair.first) << 32) | pair.second;
            auto &accumulated = pending_pairs[key];
            if ((amount > 0 && accumulated > INT64_MAX - amount) ||
                (amount < 0 && accumulated < INT64_MIN - amount))
                throw std::overflow_error("BPE accumulated pair count overflow");
            accumulated += amount;
            if (pending_pairs.size() >= TokenizerMemoryBudget::bpe_pending_pairs)
                flush_pairs();
        }
        if (was != now && !(was && !now && pair == active_pair)) {
            auto &post = now ? post_add : post_remove;
            post.integer(1, pair.first);
            post.integer(2, pair.second);
            post.integer(3, word);
            post.run();
        }
    };
    struct Word {
        int64_t id, frequency;
        std::vector<uint32_t> pieces;
    };
    auto read_block = [&](const char *query, uint32_t a = 0, uint32_t b = 0) {
        Statement read(db, query);
        read.integer(1, state.at("cursor").get<int64_t>());
        if (a) {
            read.integer(2, a);
            read.integer(3, b);
        }
        std::vector<Word> block;
        size_t bytes = 0;
        while (block.size() < TokenizerMemoryBudget::bpe_block_words &&
               bytes < TokenizerMemoryBudget::bpe_decoded_bytes && read.next()) {
            auto data = read.bytes(2);
            if (!block.empty() && bytes + data.size() > TokenizerMemoryBudget::bpe_decoded_bytes)
                break;
            bytes += data.size();
            block.push_back({read.number(0), read.number(1), tokenizer_disk::decode(data)});
        }
        return block;
    };
    if (state.at("phase") == "index") {
        TokenizerScanProgress indexing(state.at("words").get<size_t>(), 1, "BPE disque indexation",
                                       "mots", "réduction");
        for (;;) {
            auto block = read_block(
                "SELECT id,frequency,pieces FROM words WHERE id>? ORDER BY id LIMIT 256");
            if (block.empty())
                break;
            for (const auto &word : block) {
                const auto pairs = pairKeys(word.pieces);
                for (size_t cursor = 0; cursor < pairs.size();) {
                    const auto key = pairs[cursor];
                    const auto n = consumePair(pairs, cursor, key);
                    update(unpackPair(key), n, word.frequency, word.id, false, true);
                }
            }
            checkpoint("index", size_t(block.back().id));
            indexing.update(size_t(block.back().id), 1);
        }
        checkpoint("index", state.at("cursor").get<size_t>(), true);
        indexing.finish();
        Statement add_rule(db, "INSERT OR IGNORE INTO rules(a,b) VALUES(?,?)");
        for (const auto &rule : ordered) {
            const auto a = symbol_ids.find(rule.first.first),
                       b = symbol_ids.find(rule.first.second);
            if (a != symbol_ids.end() && b != symbol_ids.end()) {
                add_rule.integer(1, a->second);
                add_rule.integer(2, b->second);
                add_rule.run();
            }
        }
        checkpoint("choose", 0);
    }
    Statement write_word(db, "UPDATE words SET pieces=? WHERE id=?");
    TokenizerScanProgress merging(size_t(num_merges), thread_count, "BPE disque étude", "fusions",
                                  "threads");
    while (true) {
        if (state.at("phase") == "choose") {
            if (state.at("learned").get<size_t>() >= size_t(num_merges))
                break;
            int64_t maximum = 0;
            {
                Statement best(
                    db,
                    "SELECT n FROM pairs p WHERE n>=2 AND NOT EXISTS(SELECT 1 FROM rules r WHERE r.a=p.a AND r.b=p.b) ORDER BY n DESC LIMIT 1");
                if (best.next())
                    maximum = best.number(0);
            }
            if (!maximum)
                break;
            Pair pair;
            {
                Statement best(
                    db,
                    "SELECT p.a,p.b FROM pairs p JOIN symbols a ON a.id=p.a JOIN symbols b ON b.id=p.b WHERE n=? AND NOT EXISTS(SELECT 1 FROM rules r WHERE r.a=p.a AND r.b=p.b) ORDER BY a.symbol,b.symbol LIMIT 1");
                best.integer(1, maximum);
                if (!best.next())
                    throw std::runtime_error("BPE database: missing best pair");
                pair = {uint32_t(best.number(0)), uint32_t(best.number(1))};
            }
            const std::pair<std::string, std::string> text_pair{symbols.at(pair.first),
                                                                symbols.at(pair.second)};
            const auto merged = mergeBpeSymbols(text_pair.first, text_pair.second);
            addToken(merged);
            if (!vocab.count(merged))
                break;
            int rank = 0;
            for (const auto &rule : bpeMerges)
                rank = std::max(rank, rule.second + 1);
            bpeMerges[text_pair] = rank;
            state["a"] = pair.first;
            state["b"] = pair.second;
            state["merged"] = symbol_id(merged, 2);
            {
                Statement rule(db, "INSERT INTO rules(a,b) VALUES(?,?)");
                rule.integer(1, pair.first);
                rule.integer(2, pair.second);
                rule.run();
            }
            checkpoint("apply", 0);
        }
        const auto a = state.at("a").get<uint32_t>(), b = state.at("b").get<uint32_t>(),
                   merged = state.at("merged").get<uint32_t>();
        active_pair = {a, b};
        auto block = read_block(
            "SELECT w.id,w.frequency,w.pieces FROM postings p JOIN words w ON w.id=p.word WHERE p.word>? AND p.a=? AND p.b=? ORDER BY p.word LIMIT 256",
            a, b);
        if (!block.empty()) {
            std::vector<std::vector<uint32_t>> changed(block.size());
            if (!executor)
                executor = std::make_unique<BPEParallelExecutor>(thread_count);
            executor->forEach(block.size(), [&](size_t index) {
                changed[index] = block[index].pieces;
                applyPair(changed[index], a, b, merged);
            });
            for (size_t i = 0; i < block.size(); ++i) {
                const auto &word = block[i];
                // Reduce one word at a time. Previous code retained tree nodes
                // for all pairs of all words in the block, including unchanged pairs.
                const auto before = pairKeys(word.pieces), after = pairKeys(changed[i]);
                size_t old_cursor = 0, new_cursor = 0;
                while (old_cursor < before.size() || new_cursor < after.size()) {
                    const auto key = old_cursor == before.size()
                                         ? after[new_cursor]
                                         : (new_cursor == after.size()
                                                ? before[old_cursor]
                                                : std::min(before[old_cursor], after[new_cursor]));
                    const auto old_count = consumePair(before, old_cursor, key),
                               new_count = consumePair(after, new_cursor, key);
                    if (old_count != new_count)
                        update(unpackPair(key), new_count - old_count, word.frequency, word.id,
                               old_count > 0, new_count > 0);
                }
                write_word.blob(1, encode(changed[i]));
                write_word.integer(2, word.id);
                write_word.run();
            }
            // Every selected posting in this cursor range was processed. Delete
            // it in one indexed range operation rather than one statement/word.
            remove_selected.integer(1, a);
            remove_selected.integer(2, b);
            remove_selected.integer(3, state.at("cursor").get<int64_t>());
            remove_selected.integer(4, block.back().id);
            remove_selected.run();
            checkpoint("apply", size_t(block.back().id));
        } else {
            checkpoint("apply", state.at("cursor").get<size_t>(), true);
            state["learned"] = state.at("learned").get<size_t>() + 1;
            db.sql("DELETE FROM pairs WHERE n=0;");
            checkpoint("choose", 0);
            merging.update(state.at("learned").get<size_t>(), thread_count);
            std::cerr << "[BPE disque] fusion " << state.at("learned") << "/" << num_merges
                      << " vocab=" << vocab.size() << std::endl;
        }
    }
    merging.finish(false);
    bpeReady = true;
    revision_ = nextTokenizerRevision();
    checkpoint("done", 0);
    db.sql("COMMIT;");
    return state.at("imported").get<size_t>();
}
