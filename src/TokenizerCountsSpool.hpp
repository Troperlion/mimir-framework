#pragma once
#include "Tokenizer.hpp"
#include "Sha256.hpp"
#include "TokenizerPreparationCache.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <queue>
#include <stdexcept>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

// Completed block counts live in sorted disk runs, never a growing RAM map.
// Multi-pass 32-way merging uses one current word per input run. The global
// dictionary is streamed directly into the durable BPE index.
class TokenizerCountsSpool {
    using Path = std::filesystem::path;
    struct Run {
        Path path;
        uint64_t start, entries, bytes;
    };
    Path path_;
    std::fstream out_;
    uint64_t end_ = 8;
    static void require(bool ok, const char *error) {
        if (!ok)
            throw std::runtime_error(std::string("Tokenizer counts spool: ") + error);
    }
    static void number(std::ostream &out, uint64_t n) {
        std::array<char, 8> bytes{};
        for (size_t i = 0; i < 8; ++i)
            bytes[i] = static_cast<char>((n >> (i * 8)) & 255);
        out.write(bytes.data(), 8);
        require(bool(out), "write failed");
    }
    static uint64_t number(std::istream &in) {
        std::array<unsigned char, 8> bytes{};
        in.read(reinterpret_cast<char *>(bytes.data()), 8);
        require(bool(in), "truncated run header");
        uint64_t n = 0;
        for (size_t i = 0; i < 8; ++i)
            n |= static_cast<uint64_t>(bytes[i]) << (i * 8);
        return n;
    }
    static std::string digest(SHA256 &hash) {
        std::string result(SHA256::DIGEST_SIZE, '\0');
        hash.final(reinterpret_cast<unsigned char *>(result.data()));
        return result;
    }
    struct Writer {
        std::ostream &out;
        uint64_t start, entries = 0, bytes = 0;
        SHA256 hash;
        explicit Writer(std::ostream &stream)
            : out(stream), start(static_cast<uint64_t>(stream.tellp())) {
            hash.init();
            number(out, 0);
            number(out, 0);
        }
        void add(const std::string &word, size_t frequency) {
            std::string encoded;
            encoded.reserve(word.size() + 16);
            auto append = [&](uint64_t n) {
                for (size_t i = 0; i < 8; ++i)
                    encoded.push_back(static_cast<char>((n >> (i * 8)) & 255));
            };
            append(word.size());
            encoded += word;
            append(frequency);
            out.write(encoded.data(), encoded.size());
            require(bool(out), "write failed");
            hash.update(reinterpret_cast<const unsigned char *>(encoded.data()),
                        static_cast<unsigned>(encoded.size()));
            ++entries;
            bytes += encoded.size();
        }
        uint64_t finish() {
            const auto checksum = digest(hash);
            out.write(checksum.data(), checksum.size());
            require(bool(out), "write failed");
            const auto end = out.tellp();
            out.seekp(start);
            number(out, entries);
            number(out, bytes);
            out.seekp(end);
            require(bool(out), "header write failed");
            return static_cast<uint64_t>(end);
        }
    };
    struct Reader {
        std::ifstream in;
        uint64_t left, bytes = 0, expected;
        SHA256 hash;
        std::string word, previous;
        size_t frequency = 0;
        explicit Reader(const Run &run)
            : in(run.path, std::ios::binary), left(run.entries), expected(run.bytes) {
            require(bool(in), "cannot read run");
            in.seekg(run.start + 16);
            hash.init();
        }
        bool next() {
            if (!left) {
                require(bytes == expected, "invalid run size");
                std::string checksum(SHA256::DIGEST_SIZE, '\0');
                in.read(checksum.data(), checksum.size());
                require(bool(in) && checksum == digest(hash), "run checksum mismatch");
                return false;
            }
            std::array<char, 8> encoded{};
            auto read_number = [&] {
                in.read(encoded.data(), 8);
                require(bool(in), "truncated count");
                hash.update(reinterpret_cast<const unsigned char *>(encoded.data()), 8);
                bytes += 8;
                uint64_t n = 0;
                for (size_t i = 0; i < 8; ++i)
                    n |= static_cast<uint64_t>(static_cast<unsigned char>(encoded[i])) << (i * 8);
                return n;
            };
            const auto n = read_number();
            require(n > 0 && n <= 16 * 1024 * 1024 && n <= expected, "invalid word size");
            word.resize(n);
            in.read(word.data(), n);
            require(bool(in), "truncated word");
            hash.update(reinterpret_cast<const unsigned char *>(word.data()),
                        static_cast<unsigned>(n));
            bytes += n;
            const auto f = read_number();
            require(f > 0 && f <= SIZE_MAX && bytes <= expected, "invalid frequency");
            frequency = static_cast<size_t>(f);
            require(previous.empty() || previous < word, "unsorted/duplicate run word");
            previous = word;
            --left;
            return true;
        }
    };
    static Run read_run(std::ifstream &input, const Path &path, uint64_t &cursor, uint64_t end) {
        require(end - cursor >= 48, "truncated run");
        input.seekg(cursor);
        const auto entries = number(input), bytes = number(input);
        require(entries > 0 && bytes <= end - cursor - 48 && entries <= bytes / 17,
                "invalid run bounds");
        Run run{path, cursor, entries, bytes};
        cursor += 16 + bytes + SHA256::DIGEST_SIZE;
        return run;
    }
    static void merge(const std::vector<Run> &runs, std::ostream &out) {
        struct Item {
            std::string word;
            size_t index, frequency;
        };
        auto order = [](const Item &a, const Item &b) { return a.word > b.word; };
        std::priority_queue<Item, std::vector<Item>, decltype(order)> heap(order);
        std::vector<std::unique_ptr<Reader>> readers;
        for (const auto &run : runs) {
            readers.push_back(std::make_unique<Reader>(run));
            if (readers.back()->next())
                heap.push({readers.back()->word, readers.size() - 1, readers.back()->frequency});
        }
        Writer writer(out);
        while (!heap.empty()) {
            const auto word = heap.top().word;
            size_t sum = 0;
            while (!heap.empty() && heap.top().word == word) {
                const auto item = heap.top();
                heap.pop();
                require(sum <= SIZE_MAX - item.frequency, "frequency overflow");
                sum += item.frequency;
                auto &reader = *readers[item.index];
                if (reader.next())
                    heap.push({reader.word, item.index, reader.frequency});
            }
            writer.add(word, sum);
        }
        writer.finish();
    }

  public:
    TokenizerCountsSpool(Path path, uint64_t committed) : path_(std::move(path)) {
        if (committed) {
            require(std::filesystem::exists(path_) &&
                        std::filesystem::file_size(path_) >= committed && committed >= 8,
                    "missing/truncated committed data; reset preparation buffer");
            std::ifstream input(path_, std::ios::binary);
            std::array<char, 8> magic{};
            input.read(magic.data(), 8);
            require(std::string(magic.data(), 8) == "MIMCNT01", "invalid spool format");
            input.close();
            std::filesystem::resize_file(path_, committed);
            end_ = committed;
        } else {
            // A new source journal invalidates all previously derived runs even
            // when its eventual byte length happens to match an older journal.
            std::error_code ec;
            std::filesystem::remove(path_.string() + ".reduction", ec);
            std::ofstream initial(path_, std::ios::binary | std::ios::trunc);
            initial.write("MIMCNT01", 8);
            require(bool(initial), "cannot create spool");
        }
        out_.open(path_, std::ios::binary | std::ios::in | std::ios::out);
        require(bool(out_), "cannot open spool");
        out_.seekp(end_);
    }
    uint64_t position() const { return end_; }
    void append(const Tokenizer::BPECounts &counts) {
        if (counts.empty())
            return;
        std::vector<const Tokenizer::BPECounts::value_type *> sorted;
        sorted.reserve(counts.size());
        for (const auto &item : counts)
            sorted.push_back(&item);
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto *a, const auto *b) { return a->first < b->first; });
        Writer writer(out_);
        for (const auto *item : sorted)
            writer.add(item->first, item->second);
        end_ = writer.finish();
    }
    void sync() {
        out_.flush();
        require(bool(out_), "flush failed");
#ifdef _WIN32
        const auto fd = ::_wopen(path_.c_str(), _O_RDWR | _O_BINARY);
        require(fd >= 0, "cannot sync spool");
        const bool ok = ::_commit(fd) == 0;
        ::_close(fd);
#else
        const auto fd = ::open(path_.c_str(), O_RDONLY);
        require(fd >= 0, "cannot sync spool");
        const bool ok = ::fsync(fd) == 0;
        ::close(fd);
#endif
        require(ok, "sync failed");
#ifndef _WIN32
        const auto parent = path_.parent_path().empty() ? Path(".") : path_.parent_path();
        const auto directory = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        require(directory >= 0, "cannot sync spool directory");
        const bool directory_ok = ::fsync(directory) == 0;
        ::close(directory);
        require(directory_ok, "directory sync failed");
#endif
    }
    void discard() {
        out_.close();
        // Call only after a committed ready snapshot: its tokenizer no longer
        // depends on the frequency journal or reduction scratch files.
        std::error_code ec;
        for (const auto &suffix :
             {"", ".merge0", ".merge1", ".reduction", ".reduction.tmp", ".reduction.lock"})
            std::filesystem::remove(path_.string() + suffix, ec);
    }
    // Reductions commit whole output groups. An interrupted group is truncated;
    // completed groups and passes are reused, while the original journal stays intact.
    void visitCounts(const std::function<void(const std::string &, size_t)> &visit,
                     const std::function<void(size_t)> &progress = {},
                     const std::function<void(size_t)> &begin = {}) {
        sync();
        TokenizerPreparationCache cache(path_.string() + ".reduction");
        Tokenizer dummy;
        Tokenizer::BPECounts unused;
        json state;
        std::string reason;
        const auto identity = std::to_string(end_);
        const bool restored = cache.load(identity, state, unused, reason);
        if (!restored)
            state = {{"identity", identity}, {"source", path_.string()},
                     {"source_end", end_},   {"pass", 0},
                     {"cursor", 8},          {"target_end", 8},
                     {"groups", 0}};
        if (end_ == 8) {
            if (begin)
                begin(0);
            return;
        }
        for (;;) {
            const Path source = state.at("source").get<std::string>();
            const auto source_end = state.at("source_end").get<uint64_t>();
            const auto pass = state.at("pass").get<size_t>();
            std::ifstream input(source, std::ios::binary);
            require(bool(input), "missing reduction input");
            uint64_t probe = 8;
            const auto only = read_run(input, source, probe, source_end);
            if (probe == source_end) {
                if (begin)
                    begin(static_cast<size_t>(only.entries));
                Reader reader(only);
                while (reader.next())
                    visit(reader.word, reader.frequency);
                return;
            }
            const Path target = path_.string() + ".merge" + std::to_string(pass % 2);
            uint64_t cursor = state.at("cursor").get<uint64_t>();
            uint64_t target_end = state.at("target_end").get<uint64_t>();
            size_t groups = state.at("groups").get<size_t>();
            if (target_end == 8) {
                std::ofstream initial(target, std::ios::binary | std::ios::trunc);
                initial.write("MIMCNT01", 8);
                require(bool(initial), "cannot create reduction output");
            } else {
                require(std::filesystem::exists(target) &&
                            std::filesystem::file_size(target) >= target_end,
                        "missing committed reduction output");
                std::filesystem::resize_file(target, target_end);
            }
            std::fstream merged(target, std::ios::binary | std::ios::in | std::ios::out);
            merged.seekp(target_end);
            while (cursor < source_end) {
                std::vector<Run> runs;
                while (cursor < source_end && runs.size() < 32)
                    runs.push_back(read_run(input, source, cursor, source_end));
                merge(runs, merged);
                ++groups;
                merged.flush();
                require(bool(merged), "merge write failed");
                target_end = static_cast<uint64_t>(merged.tellp());
                syncPath(target);
                state["cursor"] = cursor;
                state["target_end"] = target_end;
                state["groups"] = groups;
                cache.save(state, dummy, {});
                if (progress)
                    progress(groups);
            }
            merged.close();
            require(!merged.fail(), "merge close failed");
            state["source"] = target.string();
            state["source_end"] = target_end;
            state["pass"] = pass + 1;
            state["cursor"] = 8;
            state["target_end"] = 8;
            state["groups"] = 0;
            cache.save(state, dummy, {});
        }
    }
    void loadCounts(Tokenizer::BPECounts &counts,
                    const std::function<void(size_t)> &progress = {}) {
        Tokenizer::BPECounts result;
        visitCounts(
            [&](const std::string &word, size_t frequency) { result.emplace(word, frequency); },
            progress);
        counts = std::move(result);
    }
    static void syncPath(const Path &path) {
#ifdef _WIN32
        const auto fd = ::_wopen(path.c_str(), _O_RDWR | _O_BINARY);
        require(fd >= 0, "cannot sync file");
        const bool ok = ::_commit(fd) == 0;
        ::_close(fd);
#else
        const auto fd = ::open(path.c_str(), O_RDONLY);
        require(fd >= 0, "cannot sync file");
        const bool ok = ::fsync(fd) == 0;
        ::close(fd);
#endif
        require(ok, "sync failed");
    }
};
