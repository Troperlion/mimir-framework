#include "test_utils.hpp"
#include "TextTokenCache.hpp"
#include "Sha256.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>

namespace {
namespace fs = std::filesystem;
void write(const fs::path &p, const std::string &text) {
    std::ofstream out(p, std::ios::binary);
    out.write(text.data(), text.size());
}
std::string sanitize(const std::string &raw) {
    std::string out;
    for (size_t i = 0; i < raw.size();) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c < 128) {
            out.push_back(raw[i++]);
            continue;
        }
        size_t n = (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 0;
        bool valid = n && i + n <= raw.size();
        for (size_t j = 1; valid && j < n; ++j)
            valid = (static_cast<unsigned char>(raw[i + j]) & 0xc0) == 0x80;
        if (valid) {
            out.append(raw, i, n);
            i += n;
        } else {
            out.append("\xef\xbf\xbd");
            ++i;
        }
    }
    return out;
}
std::vector<int> read(Mimir::TextTokenCache::Reader &reader, size_t seq, int pad) {
    std::vector<int> result;
    for (;;) {
        const auto before = reader.tellToken();
        auto window = reader.nextWindow(seq, pad);
        if (window.empty())
            break;
        const size_t used = size_t(reader.tellToken() - before);
        result.insert(result.end(), window.begin(), window.begin() + used);
    }
    return result;
}
}
int main() {
    const fs::path root = fs::temp_directory_path() / "mimir-text-token-cache-test";
    fs::remove_all(root);
    fs::create_directories(root);
    Tokenizer tokenizer(512);
    tokenizer.addSpecialToken("<SENTENCE WITH SPACE>");
    const std::string base_text =
        "Le chat dort. L'arbre peut-être, qu'elle joue!\n<USER> café ÉTÉ\t<SENTENCE WITH SPACE> fin. " +
        std::string("invalid:") + char(0xe2) + "x" + char(0x80) + " 🌍\n";
    tokenizer.ensureVocabFromText(sanitize(base_text));
    const std::string text = base_text + " overlong:" + std::string("\xc0\x80") +
                             " surrogate:" + std::string("\xed\xa0\x80") + " end";
    const auto expected = tokenizer.tokenize(sanitize(text));
    // Lexical state must survive every byte boundary, including UTF-8 and special tokens.
    for (size_t chunk : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(31), size_t(256)}) {
        Tokenizer::StreamState state;
        std::vector<int> ids{tokenizer.getBosId()};
        for (size_t i = 0; i < text.size();) {
            const size_t n = std::min(chunk, text.size() - i);
            tokenizer.tokenizeChunk(std::string_view(text).substr(i, n), i + n == text.size(),
                                    state, [&](int id) {
                                        ids.push_back(id);
                                        return true;
                                    });
            i += n;
        }
        ids.push_back(tokenizer.getEosId());
        TASSERT_TRUE(ids == expected);
    }
    const std::string natural = "Le chat dort. L'arbre peut-être <SENTENCE WITH SPACE> café 🌍";
    const auto natural_ids = tokenizer.tokenize(natural);
    for (size_t limit = 0; limit < natural_ids.size() + 3; ++limit) {
        const auto ids = tokenizer.tokenizeLimited(natural, limit);
        TASSERT_TRUE(ids ==
                     std::vector<int>(natural_ids.begin(),
                                      natural_ids.begin() + std::min(limit, natural_ids.size())));
    }
    TASSERT_TRUE(tokenizer.tokenizeLimited("", 2) == tokenizer.tokenize(""));
    // Revision tracks content, not just vocabulary size; copies retain identity.
    Tokenizer copy = tokenizer;
    TASSERT_TRUE(copy.revision() == tokenizer.revision());
    auto serialized = tokenizer.to_json();
    copy.from_json(serialized);
    TASSERT_TRUE(copy.revision() != tokenizer.revision());
    const auto previous = copy.revision();
    copy.addToken("newlexeme");
    TASSERT_TRUE(copy.revision() != previous);
    const fs::path source = root / "source.txt";
    write(source, text);
    Mimir::TextTokenCache cache(tokenizer, root / "cache", 17);
    auto reader = cache.open(source, sha256(text));
    TASSERT_TRUE(reader->stats().integrity_bytes_read == text.size());
    auto first = reader->nextWindow(5, tokenizer.getPadId());
    TASSERT_TRUE(std::equal(first.begin(), first.end(), expected.begin()));
    const uint64_t cached = reader->cachedTokens();
    TASSERT_TRUE(!reader->complete());
    const auto offset = reader->tellToken();
    reader.reset();
    // Reopen an interrupted builder: prefix stays committed and does not get retokenized.
    reader = cache.open(source, sha256(text));
    TASSERT_TRUE(reader->stats().cache_hits == 1 && reader->stats().integrity_bytes_read == 0);
    TASSERT_TRUE(reader->cachedTokens() == cached);
    reader->seekToken(offset);
    const auto suffix = read(*reader, 7, tokenizer.getPadId());
    TASSERT_TRUE(suffix == std::vector<int>(expected.begin() + offset, expected.end()));
    TASSERT_TRUE(reader->complete() && reader->exhausted());
    reader.reset();
    reader = cache.open(source, sha256(text));
    TASSERT_TRUE(read(*reader, 9, tokenizer.getPadId()) == expected);
    TASSERT_TRUE(reader->stats().cache_hits == 1 && reader->stats().source_bytes_read == 0);
    reader->seekToken(3);
    auto middle = reader->nextWindow(4, tokenizer.getPadId());
    TASSERT_TRUE(middle == std::vector<int>(expected.begin() + 3, expected.begin() + 7));
    reader.reset();
    // Commit/reopen at single-byte source chunks: incomplete UTF-8 and the
    // legacy sanitizer's overlong/surrogate bytes must survive JSON metadata.
    Mimir::TextTokenCache byte_cache(tokenizer, root / "byte-cache", 1);
    std::vector<int> recovered;
    uint64_t resume_at = 0;
    for (;;) {
        auto partial = byte_cache.open(source, sha256(text));
        partial->seekToken(resume_at);
        auto item = partial->nextWindow(1, tokenizer.getPadId());
        if (item.empty())
            break;
        recovered.push_back(item.front());
        resume_at = partial->tellToken();
    }
    TASSERT_TRUE(recovered == expected);
    // A same-size source edit invalidates the warm cache and is checked against the manifest.
    std::string changed = text;
    changed[0] = 'U';
    write(source, changed);
    bool rejected = false;
    try {
        cache.open(source, sha256(text));
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("SHA-256 mismatch") != std::string::npos;
    }
    TASSERT_TRUE(rejected);
    write(source, text);
    reader = cache.open(source, sha256(text));
    TASSERT_TRUE(read(*reader, 11, 0) == expected);
    reader.reset();
    // Uncommitted tails are discarded; truncated committed data causes safe reconstruction.
    fs::path binary;
    for (const auto &e : fs::directory_iterator(root / "cache"))
        if (e.path().extension() == ".tokens")
            binary = e.path();
    {
        std::ofstream out(binary, std::ios::binary | std::ios::app);
        out << "uncommitted tail";
    }
    reader = cache.open(source, sha256(text));
    TASSERT_TRUE(read(*reader, 5, 0) == expected);
    reader.reset();
    fs::resize_file(binary, 4);
    reader = cache.open(source, sha256(text));
    TASSERT_TRUE(reader->stats().cache_hits == 0);
    TASSERT_TRUE(read(*reader, 5, 0) == expected);
    reader.reset();
    // Persisted block checksums reject silent token corruption, even an in-vocabulary ID.
    {
        std::fstream io(binary, std::ios::binary | std::ios::in | std::ios::out);
        io.seekp(0);
        const char altered = 0;
        io.write(&altered, 1);
    }
    reader = cache.open(source, sha256(text));
    rejected = false;
    try {
        reader->nextWindow(5, 0);
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("checksum mismatch") != std::string::npos;
    }
    TASSERT_TRUE(rejected);
    reader.reset();
    // A subword-only vocabulary must not be consumed through the word path.
    // The same stream encoder serves disk cache and bounded natural prompts.
    Tokenizer subwords(1024);
    subwords.addSpecialToken("<USER>");
    subwords.addSpecialToken("<SENTENCE WITH SPACE>");
    const std::string bpe_text =
        "Bonjour le chat dort. L'arbre peut-être, qu'elle joue!\n<USER> café ÉTÉ\t<SENTENCE WITH SPACE> fin. 🌍";
    subwords.learnBPEFromCorpus({bpe_text, bpe_text}, 12);
    TASSERT_TRUE(subwords.isBPEEnabled() && !subwords.hasToken("bonjour"));
    const auto bpe_expected = subwords.tokenizeBPE(bpe_text);
    const auto lossy_words = subwords.tokenize(bpe_text);
    TASSERT_TRUE(std::count(lossy_words.begin(), lossy_words.end(), subwords.getUnkId()) > 0);
    TASSERT_TRUE(std::count(bpe_expected.begin(), bpe_expected.end(), subwords.getUnkId()) == 0);
    for (size_t chunk : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(31), size_t(256)}) {
        Tokenizer::StreamState state;
        std::vector<int> ids{subwords.getBosId()};
        for (size_t i = 0; i < bpe_text.size();) {
            const size_t n = std::min(chunk, bpe_text.size() - i);
            subwords.tokenizeChunk(
                std::string_view(bpe_text).substr(i, n), i + n == bpe_text.size(), state,
                [&](int id) {
                    ids.push_back(id);
                    return true;
                },
                true, true);
            i += n;
        }
        ids.push_back(subwords.getEosId());
        TASSERT_TRUE(ids == bpe_expected);
    }
    // Invalid UTF-8 still follows the historical sanitizer before subword encoding.
    const std::string bpe_invalid =
        bpe_text + " " + std::string("\xc0\x80\xed\xa0\x80") + char(0xe2) + "x";
    const auto invalid_expected = subwords.tokenizeBPE(sanitize(bpe_invalid));
    Tokenizer::StreamState invalid_state;
    std::vector<int> invalid_ids{subwords.getBosId()};
    for (size_t i = 0; i < bpe_invalid.size(); ++i)
        subwords.tokenizeChunk(
            std::string_view(bpe_invalid).substr(i, 1), i + 1 == bpe_invalid.size(), invalid_state,
            [&](int id) {
                invalid_ids.push_back(id);
                return true;
            },
            true, true);
    invalid_ids.push_back(subwords.getEosId());
    TASSERT_TRUE(invalid_ids == invalid_expected);
    for (size_t limit = 0; limit < bpe_expected.size() + 3; ++limit) {
        const auto ids = subwords.tokenizeLimited(bpe_text, limit, true);
        TASSERT_TRUE(ids ==
                     std::vector<int>(bpe_expected.begin(),
                                      bpe_expected.begin() + std::min(limit, bpe_expected.size())));
    }
    const fs::path bpe_source = root / "bpe-source.txt";
    write(bpe_source, bpe_text);
    const fs::path shared_cache = root / "shared-modes";
    Mimir::TextTokenCache word_cache(subwords, shared_cache, 17, false);
    auto word_reader = word_cache.open(bpe_source, sha256(bpe_text));
    TASSERT_TRUE(read(*word_reader, 5, 0) == lossy_words);
    word_reader.reset();
    Mimir::TextTokenCache bpe_cache(subwords, shared_cache, 17, true);
    auto bpe_reader = bpe_cache.open(bpe_source, sha256(bpe_text));
    TASSERT_TRUE(bpe_reader->stats().cache_hits == 0); // Existing words cache is incompatible.
    TASSERT_TRUE(read(*bpe_reader, 5, 0) == bpe_expected);
    bpe_reader.reset();
    bpe_reader = bpe_cache.open(bpe_source, sha256(bpe_text));
    TASSERT_TRUE(bpe_reader->stats().cache_hits == 1 &&
                 bpe_reader->stats().integrity_bytes_read == 0);
    TASSERT_TRUE(read(*bpe_reader, 7, 0) == bpe_expected &&
                 bpe_reader->stats().source_bytes_read == 0);
    bpe_reader.reset();
    size_t mode_files = 0;
    for (const auto &entry : fs::directory_iterator(shared_cache))
        mode_files += entry.path().extension() == ".tokens";
    TASSERT_TRUE(mode_files == 2);
    Mimir::TextTokenCache byte_bpe_cache(subwords, root / "byte-bpe", 1, true);
    std::vector<int> bpe_recovered;
    uint64_t bpe_resume = 0;
    for (;;) {
        auto partial = byte_bpe_cache.open(bpe_source, sha256(bpe_text));
        partial->seekToken(bpe_resume);
        auto item = partial->nextWindow(1, 0);
        if (item.empty())
            break;
        bpe_recovered.push_back(item.front());
        bpe_resume = partial->tellToken();
    }
    TASSERT_TRUE(bpe_recovered == bpe_expected);
    // Different tokenizers cannot reuse cached IDs.
    Mimir::TextTokenCache other(copy, root / "cache", 17);
    reader = other.open(source, sha256(text));
    TASSERT_TRUE(reader->stats().cache_hits == 0);
    reader.reset();
    fs::remove_all(root);
    std::cout
        << "TEXT_TOKEN_CACHE_OK word/BPE streaming parity, no unknown collapse, mode isolation, bounded windows, warm reuse, interrupted resume, source/tokenizer invalidation, checksums\n";
}
