#include "TextTokenCache.hpp"
#include "Sha256.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Mimir {
namespace {
namespace fs = std::filesystem;
using json = nlohmann::json;
constexpr int cache_version = 1;
json sourceIdentity(const fs::path &path) {
    json result = {{"bytes", fs::file_size(path)},
                   {"mtime", std::to_string(fs::last_write_time(path).time_since_epoch().count())}};
#if defined(__unix__) || defined(__APPLE__)
    struct stat value{};
    if (::stat(path.c_str(), &value) != 0)
        throw std::runtime_error("Cannot stat text source: " + path.string());
    result["device"] = uint64_t(value.st_dev);
    result["inode"] = uint64_t(value.st_ino);
#if defined(__APPLE__)
    result["ctime"] = std::to_string(value.st_ctimespec.tv_sec) + ":" +
                      std::to_string(value.st_ctimespec.tv_nsec);
#else
    result["ctime"] =
        std::to_string(value.st_ctim.tv_sec) + ":" + std::to_string(value.st_ctim.tv_nsec);
#endif
#endif
    return result;
}
std::string hexDigest(SHA256 &hash) {
    unsigned char digest[SHA256::DIGEST_SIZE];
    hash.final(digest);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char value : digest)
        out << std::setw(2) << unsigned(value);
    return out.str();
}
std::vector<unsigned char> encodeTokens(const std::vector<int> &ids) {
    if (ids.size() > std::numeric_limits<size_t>::max() / 4)
        throw std::length_error("Token block too large");
    std::vector<unsigned char> bytes(ids.size() * 4);
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t value = uint32_t(ids[i]);
        for (unsigned byte = 0; byte < 4; ++byte)
            bytes[4 * i + byte] = static_cast<unsigned char>(value >> (8 * byte));
    }
    return bytes;
}
}

struct TextTokenCache::Reader::Impl {
    const Tokenizer &tokenizer;
    fs::path source, data_path, metadata_path;
    json identity, metadata;
    size_t block_bytes;
    bool use_bpe;
    uint64_t cursor = 0, source_offset = 0, count = 0;
    bool done = false;
    Tokenizer::StreamState lexical;
    Stats counters;
    std::ifstream source_stream, data_stream;
    std::vector<int> loaded;
    uint64_t loaded_begin = 0;
#if defined(__unix__) || defined(__APPLE__)
    int lock_descriptor = -1;
#endif

    Impl(const Tokenizer &tok, const fs::path &path, const fs::path &directory, size_t chunk,
         const std::string &tokenizer_identity, const std::string &checksum, bool bpe)
        : tokenizer(tok), source(path), block_bytes(chunk), use_bpe(bpe) {
        if (!checksum.empty() &&
            (checksum.size() != 64 ||
             checksum.find_first_not_of("0123456789abcdef") != std::string::npos))
            throw std::invalid_argument("TextTokenCache: invalid expected SHA-256");
        fs::create_directories(directory);
        const auto canonical = fs::canonical(source).string();
        identity = {{"source", canonical},
                    {"state", sourceIdentity(source)},
                    {"tokenizer", tokenizer_identity},
                    {"expected_sha256", checksum}};
        // Word-mode keeps its established cache identity. BPE has a distinct
        // encoding version, so existing lossy whole-word IDs can never be reused.
        if (use_bpe)
            identity["tokenization"] = "bpe-v1";
        const std::string key = sha256(canonical + "\n" + tokenizer_identity + "\n" + checksum +
                                       (use_bpe ? "\ntokenization=bpe-v1" : ""));
        data_path = directory / (key + ".tokens");
        metadata_path = directory / (key + ".json");
#if defined(__unix__) || defined(__APPLE__)
        const fs::path lock_path = directory / (key + ".lock");
        lock_descriptor = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        if (lock_descriptor < 0 || ::flock(lock_descriptor, LOCK_EX) != 0) {
            if (lock_descriptor >= 0)
                ::close(lock_descriptor);
            lock_descriptor = -1;
            throw std::runtime_error("Cannot lock text token cache: " + lock_path.string());
        }
#endif
        try {
            bool reusable = false;
            try {
                std::ifstream input(metadata_path);
                if (input) {
                    input >> metadata;
                    const uint64_t tokens = metadata.at("tokens").get<uint64_t>();
                    const uint64_t committed_bytes = tokens * 4;
                    const uint64_t offset = metadata.at("source_offset").get<uint64_t>();
                    reusable = metadata.at("version") == cache_version &&
                               metadata.at("identity") == identity &&
                               tokens <= std::numeric_limits<uint64_t>::max() / 4 &&
                               fs::exists(data_path) &&
                               fs::file_size(data_path) >= committed_bytes &&
                               offset <= identity["state"]["bytes"].get<uint64_t>() &&
                               metadata.at("blocks").is_array();
                    uint64_t covered = 0;
                    if (reusable)
                        for (const auto &block : metadata.at("blocks")) {
                            if (block.at("begin").get<uint64_t>() != covered ||
                                block.at("count").get<uint64_t>() > tokens - covered) {
                                reusable = false;
                                break;
                            }
                            covered += block.at("count").get<uint64_t>();
                        }
                    reusable = reusable && covered == tokens;
                    if (reusable) {
                        count = tokens;
                        source_offset = offset;
                        done = metadata.at("complete").get<bool>();
                        const auto &state = metadata.at("lexical");
                        const auto restore = [&](const char *key) {
                            const auto bytes = state.at(key).get<std::vector<unsigned char>>();
                            return std::string(bytes.begin(), bytes.end());
                        };
                        lexical.pending = restore("pending");
                        lexical.word = restore("word");
                        lexical.utf8_pending = restore("utf8_pending");
                        if (lexical.word.size() > 16 * 1024 * 1024 ||
                            lexical.pending.size() > block_bytes + 1024 * 1024 ||
                            lexical.utf8_pending.size() > 3)
                            reusable = false;
                    }
                    if (reusable && fs::file_size(data_path) != committed_bytes)
                        fs::resize_file(data_path, committed_bytes);
                }
            } catch (const std::exception &) {
                reusable = false;
            }
            if (reusable)
                ++counters.cache_hits;
            else {
                if (!checksum.empty()) {
                    std::ifstream input(source, std::ios::binary);
                    if (!input)
                        throw std::runtime_error("Cannot open text source: " + source.string());
                    SHA256 hash;
                    hash.init();
                    std::array<char, 65536> buffer;
                    while (input) {
                        input.read(buffer.data(), buffer.size());
                        const auto bytes = input.gcount();
                        if (bytes) {
                            hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                                        unsigned(bytes));
                            counters.integrity_bytes_read += uint64_t(bytes);
                        }
                    }
                    if (!input.eof())
                        throw std::runtime_error("Cannot hash text source: " + source.string());
                    if (hexDigest(hash) != checksum)
                        throw std::runtime_error("Indexed dataset SHA-256 mismatch: " +
                                                 source.string());
                    if (sourceIdentity(source) != identity["state"])
                        throw std::runtime_error(
                            "Text source changed during SHA-256 verification: " + source.string());
                }
                source_offset = count = 0;
                done = false;
                lexical = {};
                metadata = {
                    {"version", cache_version}, {"identity", identity}, {"blocks", json::array()}};
                std::ofstream clear(data_path, std::ios::binary | std::ios::trunc);
                if (!clear)
                    throw std::runtime_error("Cannot create text token cache: " +
                                             data_path.string());
                clear.close();
                std::vector<int> initial;
                if (tokenizer.getBosId() >= 0 && tokenizer.getEosId() >= 0)
                    initial.push_back(tokenizer.getBosId());
                append(initial);
                save();
            }
        } catch (...) {
            unlock();
            throw;
        }
    }
    ~Impl() { unlock(); }
    void unlock() {
#if defined(__unix__) || defined(__APPLE__)
        if (lock_descriptor >= 0) {
            ::flock(lock_descriptor, LOCK_UN);
            ::close(lock_descriptor);
            lock_descriptor = -1;
        }
#endif
    }
    void save() {
        metadata["tokens"] = count;
        metadata["source_offset"] = source_offset;
        metadata["complete"] = done;
        const auto bytes = [](const std::string &value) {
            return std::vector<unsigned char>(value.begin(), value.end());
        };
        metadata["lexical"] = {{"pending", bytes(lexical.pending)},
                               {"word", bytes(lexical.word)},
                               {"utf8_pending", bytes(lexical.utf8_pending)}};
        const fs::path temporary = metadata_path.string() + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out)
                throw std::runtime_error("Cannot write text token cache metadata: " +
                                         temporary.string());
            out << metadata.dump();
            out.flush();
            if (!out)
                throw std::runtime_error("Cannot commit text token cache metadata: " +
                                         temporary.string());
        }
        std::error_code error;
        fs::rename(temporary, metadata_path, error);
        if (error)
            throw std::runtime_error("Cannot publish text token cache metadata: " +
                                     error.message());
    }
    void append(const std::vector<int> &ids) {
        if (ids.empty())
            return;
        const auto bytes = encodeTokens(ids);
        std::ofstream out(data_path, std::ios::binary | std::ios::app);
        if (!out)
            throw std::runtime_error("Cannot append text token cache: " + data_path.string());
        out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        out.flush();
        if (!out)
            throw std::runtime_error("Cannot commit text token cache: " + data_path.string());
        metadata["blocks"].push_back({{"begin", count},
                                      {"count", ids.size()},
                                      {"sha256", sha256(bytes.data(), bytes.size())}});
        count += ids.size();
    }
    void build() {
        if (done)
            return;
        if (sourceIdentity(source) != identity["state"])
            throw std::runtime_error("Text source changed during tokenization: " + source.string());
        if (!source_stream.is_open()) {
            source_stream.open(source, std::ios::binary);
            if (!source_stream)
                throw std::runtime_error("Cannot open text source: " + source.string());
            source_stream.seekg(std::streamoff(source_offset));
        }
        std::vector<char> bytes(block_bytes);
        source_stream.read(bytes.data(), std::streamsize(bytes.size()));
        const auto read = source_stream.gcount();
        if (read == 0 && !source_stream.eof())
            throw std::runtime_error("Cannot read text source: " + source.string());
        const uint64_t new_offset = source_offset + uint64_t(read);
        const bool final = new_offset == identity["state"]["bytes"].get<uint64_t>();
        if (new_offset > identity["state"]["bytes"].get<uint64_t>())
            throw std::runtime_error("Text source grew during tokenization");
        std::vector<int> ids;
        ids.reserve(size_t(read) / 2 + 1);
        tokenizer.tokenizeChunk(
            std::string_view(bytes.data(), size_t(read)), final, lexical,
            [&](int id) {
                ids.push_back(id);
                return true;
            },
            true, use_bpe);
        if (final && tokenizer.getBosId() >= 0 && tokenizer.getEosId() >= 0)
            ids.push_back(tokenizer.getEosId());
        append(ids);
        source_offset = new_offset;
        done = final;
        counters.source_bytes_read += uint64_t(read);
        counters.tokenized_bytes += uint64_t(read);
        if (sourceIdentity(source) != identity["state"])
            throw std::runtime_error("Text source changed during tokenization: " + source.string());
        save();
    }
    void ensure(uint64_t target) {
        while (count < target && !done)
            build();
    }
    void load(uint64_t position) {
        if (!loaded.empty() && position >= loaded_begin && position - loaded_begin < loaded.size())
            return;
        const auto &blocks = metadata.at("blocks");
        size_t lo = 0, hi = blocks.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (blocks[mid].at("begin").get<uint64_t>() <= position)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (!lo)
            throw std::runtime_error("Token cache has no block for requested position");
        const auto &block = blocks[lo - 1];
        loaded_begin = block.at("begin").get<uint64_t>();
        const uint64_t elements = block.at("count").get<uint64_t>();
        if (elements > std::numeric_limits<size_t>::max() / 4 ||
            position - loaded_begin >= elements)
            throw std::runtime_error("Invalid token cache block");
        std::vector<unsigned char> bytes(size_t(elements) * 4);
        if (!data_stream.is_open())
            data_stream.open(data_path, std::ios::binary);
        data_stream.clear();
        data_stream.seekg(std::streamoff(loaded_begin * 4));
        data_stream.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size()));
        if (size_t(data_stream.gcount()) != bytes.size() ||
            sha256(bytes.data(), bytes.size()) != block.at("sha256").get<std::string>())
            throw std::runtime_error("Text token cache block checksum mismatch: " +
                                     data_path.string() + " (remove this cache to rebuild)");
        loaded.resize(size_t(elements));
        for (size_t i = 0; i < loaded.size(); ++i) {
            uint32_t value = 0;
            for (unsigned byte = 0; byte < 4; ++byte)
                value |= uint32_t(bytes[i * 4 + byte]) << (8 * byte);
            if (value >= tokenizer.getVocabSize())
                throw std::runtime_error("Text token cache ID outside vocabulary");
            loaded[i] = int(value);
        }
    }
};

TextTokenCache::TextTokenCache(const Tokenizer &tokenizer, fs::path directory, size_t block_bytes,
                               bool use_bpe)
    : tokenizer_(tokenizer), directory_(std::move(directory)), block_bytes_(block_bytes),
      use_bpe_(use_bpe), tokenizer_identity_(sha256(tokenizer.to_json().dump())),
      tokenizer_revision_(tokenizer.revision()) {
    if (block_bytes < 1 || block_bytes > 16 * 1024 * 1024)
        throw std::invalid_argument("TextTokenCache block_bytes must be in [1,16 MiB]");
}
std::unique_ptr<TextTokenCache::Reader> TextTokenCache::open(const fs::path &path,
                                                             const std::string &checksum) const {
    if (tokenizer_.revision() != tokenizer_revision_)
        throw std::runtime_error("TextTokenCache: tokenizer changed; create a new cache reader");
    return std::unique_ptr<Reader>(new Reader(std::make_unique<Reader::Impl>(
        tokenizer_, path, directory_, block_bytes_, tokenizer_identity_, checksum, use_bpe_)));
}
TextTokenCache::Reader::Reader(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TextTokenCache::Reader::~Reader() = default;
TextTokenCache::Reader::Reader(Reader &&) noexcept = default;
TextTokenCache::Reader &TextTokenCache::Reader::operator=(Reader &&) noexcept = default;
std::vector<int> TextTokenCache::Reader::nextWindow(size_t sequence, int pad) {
    if (!sequence || sequence > std::numeric_limits<uint64_t>::max() - impl_->cursor)
        throw std::invalid_argument("Invalid text window length");
    if (sourceIdentity(impl_->source) != impl_->identity["state"])
        throw std::runtime_error("Text source changed while reading cached windows: " +
                                 impl_->source.string());
    impl_->ensure(impl_->cursor + sequence);
    if (impl_->cursor >= impl_->count)
        return {};
    const uint64_t available = std::min<uint64_t>(sequence, impl_->count - impl_->cursor);
    std::vector<int> ids(sequence, pad);
    for (size_t written = 0; written < size_t(available);) {
        impl_->load(impl_->cursor);
        const size_t offset = size_t(impl_->cursor - impl_->loaded_begin);
        const size_t n = std::min(size_t(available) - written, impl_->loaded.size() - offset);
        std::copy_n(impl_->loaded.begin() + offset, n, ids.begin() + written);
        impl_->cursor += n;
        written += n;
    }
    return ids;
}
void TextTokenCache::Reader::seekToken(uint64_t offset) {
    if (sourceIdentity(impl_->source) != impl_->identity["state"])
        throw std::runtime_error("Text source changed while seeking cached windows: " +
                                 impl_->source.string());
    impl_->ensure(offset);
    if (offset > impl_->count)
        throw std::out_of_range("TextTokenCache token cursor beyond EOF");
    impl_->cursor = offset;
}
uint64_t TextTokenCache::Reader::tellToken() const { return impl_->cursor; }
uint64_t TextTokenCache::Reader::cachedTokens() const { return impl_->count; }
bool TextTokenCache::Reader::complete() const { return impl_->done; }
bool TextTokenCache::Reader::exhausted() const {
    return impl_->done && impl_->cursor >= impl_->count;
}
const TextTokenCache::Stats &TextTokenCache::Reader::stats() const { return impl_->counters; }
}
