#ifndef MIMIR_DATASET_INDEX_HPP
#define MIMIR_DATASET_INDEX_HPP
#include "include/json.hpp"
#include "Sha256.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <optional>
#include <map>
#include <set>
#include <limits>
#include <stdexcept>
#include <array>
#include <iomanip>

namespace Mimir::DatasetIndex {
namespace fs = std::filesystem;
using json = nlohmann::json;
struct File {
    fs::path path;
    uintmax_t bytes;
    std::string checksum;
    json attributes;
};
struct Manifest {
    fs::path path;
    std::string profile, format, identity;
    json metadata;
    std::map<std::string, std::vector<File>> splits;
    size_t max_corpus_bytes = 512ULL * 1024 * 1024;
    size_t max_validation_bytes = 16ULL * 1024 * 1024;
};
inline fs::path locate(const fs::path &input) {
    std::error_code ec;
    if (fs::is_directory(input, ec)) {
        const auto index = input / "dataset.index.json";
        return fs::exists(index) ? index : fs::path{};
    }
    return input.extension() == ".json" ? input : fs::path{};
}
inline File resolveFile(const fs::path &index_path, const json &entry) {
    const fs::path relative(entry.at("path").get<std::string>());
    const auto normalized = relative.lexically_normal();
    if (relative.empty() || relative.is_absolute() || normalized.empty() ||
        *normalized.begin() == "..")
        throw std::runtime_error("Dataset path must stay relative to index: " + relative.string());
    const auto path = (index_path.parent_path() / normalized).lexically_normal();
    if (!fs::is_regular_file(path))
        throw std::runtime_error("Missing indexed dataset file: " + path.string());
    if (!entry.at("bytes").is_number_unsigned() && !entry.at("bytes").is_number_integer())
        throw std::runtime_error("Invalid dataset byte count");
    if (entry.at("bytes").get<int64_t>() <= 0)
        throw std::runtime_error("Empty indexed dataset file");
    const auto bytes = entry.at("bytes").get<uintmax_t>();
    if (fs::file_size(path) != bytes)
        throw std::runtime_error("Indexed dataset file size changed: " + path.string());
    const auto checksum = entry.at("sha256").get<std::string>();
    if (checksum.size() != 64 ||
        checksum.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("Invalid dataset SHA-256: " + relative.string());
    return File{path, bytes, checksum, entry};
}
inline void verifyFile(const fs::path &path, const std::string &checksum) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot read indexed asset: " + path.string());
    SHA256 hash;
    hash.init();
    std::array<char, 65536> buffer;
    while (in) {
        in.read(buffer.data(), buffer.size());
        if (in.gcount())
            hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                        static_cast<unsigned>(in.gcount()));
    }
    if (!in.eof())
        throw std::runtime_error("Cannot hash indexed asset: " + path.string());
    unsigned char digest[SHA256::DIGEST_SIZE];
    hash.final(digest);
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (auto value : digest)
        hex << std::setw(2) << unsigned(value);
    if (hex.str() != checksum)
        throw std::runtime_error("Indexed asset SHA-256 mismatch: " + path.string());
}
inline std::optional<Manifest> load(const fs::path &input, const std::string &profile = "") {
    const auto candidate = locate(input);
    if (candidate.empty())
        return std::nullopt;
    if (fs::file_size(candidate) > 8ULL * 1024 * 1024)
        throw std::runtime_error("Dataset index exceeds 8 MiB: " + candidate.string());
    std::ifstream in(candidate);
    if (!in)
        throw std::runtime_error("Cannot read dataset index: " + candidate.string());
    json doc;
    in >> doc;
    if (!doc.is_object() || doc.value("schema", std::string{}) != "mimir.dataset_index") {
        if (fs::is_directory(input))
            throw std::runtime_error("Invalid dataset.index.json schema");
        return std::nullopt;
    }
    if (doc.at("version") != 1)
        throw std::runtime_error("Unsupported dataset index version");
    Manifest m;
    m.path = fs::absolute(candidate).lexically_normal();
    m.profile = profile.empty() ? doc.at("default_profile").get<std::string>() : profile;
    const auto &profiles = doc.at("profiles");
    if (!profiles.is_object() || !profiles.contains(m.profile))
        throw std::runtime_error("Unknown dataset profile: " + m.profile);
    m.metadata = profiles.at(m.profile);
    m.format = m.metadata.at("format").get<std::string>();
    if (m.format != "plain_utf8" && m.format != "causal_dialogue_v1" &&
        m.format != "annotated_images_v1")
        throw std::runtime_error("Unsupported dataset format: " + m.format);
    m.identity = sha256(doc.dump() + "\nprofile=" + m.profile);
    auto limit = [&](const char *key, size_t fallback) {
        if (!m.metadata.contains(key))
            return fallback;
        const auto &value = m.metadata.at(key);
        if ((!value.is_number_unsigned() && !value.is_number_integer()) ||
            value.get<int64_t>() <= 0)
            throw std::runtime_error("Dataset byte limits must be positive integers");
        return value.get<size_t>();
    };
    m.max_corpus_bytes = limit("max_corpus_bytes", m.max_corpus_bytes);
    m.max_validation_bytes = limit("max_validation_bytes", m.max_validation_bytes);
    std::set<fs::path> identities;
    for (const std::string split : {"train", "validation", "test"}) {
        auto &files = m.splits[split];
        const auto &entries = m.metadata.at("splits").at(split);
        if (!entries.is_array())
            throw std::runtime_error("Dataset split must be an array: " + split);
        for (const auto &entry : entries) {
            auto file = resolveFile(m.path, entry);
            if (!identities.insert(fs::canonical(file.path)).second)
                throw std::runtime_error(
                    "Dataset file appears more than once or in multiple splits: " +
                    file.path.string());
            for (const std::string kind : {"annotation", "mask"}) {
                if (!entry.contains(kind) || entry.at(kind).is_null())
                    continue;
                if (m.format != "annotated_images_v1")
                    throw std::runtime_error("Image assets require annotated_images_v1");
                const auto asset = resolveFile(m.path, entry.at(kind));
                if (!identities.insert(fs::canonical(asset.path)).second)
                    throw std::runtime_error("Dataset asset appears in multiple samples/splits: " +
                                             asset.path.string());
                if (kind == "annotation" &&
                    entry.at(kind).value("format", std::string("mimir_annotation")) !=
                        "mimir_annotation" &&
                    entry.at(kind).value("format", std::string{}) != "composer_detection")
                    throw std::runtime_error("Unsupported indexed annotation format");
            }
            files.push_back(std::move(file));
        }
    }
    if (m.splits.at("train").empty() && m.format != "annotated_images_v1")
        throw std::runtime_error("Dataset index has no training files");
    return m;
}
inline std::string readSplit(const Manifest &m, const std::string &split, size_t limit) {
    if (m.format == "annotated_images_v1")
        throw std::runtime_error("Image index requires the multimodal dataset loader");
    const auto &files = m.splits.at(split);
    uintmax_t bytes = 0;
    for (const auto &file : files) {
        if (file.bytes > limit || bytes > limit - file.bytes)
            throw std::runtime_error(
                "Dataset profile '" + m.profile + "' " + split +
                " exceeds the in-memory causal loader limit; select a smaller profile (no truncation performed)");
        bytes += file.bytes;
    }
    std::string result;
    result.reserve(static_cast<size_t>(bytes));
    for (const auto &file : files) {
        std::ifstream in(file.path, std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot read indexed corpus: " + file.path.string());
        std::string content(static_cast<size_t>(file.bytes), '\0');
        in.read(content.data(), static_cast<std::streamsize>(content.size()));
        if (static_cast<size_t>(in.gcount()) != content.size() ||
            in.peek() != std::char_traits<char>::eof() || sha256(content) != file.checksum)
            throw std::runtime_error("Indexed dataset SHA-256 mismatch: " + file.path.string());
        if (!result.empty() &&
            result.compare(result.size() >= 2 ? result.size() - 2 : 0, 2, "\n\n") != 0)
            result += "\n\n";
        if (result.size() > limit - content.size())
            throw std::runtime_error("Corpus separators exceed dataset byte limit");
        result += content;
    }
    if (m.format == "causal_dialogue_v1" && !result.empty()) {
        std::istringstream lines(result);
        std::string line, paragraph;
        auto check = [&]() {
            if (paragraph.find_first_not_of(" \t\r\n") == std::string::npos) {
                paragraph.clear();
                return;
            }
            const auto marker = paragraph.rfind("<ASSISTANT>");
            const auto user = paragraph.rfind("<USER>");
            if (marker == std::string::npos || user == std::string::npos || user > marker ||
                paragraph.find_first_not_of(" \t\r\n", marker + 11) == std::string::npos)
                throw std::runtime_error("Invalid causal_dialogue_v1 paragraph in dataset index");
            paragraph.clear();
        };
        while (std::getline(lines, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos)
                check();
            else {
                if (!paragraph.empty())
                    paragraph += '\n';
                paragraph += line;
            }
        }
        check();
    }
    return result;
}
} // namespace Mimir::DatasetIndex
#endif
