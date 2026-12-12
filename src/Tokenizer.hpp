#ifndef __TENSOR_TOKENIZER_HPP__
#define __TENSOR_TOKENIZER_HPP__

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cstddef>
#include <functional>
#include <string_view>
#include <cstdint>
#include <memory>
#include "include/json.hpp"

using json = nlohmann::json;

class TokenizerCountsSpool;

class Tokenizer {
  public:
    Tokenizer(size_t max_vocab = 4096);

    // Limite supérieure de vocab (capacité d'ajout). Si le vocab atteint maxVocab,
    // addToken/tokenizeEnsure retombent sur <UNK>.
    size_t getMaxVocab() const;
    // Fixe maxVocab. Si new_max < vocab.size(), on clamp à vocab.size().
    void setMaxVocab(size_t new_max);

    // vocab manipulation
    int addToken(const std::string &tok);
    int addSpecialToken(const std::string &tok);
    bool hasToken(const std::string &tok) const;
    bool isSpecialToken(const std::string &tok) const;
    void ensureVocabFromText(const std::string &text);
    // Append missing encoding units without modifying IDs or BPE merge rules.
    size_t appendMissingTokens(const std::string &text);
    std::vector<std::string> normalizeTextTokens(const std::string &text) const;
    size_t appendNormalizedTokens(const std::vector<std::string> &words);

    // tokenization
    std::vector<int> tokenize(const std::string &text) const;
    // Incremental equivalent of tokenize/tokenizeBPE, without BOS/EOS framing.
    struct BPEEncodingState;
    struct StreamState {
        std::string pending, word, utf8_pending;
        // Derived encoding rules and a bounded word cache; not persisted.
        std::shared_ptr<BPEEncodingState> bpe;
    };
    bool tokenizeChunk(std::string_view raw, bool final, StreamState &state,
                       const std::function<bool(int)> &emit, bool sanitize = true,
                       bool use_bpe = false) const;
    // Stop after limit IDs without materializing the rest of a large prompt.
    std::vector<int> tokenizeLimited(const std::string &text, size_t limit,
                                     bool use_bpe = false) const;
    bool isBPEEnabled() const { return bpeReady; }
    uint64_t revision() const { return revision_; }

    std::vector<int> tokenizeEnsure(const std::string &text);

    // decode / serialize
    std::string decode(const std::vector<int> &ids) const;
    json to_json() const;
    void from_json(const json &j);

    // special token ids
    int getPadId() const;
    int getUnkId() const;
    int getSeqId() const;
    int getModId() const;
    int getMagId() const;
    int getBosId() const;
    int getEosId() const;

    // accessors used elsewhere in the project
    size_t getVocabSize() const;
    std::string getTokenById(int id) const;

    // helpers (public for tests)
    void ensureSpecialTokens();
    std::vector<std::string> splitTokens(const std::string &text) const;
    std::string normalizeToken(std::string s) const;
    std::string removeAccents(const std::string &text) const; // Pour recherche fuzzy
    bool containsAccents(const std::string &text) const;
    std::string escapePunctuation(const std::string &text) const; // Pour regex

    // Méthodes améliorées pour FLUX
    void learnBPEFromCorpus(const std::vector<std::string> &corpus, int num_merges = 1000,
                            int threads = 0);
    using BPECounts = std::unordered_map<std::string, size_t>;
    void countBPEText(const std::string &text, BPECounts &counts) const;
    using BPEProgress = std::function<void(size_t learned_merges, bool complete)>;
    void learnBPEFromCounts(const BPECounts &counts, int num_merges, bool ensure_coverage = false,
                            int threads = 0, const BPEProgress &checkpoint = {});
    // Exact disk-backed learner. Progress callbacks run only after a durable commit.
    size_t
    learnBPEFromSpool(TokenizerCountsSpool &counts, const std::string &database,
                      const std::string &identity, int num_merges, int threads = 0,
                      const std::function<void(const std::string &, size_t)> &committed = {});
    std::vector<int> tokenizeBPE(const std::string &text) const;
    size_t getBPEMergeCount() const;
    void setMaxSequenceLength(int max_len);
    std::vector<int> padSequence(const std::vector<int> &tokens, int target_len = -1) const;
    std::vector<std::vector<int>> batchTokenize(const std::vector<std::string> &texts,
                                                int max_len = 512);

    // Statistiques
    void printVocabStats() const;
    std::unordered_map<std::string, int> getTokenFrequencies(const std::string &text) const;

    // Compréhension textuelle
    struct TextUnderstanding {
        std::vector<std::string> entities;  // Entités détectées (noms, objets, concepts)
        std::vector<std::string> modifiers; // Modificateurs (adjectifs, adverbes)
        std::vector<std::string> actions;   // Actions/verbes
        std::unordered_map<std::string, float> sentiment;           // Analyse de sentiment par mot
        std::vector<std::pair<std::string, std::string>> relations; // Relations entre concepts
        std::string mainSubject;                                    // Sujet principal
        std::string context;                                        // Contexte général
        int complexity;                                             // Complexité du texte (0-10)
    };

    TextUnderstanding analyzeText(const std::string &text) const;
    std::vector<std::string> extractKeywords(const std::string &text, int topN = 5) const;
    std::vector<std::string> detectEntities(const std::string &text) const;
    std::string inferContext(const std::string &text) const;
    float computeTextComplexity(const std::string &text) const;
    std::unordered_map<std::string, float> analyzeSentiment(const std::string &text) const;

  private:
    uint64_t revision_ = 0;
    size_t maxVocab = 4096;
    std::unordered_map<std::string, int> vocab;         // token -> id (structure principale)
    std::unordered_map<int, std::string> reverse_vocab; // id -> token (cache inverse)
    size_t vocabSize = 0;
    int maxSequenceLength = 512;
    std::vector<std::string> specialTokens_;

    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string> &p) const {
            return std::hash<std::string>()(p.first) ^ (std::hash<std::string>()(p.second) << 1);
        }
    };

    std::unordered_map<std::pair<std::string, std::string>, int, PairHash> bpeMerges;
    bool bpeReady = false;

    // Dictionnaires pour la compréhension textuelle
    void initializeUnderstandingDictionaries();
    std::unordered_map<std::string, std::string>
        entityTypes; // mot -> type (person, object, color, etc.)
    std::unordered_map<std::string, float> sentimentScores; // mot -> score (-1.0 à 1.0)
    std::unordered_set<std::string> stopWords;              // mots vides
    std::unordered_set<std::string> actionVerbs;            // verbes d'action
};

#endif // __TENSOR_TOKENIZER_HPP__
