#pragma once
#include "../../Tokenizer.hpp"

namespace Mimir {
// Tokenizer::isSpecialToken also means "keep this unit atomic" (punctuation,
// French contractions, whitespace). Only registered angle-bracket markers are
// control tokens. Keep the historical vocabulary and its serialized IDs intact.
inline bool isCausalControlToken(const Tokenizer &tokenizer, const std::string &token) {
    return token.size() > 2 && token.front() == '<' && token.back() == '>' &&
           tokenizer.isSpecialToken(token);
}
inline bool isCausalControlToken(const Tokenizer &tokenizer, int id) {
    return isCausalControlToken(tokenizer, tokenizer.getTokenById(id));
}
}
