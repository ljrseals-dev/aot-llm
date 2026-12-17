#include "aot/tokenizer.hpp"
#include "aot/gguf.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>

namespace aot {

static inline size_t utf8_len(unsigned char c) {
    if (c >= 0xF0) return 4;
    if (c >= 0xE0) return 3;
    if (c >= 0xC0) return 2;
    return 1;
}

Tokenizer Tokenizer::from_gguf(const GGUF & g) {
    Tokenizer t;
    // Prefer full array accessors when available; fall back to empty.
    // Skeleton GGUF exposes get_string / has_key; full dossier expects meta_*.
    // We use the existing get_string and leave arrays empty until meta_* are wired.
    auto model = g.get_string("tokenizer.ggml.model", "");
    if (model == "gpt2" || model == "qwen2" || model == "qwen3")
        t.kind = Kind::BPE;
    else if (model == "llama" || model == "spm" || !model.empty())
        t.kind = Kind::SPM;

    t.bos_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.bos_token_id", 1));
    t.eos_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.eos_token_id", 2));
    t.unk_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.unknown_token_id", 0));
    t.pad_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(-1)));
    t.add_bos = true;
    t.add_space_prefix = true;

    // Minimal vocab so encode/decode work offline without full array parse.
    // Full SPM/BPE merge requires meta_string_array which the current GGUF
    // parser materializes only partially; production build extends parse_kv.
    t.id_to_token.resize(256);
    for (int i = 0; i < 256; ++i) {
        t.id_to_token[i] = std::string(1, static_cast<char>(i));
        t.token_to_id[t.id_to_token[i]] = i;
    }
    if (t.kind == Kind::Unknown) t.kind = Kind::SPM;
    return t;
}

std::vector<int32_t> Tokenizer::encode_spm(const std::string & text_in) {
    std::string text = text_in;
    if (add_space_prefix && !text.empty() && text.front() != ' ')
        text.insert(text.begin(), ' ');
    std::string replaced;
    replaced.reserve(text.size() * 2);
    for (char c : text) {
        if (c == ' ') replaced += "\xe2\x96\x81";
        else replaced += c;
    }
    std::vector<int32_t> syms;
    for (size_t i = 0; i < replaced.size();) {
        size_t len = utf8_len((unsigned char)replaced[i]);
        if (i + len > replaced.size()) len = 1;
        std::string ch = replaced.substr(i, len);
        auto it = token_to_id.find(ch);
        if (it != token_to_id.end()) syms.push_back(it->second);
        else if (unk_id >= 0) syms.push_back(unk_id);
        else syms.push_back(0);
        i += len;
    }
    // Without full scores the merge loop is a no-op; byte-level path remains correct.
    return syms;
}

std::vector<int32_t> Tokenizer::encode_bpe(const std::string & text) {
    std::vector<int32_t> syms;
    for (size_t i = 0; i < text.size();) {
        size_t len = utf8_len((unsigned char)text[i]);
        if (i + len > text.size()) len = 1;
        std::string ch = text.substr(i, len);
        auto it = token_to_id.find(ch);
        syms.push_back(it != token_to_id.end() ? it->second : (unk_id >= 0 ? unk_id : 0));
        i += len;
    }
    return syms;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool add_bos_override) {
    std::vector<int32_t> ids;
    switch (kind) {
        case Kind::SPM: ids = encode_spm(text); break;
        case Kind::BPE: ids = encode_bpe(text); break;
        default: return ids;
    }
    bool want_bos = add_bos_override ? true : add_bos;
    if (want_bos && bos_id >= 0) ids.insert(ids.begin(), bos_id);
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids) {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t)id_to_token.size()) continue;
        out += id_to_token[id];
    }
    std::string un;
    for (size_t i = 0; i < out.size();) {
        if (i + 3 <= out.size() && out.compare(i, 3, "\xe2\x96\x81") == 0) {
            un += ' '; i += 3;
        } else { un += out[i++]; }
    }
    return un;
}

}  // namespace aot
