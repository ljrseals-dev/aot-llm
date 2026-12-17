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

    auto tokens = g.get_string_array("tokenizer.ggml.tokens");
    if (!tokens.empty()) {
        t.id_to_token = std::move(tokens);
        t.token_to_id.reserve(t.id_to_token.size() * 2);
        for (int32_t i = 0; i < (int32_t)t.id_to_token.size(); ++i)
            t.token_to_id.emplace(t.id_to_token[i], i);
    }

    t.scores      = g.get_f32_array("tokenizer.ggml.scores");
    t.token_types = g.get_i32_array("tokenizer.ggml.token_type");

    t.bos_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.bos_token_id", 1));
    t.eos_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.eos_token_id", 2));
    t.unk_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.unknown_token_id", 0));
    t.pad_id = static_cast<int32_t>(g.get_u32("tokenizer.ggml.padding_token_id",
                                               static_cast<uint32_t>(-1)));
    t.add_bos = g.get_bool("tokenizer.ggml.add_bos_token", true);
    t.add_space_prefix = g.get_bool("tokenizer.ggml.add_space_prefix", true);

    auto model = g.get_string("tokenizer.ggml.model", "");
    if (model == "gpt2" || model == "qwen2" || model == "qwen3")
        t.kind = Kind::BPE;
    else if (model == "llama" || model == "spm" || !model.empty())
        t.kind = Kind::SPM;

    auto merges = g.get_string_array("tokenizer.ggml.merges");
    if (!merges.empty()) {
        t.kind = Kind::BPE;
        t.bpe_ranks.reserve(merges.size());
        for (int32_t i = 0; i < (int32_t)merges.size(); ++i)
            t.bpe_ranks.emplace(merges[i], i);
    } else if (!t.scores.empty() && t.kind == Kind::Unknown) {
        t.kind = Kind::SPM;
    }

    // Cache ▁ (U+2581)
    for (int32_t i = 0; i < (int32_t)t.id_to_token.size(); ++i) {
        if (t.id_to_token[i] == "\xe2\x96\x81") {
            t.space_token_id = i;
            break;
        }
    }

    // Fallback so offline unit tests still work without a real GGUF vocab
    if (t.id_to_token.empty()) {
        t.id_to_token.resize(256);
        for (int i = 0; i < 256; ++i) {
            t.id_to_token[i] = std::string(1, static_cast<char>(i));
            t.token_to_id[t.id_to_token[i]] = i;
        }
        if (t.kind == Kind::Unknown) t.kind = Kind::SPM;
    }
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

    // One symbol per UTF-8 character
    std::vector<int32_t> syms;
    syms.reserve(replaced.size());
    for (size_t i = 0; i < replaced.size();) {
        size_t len = utf8_len(static_cast<unsigned char>(replaced[i]));
        if (i + len > replaced.size()) len = 1;
        std::string ch = replaced.substr(i, len);
        auto it = token_to_id.find(ch);
        if (it != token_to_id.end())
            syms.push_back(it->second);
        else
            syms.push_back(unk_id >= 0 ? unk_id : 0);
        i += len;
    }
    if (syms.size() <= 1 || scores.empty()) return syms;

    // Greedy adjacent merge: highest score wins (SPM convention)
    auto score_of = [&](int32_t id) -> float {
        return (id >= 0 && id < (int32_t)scores.size()) ? scores[id] : -1e30f;
    };

    while (syms.size() > 1) {
        float best_score = -1e30f;
        int best_pos = -1;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            if (syms[i] < 0 || syms[i] >= (int32_t)id_to_token.size()) continue;
            if (syms[i + 1] < 0 || syms[i + 1] >= (int32_t)id_to_token.size()) continue;
            std::string merged = id_to_token[syms[i]] + id_to_token[syms[i + 1]];
            auto it = token_to_id.find(merged);
            if (it == token_to_id.end()) continue;
            float sc = score_of(it->second);
            if (sc > best_score) {
                best_score = sc;
                best_pos = static_cast<int>(i);
                best_merged = it->second;
            }
        }
        if (best_pos < 0) break;
        syms[best_pos] = best_merged;
        syms.erase(syms.begin() + best_pos + 1);
    }
    return syms;
}

std::vector<int32_t> Tokenizer::encode_bpe(const std::string & text) {
    std::vector<int32_t> syms;
    for (size_t i = 0; i < text.size();) {
        size_t len = utf8_len(static_cast<unsigned char>(text[i]));
        if (i + len > text.size()) len = 1;
        std::string ch = text.substr(i, len);
        auto it = token_to_id.find(ch);
        syms.push_back(it != token_to_id.end() ? it->second
                       : (unk_id >= 0 ? unk_id : 0));
        i += len;
    }
    if (bpe_ranks.empty()) return syms;

    while (syms.size() > 1) {
        int32_t best_rank = INT32_MAX;
        int best_pos = -1;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            if (syms[i] < 0 || syms[i] >= (int32_t)id_to_token.size()) continue;
            if (syms[i + 1] < 0 || syms[i + 1] >= (int32_t)id_to_token.size()) continue;
            std::string key = id_to_token[syms[i]] + " " + id_to_token[syms[i + 1]];
            auto rit = bpe_ranks.find(key);
            if (rit == bpe_ranks.end()) continue;
            if (rit->second < best_rank) {
                std::string merged = id_to_token[syms[i]] + id_to_token[syms[i + 1]];
                auto mit = token_to_id.find(merged);
                if (mit == token_to_id.end()) continue;
                best_rank = rit->second;
                best_pos = static_cast<int>(i);
                best_merged = mit->second;
            }
        }
        if (best_pos < 0) break;
        syms[best_pos] = best_merged;
        syms.erase(syms.begin() + best_pos + 1);
    }
    return syms;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool add_bos_override) {
    std::vector<int32_t> ids;
    switch (kind) {
        case Kind::SPM: ids = encode_spm(text); break;
        case Kind::BPE: ids = encode_bpe(text); break;
        default: return ids;  // fail-closed
    }
    bool want_bos = add_bos_override ? true : add_bos;
    if (want_bos && bos_id >= 0)
        ids.insert(ids.begin(), bos_id);
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids) {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t)id_to_token.size()) continue;
        if (!token_types.empty() && id < (int32_t)token_types.size()
            && token_types[id] == 3) continue;  // control
        out += id_to_token[id];
    }
    // SPM: ▁ → space
    std::string un;
    for (size_t i = 0; i < out.size();) {
        if (i + 3 <= out.size() && out.compare(i, 3, "\xe2\x96\x81") == 0) {
            un += ' ';
            i += 3;
        } else {
            un += out[i++];
        }
    }
    return un;
}

}  // namespace aot
