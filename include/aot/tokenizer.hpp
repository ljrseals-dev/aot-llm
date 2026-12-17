#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace aot {

class GGUF;  // fwd

class Tokenizer {
public:
    enum class Kind { Unknown, SPM, BPE };

    Kind kind = Kind::Unknown;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::vector<float>      scores;       // SPM
    std::vector<int32_t>    token_types;  // 1=normal, 2=unk, 3=ctrl, 6=byte

    int32_t bos_id = -1, eos_id = -1, unk_id = -1, pad_id = -1;
    bool    add_bos          = true;
    bool    add_space_prefix = true;      // SPM
    int32_t space_token_id   = -1;        // "▁"

    // BPE: "a b" -> merge rank
    std::unordered_map<std::string, int32_t> bpe_ranks;

    static Tokenizer from_gguf(const GGUF & g);

    std::vector<int32_t> encode(const std::string & text, bool add_bos_override = false);
    std::string          decode(const std::vector<int32_t> & ids);

    bool ok() const { return kind != Kind::Unknown && !id_to_token.empty(); }

private:
    std::vector<int32_t> encode_spm(const std::string & text);
    std::vector<int32_t> encode_bpe(const std::string & text);
};

}  // namespace aot
