#include "aot/gguf.hpp"
#include "aot/tokenizer.hpp"
#include <cstdio>
#include <string>
#include <vector>

static int fail(const char* msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

int main() {
    // ---- SPM synthetic vocab ----
    aot::Tokenizer t;
    t.kind = aot::Tokenizer::Kind::SPM;
    // tokens: a, b, ab, 你, 好, 你好, ▁
    t.id_to_token = {
        "a", "b", "ab",
        "\xe4\xbd\xa0",           // 你
        "\xe5\xa5\xbd",           // 好
        "\xe4\xbd\xa0\xe5\xa5\xbd", // 你好
        "\xe2\x96\x81"            // ▁
    };
    t.scores = {0.f, 0.f, 10.f, 0.f, 0.f, 12.f, 0.f};
    for (int32_t i = 0; i < (int32_t)t.id_to_token.size(); ++i)
        t.token_to_id[t.id_to_token[i]] = i;
    t.bos_id = -1;
    t.add_bos = false;
    t.add_space_prefix = false;
    t.unk_id = 0;

    // ASCII merge
    auto ids = t.encode("ab", false);
    if (ids.size() != 1 || ids[0] != 2)
        return fail("SPM ASCII merge expected [2]");
    if (t.decode(ids) != "ab")
        return fail("SPM ASCII decode");

    // CJK merge: 你好 should become single token id 5
    auto cjk = t.encode("\xe4\xbd\xa0\xe5\xa5\xbd", false);
    if (cjk.size() != 1 || cjk[0] != 5)
        return fail("SPM CJK merge expected [5]");
    if (t.decode(cjk) != "\xe4\xbd\xa0\xe5\xa5\xbd")
        return fail("SPM CJK decode");

    printf("PASS tokenizer SPM: ASCII + CJK merge/round-trip\n");

    // ---- BPE synthetic ----
    aot::Tokenizer b;
    b.kind = aot::Tokenizer::Kind::BPE;
    b.id_to_token = {"a", "b", "ab", "c", "abc"};
    for (int32_t i = 0; i < (int32_t)b.id_to_token.size(); ++i)
        b.token_to_id[b.id_to_token[i]] = i;
    b.bpe_ranks["a b"] = 0;
    b.bpe_ranks["ab c"] = 1;
    b.bos_id = -1;
    b.add_bos = false;
    b.unk_id = 0;

    auto bids = b.encode("abc", false);
    // a b -> ab, then ab c -> abc
    if (bids.size() != 1 || bids[0] != 4)
        return fail("BPE merge expected [4] (abc)");
    if (b.decode(bids) != "abc")
        return fail("BPE decode");

    printf("PASS tokenizer BPE: merge/round-trip\n");
    return 0;
}
