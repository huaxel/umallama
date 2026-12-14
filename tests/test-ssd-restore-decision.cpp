// SPDX-License-Identifier: GPL-3.0-or-later
//
// Unit test for kv_ssd_decide_restore(), the predicate that decides how much of
// a matched SSD checkpoint may be restored into a slot before prefill starts.
//
// Background:
//
//   Checkpoints store the first KV_SSD_TOKEN_PREFIX_MAX (4096) token IDs for
//   prefix matching, so the reported LCP can never exceed 4096 no matter how
//   long the stored sequence is. The previous gate in server-context.cpp
//   validated the match with
//
//       lcp_ratio = lcp / min(n_tokens, KV_SSD_TOKEN_PREFIX_MAX)
//       if (lcp_ratio < 0.80) reject; else if (!full_coverage) cap to LCP
//
//   For any checkpoint longer than 4096 tokens the denominator is the cap, so a
//   divergence inside the checkpoint reports ratio == 1.0, passes the check, and
//   lands in the "cap to LCP" branch. On a recurrent (hybrid) model that branch
//   trimmed attention KV to the LCP but kept the recurrent R/S state of the
//   *whole* stored sequence, because seq_rm_attn_only() deliberately preserves
//   it. Measured on Qwen4-35B-A3B: a 4096-token partial restore of a 7097-token
//   checkpoint returned "[" (-1.26) where a cold run returned "2" (-2.18).
//
//   The rule is now: recurrent state is usable only when the checkpoint covers
//   the whole stored sequence ("full coverage"); otherwise reject and let the
//   request re-prefill. Dense models have no recurrent layer, so trimming
//   attention KV to the LCP stays valid.
//
// Cases:
//
//   Recurrent (recurrent = true):
//     - exact match (lcp == n_tokens)                        ACCEPT
//     - short checkpoint, exact match                        ACCEPT
//     - long checkpoint, full verifiable prefix, overlap 1.0 ACCEPT (append)
//     - long checkpoint, partial hash match at lcp == cap     REJECT (the bug)
//     - long checkpoint, partial hash match at lcp < cap      REJECT
//     - fuzzy continuation below the 0.99 overlap floor       REJECT
//
//   Dense (recurrent = false):
//     - exact match                                          ACCEPT
//     - partial match with lcp < n_tokens                    CAP_LCP
//     - partial match at lcp == cap                          CAP_LCP
//
//   No checkpoint (n_tokens == 0):                           ACCEPT (nothing loaded)

#include "kv-ssd-cache.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

namespace {

kv_ssd_match make_match(bool recurrent, bool partial, int32_t lcp, uint64_t n_tokens, float overlap) {
    kv_ssd_match m;
    m.recurrent = recurrent;
    m.partial   = partial;
    m.lcp       = lcp;
    m.n_tokens  = n_tokens;
    m.overlap   = overlap;
    return m;
}

void test_recurrent_exact_match_accepted() {
    const auto m = make_match(true, false, 500, 500, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_ACCEPT);
    std::printf("PASS test_recurrent_exact_match_accepted\n");
}

void test_recurrent_long_full_prefix_accepted() {
    // Append case: the checkpoint is a strict prefix of the request, so the
    // stored state covers every token that will be pushed. The LCP is capped
    // at KV_SSD_TOKEN_PREFIX_MAX, hence the overlap == 1.0 recognition.
    const auto m = make_match(true, false, KV_SSD_TOKEN_PREFIX_MAX, 102166, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_ACCEPT);
    std::printf("PASS test_recurrent_long_full_prefix_accepted\n");
}

void test_recurrent_partial_match_at_cap_rejected() {
    // The regression: lcp == validated cap made the old 80% ratio check vacuous.
    const auto m = make_match(true, true, KV_SSD_TOKEN_PREFIX_MAX, 7097, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_REJECT);
    std::printf("PASS test_recurrent_partial_match_at_cap_rejected\n");
}

void test_recurrent_partial_match_short_lcp_rejected() {
    const auto m = make_match(true, true, 1000, 7097, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_REJECT);
    std::printf("PASS test_recurrent_partial_match_short_lcp_rejected\n");
}

void test_recurrent_partial_hash_full_lcp_rejected() {
    // A partial hash match is never full coverage even when lcp == n_tokens:
    // the hash covers the whole stored sequence, so the match is not exact.
    const auto m = make_match(true, true, KV_SSD_TOKEN_PREFIX_MAX, KV_SSD_TOKEN_PREFIX_MAX, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_REJECT);
    std::printf("PASS test_recurrent_partial_hash_full_lcp_rejected\n");
}

void test_recurrent_fuzzy_continuation_rejected() {
    // kv_ssd_find_continuation() admits scores down to 0.90. A genuine append
    // scores 1.0, so anything below the 0.99 floor is a divergent prefix and
    // the recurrent summary belongs to a different conversation.
    const auto m = make_match(true, false, KV_SSD_TOKEN_PREFIX_MAX, 7097, 0.95f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_REJECT);
    std::printf("PASS test_recurrent_fuzzy_continuation_rejected\n");
}

void test_dense_exact_match_accepted() {
    const auto m = make_match(false, false, 500, 500, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_ACCEPT);
    std::printf("PASS test_dense_exact_match_accepted\n");
}

void test_dense_long_full_prefix_accepted() {
    const auto m = make_match(false, false, KV_SSD_TOKEN_PREFIX_MAX, 102166, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_ACCEPT);
    std::printf("PASS test_dense_long_full_prefix_accepted\n");
}

void test_dense_partial_match_capped() {
    // No recurrent layer: attention KV past the LCP is stale, the shared
    // prefix before it is still valid.
    const auto m = make_match(false, true, 1000, 7097, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_CAP_LCP);
    std::printf("PASS test_dense_partial_match_capped\n");
}

void test_dense_partial_match_at_cap_capped() {
    const auto m = make_match(false, true, KV_SSD_TOKEN_PREFIX_MAX, 7097, 1.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_CAP_LCP);
    std::printf("PASS test_dense_partial_match_at_cap_capped\n");
}

void test_no_checkpoint_is_not_a_rejection() {
    const auto m = make_match(true, false, 0, 0, 0.0f);
    assert(kv_ssd_decide_restore(m) == KV_SSD_RESTORE_ACCEPT);
    std::printf("PASS test_no_checkpoint_is_not_a_rejection\n");
}

}  // namespace

int main() {
    test_recurrent_exact_match_accepted();
    test_recurrent_long_full_prefix_accepted();
    test_recurrent_partial_match_at_cap_rejected();
    test_recurrent_partial_match_short_lcp_rejected();
    test_recurrent_partial_hash_full_lcp_rejected();
    test_recurrent_fuzzy_continuation_rejected();
    test_dense_exact_match_accepted();
    test_dense_long_full_prefix_accepted();
    test_dense_partial_match_capped();
    test_dense_partial_match_at_cap_capped();
    test_no_checkpoint_is_not_a_rejection();

    std::printf("All SSD restore decision tests passed.\n");
    return 0;
}
