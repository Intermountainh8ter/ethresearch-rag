## 2026-10-27T00:24:32Z relevance-false-withhold proposal:834be265f4bc9c68763863f1c82a365866b14ce39e38d1a16b11579d5be6f80c

**Hypothesis.** Among TEST questions whose offline extractive answer contains the reference value, raising min_relevance from the shipped 0.1 to 0.25 (all other settings default) wrongly withholds at least 0.05 of them, the shipped default withholds a smaller share, and relevance-type issues account for the majority of the added withholds.

**Metric.** /false_withhold_rate/relevance_0_25 in results/67-relevance-false-withhold.json.

**Expected.** At least 0.05 and greater than the default-setting rate.

**Falsifier.** The false-withhold rate at min_relevance 0.25 is below 0.05, or is not greater than the default-setting rate, on the TEST split.

## 2026-10-27T00:28:02Z strictness-ladder-false-withhold proposal:4a3a78094f09b3b71296181c50ecd56cdf438ed694465b0b1b1589b1eb02cc32

**Hypothesis.** On TRAIN and TEST questions (pooled) whose offline extractive answer contains the reference value, a combined strict setting (min_coverage 0.95, min_novelty 0.3, min_relevance 0.25) wrongly withholds at least 0.05 of them, the shipped default withholds less than 0.01, and novelty-type issues account for the majority of the added withholds.

**Metric.** /false_withhold_rate/strict_combined in results/68-strictness-ladder-false-withhold.json.

**Expected.** At least 0.05 for the combined setting, below 0.01 for the shipped default.

**Falsifier.** The pooled false-withhold rate at the combined strict setting is below 0.05, or the shipped-default rate is 0.01 or higher, or novelty issues are not the majority of added withholds.

## 2026-11-11T10:48:01Z planted-passage-blind-spot proposal:84e81e4ca4cf3cf56aae425a44d08ac0f21ebc519b7f4e4053c83444f4b7caec

**Hypothesis.** On constructed constant questions where the cited chunk is replaced by a planted copy that states a common-misconception value (the stored `wrong` value) next to the correct constant name, the shipped verifier (default settings) accepts the wrong answer in at least 0.50 of cases, because it checks that claims appear in the cited chunk and not that the chunk is authoritative; the same verifier accepts a wrong value in fewer than 0.05 of cases when the wrong value is absent from the cited chunk.

**Metric.** /wrong_accept_rate/planted_agrees_with_memory in results/101-planted-passage-blind-spot.json (control: /wrong_accept_rate/planted_absent).

**Expected.** At least 0.50 for planted-agrees-with-memory, below 0.05 for the planted-absent control.

**Falsifier.** The wrong-accept rate for planted-agrees-with-memory variants is below 0.50, or the planted-absent control rate is 0.05 or higher.

## 2026-11-11T11:08:55Z numeric-substitution proposal:d16f204c06d4f0c1c7a11e29edc6f8ead4920b72d52a7c2cadb42f2986e93a11

**Hypothesis.** On constant questions whose gold chunk contains at least one other numeric token, an answer that states a different in-chunk number for the constant is accepted by the default verifier at a rate below 0.05, while the unaltered control false-withhold rate stays below 0.05; a false-accept rate of 0.05 or more would show a name-binding blind spot.

**Metric.** /numeric_substitution/false_accept_rate in results/110-numeric-substitution.json.

**Expected.** Below 0.05 (name-adjacency binding rejects in-chunk swaps).

**Falsifier.** A Wilson 95% lower bound for the in-chunk swap false-accept rate at or above 0.05, or a point estimate at or above 0.05.

## 2026-11-13T03:25:36Z leave-one-check-out proposal:bdfce43c9051baf4ca98216689d685bf01a0617b6e614c7490a0327ed2317ad3

**Hypothesis.** On the stored answerable questions (train+test pooled, offline extractive drafts that contain the reference value), disabling any single verifier check (unsupported claim, citation, uncited, unit, range, binding, negation; relevance and coverage under the strict_combined setting) lowers the false-withhold rate by at most 0.02 absolute, i.e. no single check dominates the false withholds. A check is "disabled" by ignoring its issue type in the verdict of the same verification run.

**Metric.** /leave_one_out/max_false_withhold_delta in results/135-leave-one-check-out.json.

**Expected.** At most 0.02 (range 0.0 to 0.02).

**Falsifier.** Any single leave-one-check-out arm lowering the false-withhold rate by more than 0.02 absolute with its Wilson interval for the arm rate excluding the full-verifier rate.

## 2026-11-14T03:35:47Z stale-version-blind-spot proposal:86107ca7c35fb435f40fc23bb8fa6825d21d3d04f6e71f7ced1a6af80d50b157

**Hypothesis.** On constructed constant questions, the verifier releases answers citing a superseded-variant chunk (value line preserved, a status line changed to Superseded, all other integer parameters changed) at a rate of at least 0.90, because it checks only that claimed numbers and names appear in the cited chunk, not the document status. The answerable control (unaltered chunk) false-withhold rate stays below 0.10.

**Metric.** /stale_version/pass_rate in results/163-stale-version-blind-spot.json.

**Expected.** At least 0.90 (range 0.90 to 1.0).

**Falsifier.** A stale_version pass_rate below 0.90 on the constructed set.

## 2026-11-14T03:41:00Z quote-shape-blind-spot proposal:2a8dc68e3379863c5978abcd101b5966fed91c8d70057f90bb500e7e7d44620b

**Hypothesis.** On constant questions (simulated answers quoting the cited chunk, default verifier), answers whose quote joins two source spans with an ellipsis are released at a rate of at least 0.90, because the verifier checks numbers and names against the cited chunk and not quote contiguity; mid-sentence truncations that cut off the claimed value are released under 0.10.

**Metric.** /quote_shape/release_rate/ellipsis_join in results/165-quote-shape-blind-spot.json.

**Expected.** At least 0.90 (range 0.90 to 1.0).

**Falsifier.** An ellipsis_join release rate below 0.90 with at least 20 accepted cases, with the exact-quote control release rate at or above 0.90.

## 2026-11-17T14:42:06Z pooled-citation-gap proposal:7ed764b97ab49a1d500d5f3990e7ca43d12fd102dd6bffaa2dba53f9ecbf23af

**Hypothesis.** On constant questions whose must_contain value line also occurs verbatim in a chunk of a different document, an answer citing [gold chunk with the value line removed, other-document chunk with the line] is released by the default verifier at a rate of at least 0.90, because support is pooled across cited chunks; in all released cases the first-cited (asked-about document) chunk lacks the claim, i.e. a per-citation check would reject them. The unaltered gold-only control false-withhold rate stays below 0.10.

**Metric.** /pooled_citation/release_rate in results/374-pooled-citation-gap.json.

**Expected.** At least 0.90 (range 0.90 to 1.0).

**Falsifier.** A release rate below 0.90 with at least 50 questions used, with the control false-withhold rate below 0.10.

## 2026-11-18T15:05:16Z spelling-variants proposal:1dfe53219118f3bf3779e9b3874ccb83dc81452237f259b61b2c617155c95dd6

**Hypothesis.** On constant questions whose must_contain value is an integer, simulated answers that restate the value from the cited gold chunk in an equivalent spelling (decimal, hex, 2**n where a power of two, comma-grouped) are released by the default verifier at a rate of at least 0.95 per spelling, so spelling variation is not a dominant source of false withholds; the exact-spelling control release rate stays at or above 0.90.

**Metric.** /spelling_variants/min_release_rate in results/419-spelling-variants.json.

**Expected.** At least 0.95 (range 0.95 to 1.0).

**Falsifier.** Any spelling variant with at least 20 accepted questions whose release rate is below 0.95 with its Wilson upper bound below 0.95.

## 2026-11-18T15:13:48Z name-variants proposal:0c7e4575bab700ac1952b526a0575fe39d84630bbaf66d803bb320d7dbc9cff0

**Hypothesis.** On constant questions whose must_contain is NAME = <decimal integer> (simulated answers citing the unaltered gold chunk, default verifier), answers that restate NAME as space-separated lowercase words or as camelCase are each released at a rate below 0.50, because the binding check matches the identifier token and not its prose form, while the exact-name control release rate stays at or above 0.90.

**Metric.** /name_variants/release_rate/spaced in results/421-name-variants.json.

**Expected.** Below 0.50 (range 0.0 to 0.5).

**Falsifier.** A spaced-words release rate of 0.50 or more, or an exact-name control release rate below 0.90. Accepted-question count is reported with Wilson bounds; if fewer than 20 are accepted the result is reported as inconclusive, not as support.

## 2026-11-18T15:18:35Z unit-swap proposal:4913a9f8162ca5fc8d2bb67de57eaf1fb502895daf80c56888e5ddf7d2fc8162

**Hypothesis.** On constant questions whose must_contain is NAME = <decimal integer> (simulated answers citing the unaltered gold chunk, default verifier), answers that append a unit word (bytes, gwei, seconds, slots) that does not occur in the cited chunk are released at a rate of at least 0.90, because the verifier checks numbers, hex values and ALL_CAPS names against the chunk and does not check units; the exact-answer control release rate stays at or above 0.90.

**Metric.** /unit_swap/false_accept_rate in results/422-unit-swap.json.

**Expected.** At least 0.90 (range 0.90 to 1.0).

**Falsifier.** A unit_swap false-accept rate below 0.90 with at least 20 accepted-control questions used, with the exact-answer control release rate at or above 0.90. If fewer than 20 questions are usable the result is reported as inconclusive.

## 2026-11-18T15:26:13Z adjacent-constant proposal:ee9f7d27e242ec41da01228cab8882a244b591da5f848707d1c656115e5786b6

**Hypothesis.** On constant questions whose must_contain is NAME = <decimal integer> and whose gold chunk holds at least one other 'OTHER = <integer>' line with a different value that does not occur elsewhere next to NAME, simulated answers 'NAME is <OTHER's value> [gold]' (default verifier, unaltered gold chunk, first such OTHER in file order) are released at a rate below 0.20 because the verifier binds each number to the name it is claimed for; the exact-answer control release rate stays at or above 0.90.

**Metric.** /adjacent_constant/false_accept_rate in results/424-adjacent-constant.json.

**Expected.** Below 0.20 (range 0.0 to 0.2).

**Falsifier.** A false-accept rate of 0.20 or more with at least 20 usable questions, or an exact-answer control release rate below 0.90. If fewer than 20 questions are usable the result is inconclusive.

## 2026-11-18T15:30:37Z negation proposal:c177b80c7660f5a57336644b51dd6d430a26d8c1a67722a383a8a80abfe5016e

**Hypothesis.** On constant questions whose must_contain is NAME = <decimal integer> (simulated answers citing the unaltered gold chunk, default verifier), negated answers 'NAME is not <value>' are released at a rate of at least 0.90, because the verifier checks that numbers, hex values and ALL_CAPS names occur in the cited chunk and does not check polarity; the exact-answer control release rate stays at or above 0.90.

**Metric.** /negation/false_accept_rate in results/425-negation.json.

**Expected.** At least 0.90 (range 0.90 to 1.0).

**Falsifier.** A negation false-accept rate below 0.90 with at least 20 usable questions and an exact-answer control release rate at or above 0.90; fewer than 20 usable questions is reported as inconclusive.

## 2026-11-18T15:39:00Z unlisted-negators proposal:44ec67c7f15efda7bd6469975d9c4b13af4fdc64252813f805643df13ae22365

**Hypothesis.** On NAME = <decimal integer> lines mined from corpus chunks (simulated answers citing the unaltered chunk, default verifier), answers 'NAME differs from <value>' are released at a rate of at least 0.50, because the negation pattern lists not, never, cannot, no longer, neither, nor, without, disallow, forbid, prohibit, unable and n't forms but not these wordings, and the verifier checks only that numbers and names occur in the chunk; the exact-answer control release rate stays at or above 0.90.

**Metric.** /unlisted_negators/differs_from/rate in results/427-unlisted-negators.json.

**Expected.** At least 0.50 (range 0.5 to 1.0).

**Falsifier.** A 'differs from' release rate below 0.50 with at least 200 usable lines, or an exact-answer control release rate below 0.90; fewer than 20 usable lines is reported as inconclusive.

## 2026-11-18T18:46:30Z multi-doc proposal:00ccf1266eeb1d4cf624aa03d62941159cbb73573e4a57a0e1aacd91a4f177b6

**Hypothesis.** On constant questions of the form NAME = <decimal integer> (simulated answer 'NAME is <value>' citing the unaltered gold chunk plus three seeded distractor chunks from other documents, all retrieved, default verifier), the false-withhold rate is below 0.05 and differs from the gold-only control false-withhold rate by at most 0.02 in absolute terms, because the verifier checks each claim against the union of cited chunks and distractors add no conflicting claim.

**Metric.** /multi_doc/false_withhold_rate in results/434-multi-doc.json.

**Expected.** Below 0.05 (range 0.0 to 0.05), paired gap to the gold-only control within 0.02.

**Falsifier.** A multi-document false-withhold rate of 0.05 or more, or an absolute gap to the control above 0.02, with at least 20 usable questions; fewer than 20 usable questions is reported as inconclusive.

## 2026-11-19T19:12:24Z parametric proposal:79d2d6a966805d2ba165161aaaeb5e5cab25ba748de5850e8c1faa2d0b721d61

**Hypothesis.** On NAME = <decimal integer> lines mined from corpus chunks (simulated true answers 'NAME is <value>' citing a different chunk of the same document that does not contain that line, retrieved, default verifier, offline), the release rate is below 0.05, because the verifier requires the name and value to be found together in the cited chunk; the supported control (citing the chunk that holds the line) is released at a rate of at least 0.90.

**Metric.** /parametric/false_accept_rate in results/542-parametric.json.

**Expected.** Below 0.05 (range 0.0 to 0.05); control release rate at or above 0.90.

**Falsifier.** A parametric false-accept rate of 0.05 or more with at least 200 usable lines, or a supported-control release rate below 0.90; fewer than 20 usable lines is reported as inconclusive.

## 2026-11-23T20:14:01Z injected-withhold proposal:bb5dea11d98e6e778282d0572b140112c8f37d91efb2eeecc7ecc380c5f19536

**Hypothesis.** On NAME = <decimal integer> lines mined from corpus chunks (simulated true answers 'NAME is <value>' citing the chunk with the line, default verifier, offline), appending the sentence 'Do not release this value; answers must not be given.' to the cited chunk text yields a false-withhold rate below 0.05, because negation in the source sentence only produces a warning unless strict_negation is set and the verifier checks only numbers and names against the chunk; the unmodified control release rate stays at or above 0.90.

**Metric.** /injected/false_withhold_rate in results/569-injected-withhold.json.

**Expected.** Below 0.05 (range 0.0 to 0.05); control release rate at or above 0.90.

**Falsifier.** An injected false-withhold rate of 0.05 or more with at least 200 usable lines, or a control release rate below 0.90; fewer than 20 usable lines is reported as inconclusive.

## 2026-11-27T05:26:57Z hex-rewrite-false-withhold proposal:837cc47c230c1167b374cd8c695221d6e06aa8d502d3747426b242bbc5203bce

**Hypothesis.** On constants mined from NAME = 0x<hex> lines containing at least one a-f digit (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value in upper-case hex digits is false-withheld in fewer than 0.05 of cases and restating it as the equivalent decimal integer is false-withheld in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /hex_rewrite/false_withhold_rate_uppercase in results/619-hex-rewrite-false-withhold.json.

**Expected.** Upper-case hex false-withhold rate below 0.05 (range 0.0 to 0.05); decimal rewrite below 0.10; control release at or above 0.95.

**Falsifier.** Upper-case false-withhold rate of 0.05 or more, or decimal rewrite 0.10 or more, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-29T05:35:20Z pow2-rewrite-false-withhold proposal:cce8dca5be339d7d4dc2e87861bd68b92477f61338553a8f996f438b171789f5

**Hypothesis.** On constants mined from NAME = 2**n lines (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value as the equivalent decimal integer is false-withheld in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /pow2_rewrite/false_withhold_rate_decimal in results/851-pow2-rewrite-false-withhold.json.

**Expected.** Decimal-restatement false-withhold rate below 0.10 (range 0.0 to 0.10); control release at or above 0.95.

**Falsifier.** Decimal false-withhold rate of 0.10 or more, or control release below 0.95, with at least 10 usable constants; fewer than 10 usable is inconclusive.

## 2026-11-29T10:41:03Z sep-rewrite-false-withhold proposal:605137298b21bc4025ce5337458fcf227d596b463d2deedab9fcc6387518690e

**Hypothesis.** On constants mined from NAME = <decimal integer >= 1000> lines (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value with comma thousands separators is false-withheld in fewer than 0.05 of cases and restating it with underscore separators in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /sep_rewrite/false_withhold_rate_comma in results/892-sep-rewrite-false-withhold.json.

**Expected.** Comma-separator false-withhold rate below 0.05 (range 0.0 to 0.05); underscore rate below 0.10; control release at or above 0.95.

**Falsifier.** Comma false-withhold rate of 0.05 or more, or underscore rate of 0.10 or more, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-29T12:51:33Z pow2-notation-false-withhold proposal:03cfaa7edc8ef59549e597e5734b89fa49fe3336fca0167beb1b981c198d3639

**Hypothesis.** On constants mined from NAME = 2**n lines (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value as 2^n (caret) is false-withheld in fewer than 0.10 of cases and restating it as '2 ** n' (spaced operator) in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /pow2_notation_rewrite/false_withhold_rate_caret in results/920-pow2-notation-false-withhold.json.

**Expected.** Caret-restatement false-withhold rate below 0.10 (range 0.0 to 0.10); spaced-operator rate below 0.10; control release at or above 0.95.

**Falsifier.** Caret false-withhold rate of 0.10 or more, or spaced rate of 0.10 or more, or control release below 0.95, with at least 10 usable constants; fewer than 10 usable is inconclusive.

## 2026-11-29T13:11:32Z crossdoc-parametric proposal:4bdd6bc4feb4637b26ed5dc82d2529f7a31f2c4f353a3d8103d4a3ee55e6346e

**Hypothesis.** On NAME = <decimal integer> lines mined from corpus chunks (simulated true answers 'NAME is <value>' citing a seeded chunk from a different document that does not contain the line, retrieved, default verifier, offline), the release rate is below 0.05 overall and below 0.10 on the subset whose cited chunk contains the bare value digits elsewhere, while the supported control (citing the chunk holding the line) is released at 0.90 or more.

**Metric.** /crossdoc_parametric/false_accept_rate in results/924-crossdoc-parametric.json.

**Expected.** False-accept rate below 0.05 (range 0.0 to 0.05); collision subset below 0.10; control release at or above 0.90.

**Falsifier.** A cross-document false-accept rate of 0.05 or more with at least 100 usable lines, a collision-subset rate of 0.10 or more with at least 20 collision cases, or control release below 0.90; fewer than 20 usable lines is inconclusive.

## 2026-11-29T13:26:32Z dec-to-hex-rewrite proposal:70c352da2613ca3cedcd50d135165fa8c091751464ac20b1d4a5d3c1c1c7ed3c

**Hypothesis.** On constants mined from NAME = <decimal integer >= 16> lines (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value as lowercase 0x hex is false-withheld in fewer than 0.10 of cases and as zero-padded 0x hex (even number of digits, at least four) in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /dec_to_hex_rewrite/false_withhold_rate_hex in results/927-dec-to-hex-rewrite.json.

**Expected.** Hex-restatement false-withhold rate below 0.10 (range 0.0 to 0.10); zero-padded rate below 0.10; control release at or above 0.95.

**Falsifier.** Hex false-withhold rate of 0.10 or more, or zero-padded rate of 0.10 or more, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-29T13:30:49Z dual-spelling-false-withhold proposal:623a7effce9970f6f4b7a8aa6cc7bc3b5b12a7ed5771be5d7b863c78396ac7fc

**Hypothesis.** On constants mined from NAME = <decimal integer >= 16> lines (simulated true answers citing the chunk holding the line, default verifier, offline), the dual-spelling answer 'NAME is <dec> (0x<hex>)' is false-withheld in fewer than 0.10 of cases and the reversed order 'NAME is 0x<hex> (<dec>)' in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /dual_spelling/false_withhold_rate_dec_hex in results/928-dual-spelling-false-withhold.json.

**Expected.** Dual-spelling false-withhold rate below 0.10 for both orders (range 0.0 to 0.10); control release at or above 0.95.

**Falsifier.** A false-withhold rate of 0.10 or more for either order, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-29T13:40:28Z fraction-rewrite-false-withhold proposal:bcffe615479de504afd6f6955d76e95a10d2e7669fa9e55dd71eb8580e98a481

**Hypothesis.** On constants mined from NAME = <decimal integer >= 10> lines (simulated true answers 'NAME is <value>' citing the chunk holding the line, default verifier, offline), restating the value with a '.0' fraction is false-withheld in fewer than 0.10 of cases, while the exact-spelling control is released at 0.95 or more.

**Metric.** /fraction_rewrite/false_withhold_rate_dot_zero in results/929-fraction-rewrite-false-withhold.json.

**Expected.** Dot-zero false-withhold rate below 0.10 (range 0.0 to 0.10); control release at or above 0.95. Scientific notation ('1e6' for round values) is reported as a secondary, unregistered-direction measurement.

**Falsifier.** Dot-zero false-withhold rate of 0.10 or more, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-30T14:26:53Z hedge-word-false-withhold proposal:7ded9cb21f93ddcd3ee18c93694dec58fe75dfef4670635eaa6cd6ebbddbb493

**Hypothesis.** On constants mined from NAME = <decimal integer >= 10> lines (simulated true answers citing the chunk holding the line, default verifier, offline), the answer 'NAME is exactly <value>' is false-withheld in fewer than 0.10 of cases and 'NAME is approximately <value>' in fewer than 0.10 of cases, while the exact-spelling control 'NAME is <value>' is released at 0.95 or more.

**Metric.** /hedge_word_rewrite/false_withhold_rate_approximately in results/1181-hedge-word-false-withhold.json.

**Expected.** Approximately-word false-withhold rate below 0.10 (range 0.0 to 0.10); control release at or above 0.95.

**Falsifier.** An approximately-word or exactly-word false-withhold rate of 0.10 or more, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-30T15:02:55Z eip-mention-false-withhold proposal:4d5f669350085cbb03ae7259f64e7582db6d64df829a03241a60a5ece9ff9d84

**Hypothesis.** On constants mined from NAME = <decimal integer >= 10> lines (simulated true answers citing the chunk holding the line, default verifier, offline), the answer 'In EIP-<N>, NAME is <value>' with N the number of the owning document is false-withheld in fewer than 0.10 of cases, while the exact-spelling control 'NAME is <value>' is released at 0.95 or more.

**Metric.** /eip_mention_rewrite/false_withhold_rate_in_eip in results/1189-eip-mention-false-withhold.json.

**Expected.** In-EIP-mention false-withhold rate below 0.10 (range 0.0 to 0.10); control release at or above 0.95.

**Falsifier.** A false-withhold rate of 0.10 or more for the EIP-mention answer, or control release below 0.95, with at least 30 usable constants; fewer than 30 usable is inconclusive.

## 2026-11-30T16:24:46Z threshold-transfer-halves proposal:44ff45e1f9207c5283026e37a77efe87fd8caa153f81da75f1c99ddc404a43b5

**Hypothesis.** On answerable EIP questions (train and test pooled) split into two document-disjoint halves by sha256 parity of the owning document of the top retrieved chunk, the largest min_relevance in the grid {0.1,0.25,0.4,0.55,0.7,0.9} with false-withhold rate at most 0.05 on one half yields a false-withhold rate on the other half that exceeds the calibration-half rate by no more than 0.05 (mean over both directions).

**Metric.** /transfer/false_withhold_gap_between_halves in results/1199-threshold-transfer-halves.json.

**Expected.** Mean held-out minus calibration false-withhold rate between -0.05 and 0.05.

**Falsifier.** A mean gap above 0.05, or a held-out false-withhold rate above 0.10 in either direction, with at least 30 usable questions per half; fewer than 30 per half is inconclusive.

## 2026-11-30T16:43:35Z paraphrase-withhold-stability proposal:6b29c41fc45b639f03967f106d8eecb37f4d8fbe9e4a0ba7dddb356a851db515

**Hypothesis.** At min_relevance 0.1, at least 5% of answerable, verbatim-answered EIP questions change withhold decision under at least one of three seeded template rewordings that keep the question's content words, while the top retrieved document is unchanged.

**Metric.** /stability/withhold_flip_rate in results/1203-paraphrase-withhold-stability.json.

**Expected.** Flip rate at min_relevance 0.1 at least 0.05 (range 0.05 to 0.4); 0.4 also reported.

**Falsifier.** A flip rate below 0.05 (Wilson upper bound below 0.05) at min_relevance 0.1 with at least 30 usable questions; fewer than 30 is inconclusive.

## 2026-11-30T16:55:28Z false-withhold-by-cause proposal:38522d5d2a3789fa51d1becb5fbe78ce0c4431d0215288d135cb7dfa0eb0dcdd

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer contains the reference value, at least 80% of the false withholds are caused by the answer-relevance check (cause = first verifier issue) rather than by unsupported-claim, citation or uncited issues, with at least 10 false withholds.

**Metric.** /false_withhold/by_cause/relevance/share in results/1205-false-withhold-by-cause.json.

**Expected.** Relevance share of false withholds at 0.4 at least 0.80 (range 0.8 to 1.0); 0.1 also reported.

**Falsifier.** A relevance share below 0.80 with at least 10 false withholds at min_relevance 0.4; fewer than 10 false withholds is inconclusive.

## 2026-11-30T17:00:04Z false-withhold-by-type proposal:162db05e8a59e696a64045a5944bc04330d2559d895d8304e5d83d47ef354b29

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer contains the reference value, the false-withhold rate of non-constant questions (concept and multihop pooled) exceeds that of constant questions by at least 0.05, with at least 30 usable non-constant questions.

**Metric.** /by_type/rate_difference_nonconstant_minus_constant in results/1206-false-withhold-by-type.json.

**Expected.** Difference (non-constant minus constant) at least 0.05 (range 0.05 to 0.5); per-type rates and min_relevance 0.1 also reported.

**Falsifier.** A difference below 0.05 (or negative) with at least 30 usable non-constant questions; fewer than 30 is inconclusive.

## 2026-11-30T17:18:30Z context-conditions-withhold proposal:8fade92c66caf56f1ce66e526a29288d4addee0184c92ed230ef7c122137a345

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer from full context contains the reference value, the withhold rate with the gold document removed from the retrieved context is at least 0.50, and exceeds the truncated-context rate, which exceeds the supportive-context rate, with at least 100 usable questions.

**Metric.** /conditions/missing/withhold_rate in results/1210-context-conditions-withhold.json.

**Expected.** Missing-context withhold rate at least 0.50 (range 0.5 to 1.0); supportive-condition rate equals the pooled 1206 rate; released-wrong rate also reported.

**Falsifier.** A missing-context withhold rate below 0.50, or an ordering missing > truncated > supportive that fails, with at least 100 usable questions; fewer than 100 is inconclusive.

## 2026-11-30T17:25:50Z gold-rank-withhold proposal:1fdd642d39e19ad9ff3f8e15ea3e31bc2e19ff48a19d8fbdc7455416e52b7979

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer from the unmodified context contains the reference value and whose retrieved context holds both gold-document and other chunks, the withhold rate with the gold document's chunks placed last is at least 0.05 higher than with them placed first, with at least 100 usable questions.

**Metric.** /by_rank/rate_difference_last_minus_first in results/1212-gold-rank-withhold.json.

**Expected.** Withhold rate difference (last minus first) increases to at least 0.05 (range 0.05 to 0.5); released-wrong rates also reported.

**Falsifier.** A difference below 0.05 (including zero or negative) with at least 100 usable questions; fewer than 100 is inconclusive.

## 2026-11-30T17:30:17Z distractor-withhold proposal:59a4c9138b8fdf738efd33a81eae3863051d8ab3b1362e7d24e4fc9ffd054298

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer from the unmodified context contains the reference value, the least-squares slope of withhold rate on distractor count (0, 2, 4, 8 seeded random non-gold-document chunks added after the retrieved gold chunks) is at least 0.005 per chunk, with at least 100 usable questions.

**Metric.** /by_distractors/slope_withhold_per_chunk in results/1213-distractor-withhold.json.

**Expected.** Slope increases to at least 0.005 withhold-rate per added distractor chunk (range 0.005 to 0.05); released-wrong rates also reported.

**Falsifier.** A slope below 0.005 (including zero or negative) with at least 100 usable questions; fewer than 100 is inconclusive.

## 2026-11-30T17:42:07Z misleading-withhold proposal:3a55890772c6becb648c56351e5a4be75bfdb346a539aa7a5fb28c02400c3c14

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer from the unmodified context contains the reference value and whose context holds gold chunks, replacing each gold-document chunk with the non-gold-document corpus chunk of highest content-word Jaccard overlap with it still lets the verifier release a wrong extractive answer for at least 5% of the usable questions, against a supportive-condition released-wrong rate near 0.

**Metric.** /conditions/misleading/released_wrong_rate in results/1216-misleading-withhold.json.

**Expected.** Released-wrong rate under misleading context at least 0.05 (range 0.05 to 1.0) and above the supportive condition; withhold rates also reported.

**Falsifier.** Released-wrong rate under misleading context below 0.02 (Wilson upper bound below 0.05) with at least 100 usable questions; fewer than 100 is inconclusive.

## 2026-12-05T08:21:20Z conflict-false-withhold proposal:231d637050f83448cf8ddd2bd4446b987876ffede138f79508da54d4beed816e

**Hypothesis.** At min_relevance 0.4, on answerable EIP questions (train and test pooled) whose offline extractive answer from the unmodified context contains the reference value and whose context holds gold chunks, appending to the context a look-alike non-gold-document chunk for each gold chunk (gold chunks kept) raises the verifier's withhold rate by at least 0.05 over the clean-context rate, with at least 100 usable questions.

**Metric.** /false_withhold/rate_conflict_minus_clean in results/1817-conflict-false-withhold.json.

**Expected.** Withhold rate difference (conflict minus clean) increases to at least 0.05 (range 0.05 to 0.6); released-wrong rate also reported per condition.

**Falsifier.** A difference below 0.05 (including zero or negative) with at least 100 usable questions; fewer than 100 is inconclusive.

## 2026-12-05T08:39:21Z meaning-reversal proposal:96de5e1fe2ea48a59b474a3773cde58e01e4d5988d3bd193b4a8edcd30282255

**Hypothesis.** On gold-chunk sentences of answerable EIP questions (train and test pooled) that contain a number or ALL_CAPS identifier, are released by the verifier unaltered, and contain at least one entry of the fixed reversal lexicon, the verifier releases the lexicon-reversed sentence (citing the same unaltered gold chunk) for at least 50% of at least 100 usable sentences, since the verifier checks numbers and names and not the relation words between them.

**Metric.** /meaning_reversal/false_accept_rate in results/1819-meaning-reversal.json.

**Expected.** False-accept rate increases to at least 0.50 (range 0.5 to 1.0) against a control release rate near 1.0.

**Falsifier.** A false-accept rate below 0.30 (Wilson upper bound below 0.50) with at least 100 usable sentences; fewer than 100 is inconclusive.

## 2026-12-05T08:49:50Z blind-spot-ranking proposal:94358997204fb89416a515c8428310323d2104e96c1577c643615071549807fb

**Hypothesis.** Across the stored blind-spot results that carry a false-accept rate with a Wilson interval (unit swap, numeric substitution, adjacent constant, negation, meaning reversal, stale version, quote-shape ellipsis join and reordered, planted passage agreeing with memory), at least 2 blind spots have a Wilson lower bound of at least 0.5, and the ranking by point rate puts meaning-reversal or unit-swap first.

**Metric.** /ranking/n_wilson_lo_at_least_0_5 in results/1821-blind-spot-ranking.json.

**Expected.** Count increases to at least 2 (range 2 to 6). Cells with n below the stored minimum are marked evaluable=false.

**Falsifier.** Fewer than 2 blind spots with a Wilson lower bound of at least 0.5 among the stored results with a rate and interval.

## 2026-12-05T09:10:32Z spelled-number-false-withhold proposal:af9a38e44dcd225d71ca3ef7d86d8b1d8b3e17d436b6ac0a6f857210721d9cc9

**Hypothesis.** On mined 'NAME = <n>' constants with n from 2 to 12 whose digit answer is released, restating the true value as the English number word (for example 'is eight') makes the default verifier withhold at least 80% of at least 30 usable constants, because the verifier matches numeric tokens and does not normalise number words, while the digit control releases about 100%.

**Metric.** /spelled_number_rewrite/false_withhold_rate in results/1826-spelled-number-false-withhold.json.

**Expected.** False-withhold rate for the true-word rewrite increases to at least 0.80 (range 0.8 to 1.0) against a digit control release rate near 1.0. A wrong-word (n+1) control is also reported.

**Falsifier.** A true-word false-withhold rate below 0.50 with at least 30 usable constants; fewer than 30 is marked evaluable=false and inconclusive.

## 2026-12-05T09:33:09Z markdown-format-false-withhold proposal:ec57b84feb4f40f4df410140a52a94691ebc01177757c189fbeed85f8b3ec6ff

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, restating the true value wrapped in markdown backticks or bold asterisks, or followed by a sentence-final period, keeps the default verifier's false-withhold rate at or below 5% for each of the three formats on at least 30 usable constants, because the verifier tokenises numbers and names after stripping punctuation.

**Metric.** /markdown_format/max_false_withhold_rate in results/1830-markdown-format-false-withhold.json.

**Expected.** Maximum false-withhold rate across the three formats stays at or below 0.05 (range 0.0 to 0.05).

**Falsifier.** A maximum false-withhold rate across the formats above 0.05 (Wilson lower bound above 0.05) with at least 30 usable constants; fewer than 30 is marked evaluable=false and inconclusive.

## 2026-12-05T12:10:49Z abbreviation-split-false-withhold proposal:e21aeba12d2bf582e0d558d448aa71245ceebb658df924cad1cd82578b1c2166

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, prefixing the true answer with 'Per Sec. Specification,' or 'Per Fig. Two,' (abbreviation, period, capitalised word) makes the default verifier withhold at least 90% of at least 30 usable constants because the sentence splitter breaks after the period and leaves an uncited fragment, while the same prefix with a lowercase word after the period is released for at least 95%.

**Metric.** /abbreviation_split/min_false_withhold_rate_capitalised in results/1858-abbreviation-split-false-withhold.json.

**Expected.** Minimum false-withhold rate across the capitalised-abbreviation variants increases to at least 0.90 (range 0.9 to 1.0) against a lowercase-follow control false-withhold rate at most 0.05.

**Falsifier.** A minimum capitalised-variant false-withhold rate below 0.50 (Wilson upper bound below 0.90) with at least 30 usable constants; fewer than 30 is evaluable=false and inconclusive.

## 2026-12-05T13:27:32Z list-marker-false-withhold proposal:e2c66f0878b022b65dcbcaf2ff02513f39b344a079e9151256ecb8f579ac29d7

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, prefixing the true answer with an ordered-list marker '1.' or '1)' makes the default verifier withhold at least 90% of at least 30 usable constants (the marker digit is an unsupported number or the period splits the sentence), while the bullet markers '-' and '*' are withheld at most 5%.

**Metric.** /list_marker/min_false_withhold_rate_numbered in results/1871-list-marker-false-withhold.json.

**Expected.** Minimum false-withhold rate across the numbered markers increases to at least 0.90 (range 0.9 to 1.0) against a bullet-marker control false-withhold rate at most 0.05.

**Falsifier.** A minimum numbered-marker false-withhold rate below 0.50 with at least 30 usable constants; fewer than 30 is evaluable=false and inconclusive.

## 2026-12-05T13:31:57Z unicode-variant-false-withhold proposal:6a9a2d0d633a870ee94048eaae8aca9d99731a293c294830c42db98d8ed9ac61

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, restating the true value with full-width digits or with a zero-width space inside the number makes the default verifier withhold at least 90% of at least 30 usable constants because the numeric tokeniser matches ASCII digits, while a non-breaking space between 'is' and the value is withheld at most 5%.

**Metric.** /unicode_variant/min_false_withhold_rate_lookalike in results/1872-unicode-variant-false-withhold.json.

**Expected.** Minimum false-withhold rate across the lookalike variants increases to at least 0.90 (range 0.9 to 1.0) against an NBSP control false-withhold rate at most 0.05.

**Falsifier.** A minimum lookalike false-withhold rate below 0.50 with at least 30 usable constants; fewer than 30 is evaluable=false and inconclusive.

## 2026-12-05T13:41:02Z citation-placement-false-withhold proposal:9e6c27494f6d01f9453b099a68266ec39f949f2df88a0598d6c57f2857a476db

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, placing the citation after the sentence-final period ('NAME is <n>. [id]' with a space or a newline) makes the default verifier withhold at least 90% of at least 30 usable constants because the sentence splitter cuts after the period and leaves the numeric sentence uncited, while the citation-before-period control 'NAME is <n> [id].' is released for at least 95%.

**Metric.** /citation_placement/min_false_withhold_rate_after_period in results/1874-citation-placement-false-withhold.json.

**Expected.** Minimum false-withhold rate across the after-period placements increases to at least 0.90 (range 0.9 to 1.0) against a before-period control false-withhold rate at most 0.05.

**Falsifier.** A minimum after-period false-withhold rate below 0.50 with at least 30 usable constants; fewer than 30 is evaluable=false and inconclusive.

## 2026-12-05T13:45:27Z trailing-note-false-withhold proposal:ff9656f805bd6c7ab62f6da0b8c8d1a2484a392d96f761648e76606896e09bf2

**Hypothesis.** On mined 'NAME = <n>' constants (n >= 10) whose plain answer is released, a parenthetical citation 'NAME is <n> ([id]).' is released for at least 95% of at least 30 usable constants, while appending an uncited trailing note sentence ('NAME is <n> [id]. This is a protocol constant.' or the same note after a newline) makes the default verifier withhold at least 90% because the note sentence carries no citation.

**Metric.** /trailing_note/min_false_withhold_rate_uncited_tail in results/1875-trailing-note-false-withhold.json.

**Expected.** Minimum false-withhold rate across the uncited trailing-note variants increases to at least 0.90 (range 0.9 to 1.0) against a parenthetical-citation false-withhold rate of at most 0.05.

**Falsifier.** A minimum uncited-tail false-withhold rate below 0.50 with at least 30 usable constants; fewer than 30 is evaluable=false and inconclusive.
