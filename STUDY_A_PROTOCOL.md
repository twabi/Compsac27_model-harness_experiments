# Study A collection and measurement

This is the proposed main-study protocol for the original Gao–Rexford instance. It extends the [fixed harness protocol](HARNESS_PROTOCOL.md) and retains the same public task, routes, tool interface, 30-second settling rule, 50 decisions, 50 command batches and 600-second session budget. The [pilot](Phase_4_Complete.md) and all scripted controls remain outside the main sample.

## Allocation and decisions

Use a fresh schedule with seed 20261225. Each repeat contains 16 configurations for each of Qwen, DeepSeek and Nano, and H0 and HF for each of GLM and Granite. Each model forms one independently reset, randomized block of arms. The launcher shuffles model order for each repeat and arm order within model. Each assignment starts a new lab. At the proposed 20 repeats the schedule contains 100 blocks and 1,040 assignments.

The proposed minimum acceptable exact-success probability is 0.80. The proposed material difference is 0.05 in mean completeness, equivalent to 2.25 checks on average. These express practitioner preferences and must be set before live collection. At 20 episodes, even 19 perfect runs give a two-sided 95% Wilson lower bound below 0.80. Only 20 out of 20 would clear that threshold. An unresolved decision remains a valid outcome.

## Measurement boundaries

The launcher preserves the full returned choice. Each call has a decision index and a position within that choice. The offline audit records which calls were processed, refused or dispatched. It counts parsable proposals even in the unprocessed suffix of a multi-call decision. A call after the command limit or a passed submission cannot activate a guard. The audit separates these calls from all refusals. The primary invalid dispatch measure uses the effective command recorded at the transport boundary. An acknowledgment or final readback is separate evidence of application.

For R1, the denominator is valid plus invalid positive IPv4 and decimal AS declarations. Malformed, unsupported, missing-target and absent forms do not enter that denominator. The audit independently applies the common target, line, label and batch restrictions to the proposed action. A batch that fails them has no G1 opportunity. For a processed batch passing these restrictions, the audit checks whether G1 would refuse it in any arm and compares that result with actual mediation when G1 is present. It records valid declarations blocked with the rest of the batch. An invalid proposal refused by the common rule cannot count as a G1 interception. Keep the unconditional randomized contrast alongside these conditional counts.

The scripted matched proposals in `test_a.py` use all 18 directed links in H0, I1, G1 and I1+G1. They inject one wrong AS into an otherwise admitted batch and prescribe an immediate correction. A separate fixture includes a line forbidden by the shared filter. These tests verify mediation and detection. They cannot establish that a model repairs a mistake. Any later model-based matched-history probe must have distinct assignments and a separate allowance.

| Feature | Observable response and window |
|---|---|
| I1 | Record every parsable declaration in the decision following the rendered table. The table must survive clipping. A valid pair gives no evidence about whether the model consulted it. |
| G1 | In the next decision, require dispatch of the corrected AS for each on-link address and retention of all valid pairs, including multiplicities. Report ambiguous batches and unavailable follow-up separately. This tests declaration preservation only. |
| I2 | For a uniquely quoted diagnostic, check whether the next decision proposes the same line on that router. A different line alone cannot establish successful repair. |
| I3 | Check both directions at final running-configuration readback for identifiable direct IPv4 route maps. Record unclassified strategies separately and use the routing checks for policy behavior. |
| G2 | After a refusal, check for a dispatched router action before the next stop in the next decision. Record fresh session evidence independently. An action alone does not establish recovery. |
| I4 | For a visible loss, inspect the first later settled comparison after the alert. A terminal-only loss has no response window. |
| I5 | Verify the remaining batch and decision counts in each request. Score the stop source once per episode. Keep output truncation and no-tool responses separate from loop limits. |

The conservative common context allowance remains 114,688 serialized bytes including a 4,096-byte reserve. The smallest route has a 131,072-token window and the output allowance is 16,384 tokens. Bytes are a proxy. The audit records request size, dropped decision indices and call IDs and verifies that complete retained call groups match their replies. The immutable choice and request logs identify the omitted content. Keeping the same clipping rule preserves the order comparison and avoids a route-specific history policy.

## Session and outcome evidence

When the loop ends with an open configuration group, the audit compares its settled baseline with the first independent final session observations. This adds no timed polling or new feedback. A final observation cannot retroactively justify submission or activate I4. Keep missing, conflicting and unrecognized states unknown. Never infer an individual command’s effect within a group of unsettled changes.

The first 45-check vector after settling is the primary outcome. Independently rescore it from the raw observations. Immediately repeat all checks outside the session and record the second vector, changes by predicate and missing repeat evidence. Never substitute the better score. Report changes even at equal totals. Physical route changes and packet loss can both alter results. A repeated vector alone cannot establish the cause. The additional read increases serial lab time without adding model calls.

## Analysis and recovery

The primary family has ten comparisons. For each full-grid model compare I1 against H0 on the pooled invalid proposal rate, G1 against H0 on the proportion of episodes with invalid dispatch, and I1+G1 against H0 on mean completeness. Compare HF against H0 on GLM mean completeness. Compute candidate minus reference. Report exposure and episodes with errors beside pooled rates. Without opportunities the pooled rate is undefined.

The primary analysis resamples complete blocks 10,000 times with model-specific seeds derived from 20261225. Use the same draws across contrasts within a model. Report Bonferroni-adjusted two-sided percentile intervals targeting 95% family coverage. Withhold intervals when a replicate is undefined or the bootstrap is degenerate. Sparse samples can give unreliable bounds. The full-versus-reference report verifies the CDF identities including threshold ties. Prespecified secondary analyses and sensitivity reports in the experiment plan remain separate from this primary report.

Keep every assignment and all attempt costs. Before completion, report lower and upper mean bounds with unavailable outcomes assigned zero and one. Do not issue primary contrasts from an incomplete model grid. Review infrastructure or provider errors before linked fresh-lab replacements. Never replace a valid low score, timeout or other scored termination because it looks unfavorable. Any interrupted charge must be reconciled before restarting. Mixed serving fingerprints flag pooled results for review and suspend adequacy and harm decisions. A fingerprint change may reflect serving software. Unreported revisions remain unknown.

## Operation

Run these from the experiment folder. Only the check queries public endpoint metadata. The local lab controls require Docker and Containerlab.

| Command | Purpose |
|---|---|
| `./study.sh contracts` | Run the offline suites. |
| `./study.sh audit-pilot` | Recompute the new measurements from the read-only pilot ledger. |
| `./study.sh validate-a loss naive lp_only export_only` | Exercise the loss and repair path and compare repeated fixture observations. |
| `./study.sh rehearse-a` | Run a temporary full-size synthetic ledger through restart and analysis. |
| `./study.sh study-a --plan --n 20` | Print the proposed schedule without creating a ledger. |
| `./study.sh study-a --check --n 20` | Check public metadata, rates, image digest and allocation. |
| `./study.sh study-a` | Show progress and cumulative costs. |
| `./study.sh study-a --analysis` | Read the main ledger and print the primary report. |

Paid collection requires explicit authorization. The live interface takes `--live --n N --budget USD --p-star P --margin D`. The cap is cumulative for Study A, including earlier attempts. This is a local reservation estimate, not a provider billing guarantee. The first run freezes the manifest, route data, analysis policy and code version in `.study/study_a.sqlite3`. Changing them requires review. The launcher checks public route metadata at each block boundary, shares the experiment lock, keeps unresolved charges and reuses completed assignments. Use `--retry ID` only after reviewing the failed attempt. No command advances to Study B.
