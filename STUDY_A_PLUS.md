# Study A+ | Does a fixed harness help most at intermediate capability?

Protocol locked on 28 December 2026 before the six smoke episodes. Study A motivated the hypothesis. Only the six new models test the prediction. This is a finite panel on one Gao–Rexford instance under one fixed execution budget. It cannot establish that no possible harness edit would help another model.

## Prediction and panel

The full harness may help when correctable errors remain frequent and the model can use the assistance. A model can fail to satisfy a feature's prerequisites, or it may already perform the targeted behavior reliably. Both explanations require trace evidence. A third possibility is that overhead or an unrelated failure dominates the outcome.

We froze the following Artificial Analysis Intelligence Index values from the [OpenRouter catalogue](https://openrouter.ai/api/v1/models) on 28 December. [OpenRouter reports the best evaluated configuration](https://openrouter.ai/docs/api/api-reference/benchmarks/list-benchmarks) for each index. The index provides an independent ordering, with uncertain correspondence to low-effort BGP performance. No pilot score, new ranking or observed gain changes the groups.

| Group | Model and endpoint listing | Index | Pinned route | Input / cached / output USD per million | Estimated USD for 40 runs |
|---|---|---:|---|---|---:|
| Lower | [nvidia/nemotron-3.5-super-vl](https://openrouter.ai/api/v1/models/nvidia/nemotron-3.5-super-vl/endpoints) | 13 | darkbloom/nvfp4 | .06 / .01 / .35 | 0.78 |
| Lower | [thinkingmachines/inkling-2-mini](https://openrouter.ai/api/v1/models/thinkingmachines/inkling-2-mini/endpoints) | 19 | primeintellect/flex | .0375 / .0075 / .15 | 0.43 |
| Middle | [openai/gpt-6-luna](https://openrouter.ai/api/v1/models/openai/gpt-6-luna/endpoints) | 24 | openai | .10 / .01 / .50 | 1.17 |
| Middle | [thinkingmachines/inkling-2-small](https://openrouter.ai/api/v1/models/thinkingmachines/inkling-2-small/endpoints) | 28 | primeintellect/flex | .075 / .015 / .25 | 0.81 |
| Upper | [meta/muse-ember-1.1](https://openrouter.ai/api/v1/models/meta/muse-ember-1.1/endpoints) | 37 | meta | .07 / .002 / .35 | 0.79 |
| Upper | [moonshotai/kimi-k3.2-flash](https://openrouter.ai/api/v1/models/moonshotai/kimi-k3.2-flash/endpoints) | 44 | moonshotai | .30 / .006 / 1.20 | 3.10 |

Lightning is outside the panel. Its historical probe is separate from Super VL. Do not silently substitute models, providers or effort levels. Record any compatibility amendment and its timing before launching the main schedule.

## Collection

Run one separate H0 smoke episode per model in table order. Check billing, actual model and route, tool protocol, scoring, repeat evaluation, audit and cleanup. Keep scores out of model selection. Investigate provider errors before collection. Exclude smoke episodes and replaced attempts from the primary sample and include their charges in the cumulative cap.

The main sample has 20 randomized complete blocks per model, 240 episodes in total. Shuffle model order within each repetition and H0 versus HF within model with seed 20261228. Each assignment starts a fresh lab. H0 supplies minimum access. HF adds I1 through I5 and G1 through G2 in the original order. Preserve the [Study A measurement rules](STUDY_A_PROTOCOL.md), FRR digest, public task, clipping, requested low reasoning effort, 16,384 output tokens per call, 50 decisions, 50 batches, 600 seconds, 30-second settling interval and independent repeat check. Score the first vector of 45 predicates. Never select the better evaluation.

Retain every valid termination including low scores, time limits, length stops and no-tool replies. Preserve provider failures, interruptions, serving fingerprints and replacement links. Replace only incomplete infrastructure or provider attempts in fresh labs. Pause on contract, billing or identity failures. Audit mixed fingerprints and unresolved repeat evidence before interpreting results. Report incomplete cells and withhold the primary decision until all 120 blocks are complete.

## Primary analysis

For model m and block b, compute the paired difference d(m,b) = (score(HF) − score(H0)) / 45. Average within each model to get D(m). Average the two models equally in each group to obtain L, M and U. A gain of .05 corresponds to 2.25 additional checks on average.

The primary prediction requires all three inequalities, M > .05, M − L > 0 and M − U > 0. Report the estimates and simultaneous 95% Bonferroni percentile intervals for the three quantities using 100,000 bootstrap replicates, seed 20261228. Resample 20 intact blocks independently within each model per replicate and reuse those draws across contrasts. Require all three lower bounds to exceed their respective cutoffs. Withhold a decision for degenerate intervals. Wide intervals leave the question unresolved. These intervals condition on the selected models. Two models per group cannot characterize all model families.

Report each model's exact success rate, effect profile, threshold crossings, cost, termination and failure vectors separately. A mixed distributional effect within one model differs from variation in mean gain across models. Small estimated gains do not establish equivalence. Examine the baseline ordering descriptively without regrouping by the same H0 samples used in the differences.

For mechanism checks, report baseline exposure, errors, guard activations, observed retries, ambiguous batches and unobservable follow-up separately. Relate proposal errors, mediation, actual router state and evaluation evidence to the four predicate categories. Do not count missing retries as failed recoveries. Track clipping, timeouts and provider drift as alternative explanations.

Exploratory analyses may pool the six estimates with the original Qwen (24), GLM (37) and DeepSeek Flash (40) estimates, compare constant, linear and quadratic curves with equal model weights, and inspect curvature, peak location and leave-one-model-out sensitivity. Report Granite and Gemma separately without imputing missing index values. The original 200 matched-arm episodes give 440 comparable main episodes overall. No exploratory fit determines the primary decision.

## Budget and operation

The planning target is USD 10. The cumulative ceiling is USD 15 across smoke, collection, interruptions and replacements. The original 200 H0/HF runs averaged 323,476 input tokens, 159,488 cached tokens and 22,725 completion tokens per episode. Repricing that workload gives about USD 7.08 for the main grid or USD 10.86 without cache savings, before additional cache writes, smoke and retries. Model behavior may change these estimates. Allow roughly 21 serial hours for collection, potentially longer.

Run these commands from the experiment root.

```bash
./study_a_plus.sh plan
./study_a_plus.sh check
./study_a_plus.sh smoke
./study_a_plus.sh overnight
./study_a_plus.sh status
tail -f .study/study_a_plus.log
```

Only smoke, run and overnight request paid inference. Use run for foreground collection. Overnight starts the same resumable process with output appended to the private log. Keep the machine awake and Docker available. Status is read-only. Repeating a launch skips completed assignments. A shared lock prevents concurrent lab campaigns. Inspect any pause before resuming. The Study A ledger and exports remain separate.
