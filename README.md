# The Implications of the Model-Harness Pair on Task Quality Outcomes

This repository accompanies the BGP configuration study by Ahmed Twabi. It contains the task, experiment code, original run exports, analysis programs, and figure sources. The paper compares minimum access (`H0`) with a seven-feature harness (`HF`) on 11 models. The full harness completed 95 of 220 attempts, compared with 109 under minimum access. The model-level results vary considerably.

**Start with [Table II](paper/tables/table2.csv)** for the model comparisons, [the 1,040 selected episodes](paper/tables/episodes.csv) for individual observations, or [the figure index](#figure-index) for plots and source code. The numbering follows the December 30, 2026 manuscript. The manuscript itself is separate.

## Reproduce the paper offline

Use Python 3.11 through 3.14 with NumPy and Matplotlib. The release was checked on Linux with Python 3.14.4, NumPy 2.3.5 and Matplotlib 3.10.7. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

After dependency installation, the analysis needs no network access, API key, router lab, or private database. It checks [input hashes](inputs.sha256), reconstructs the original Study A report, computes the distributions, rechecks the raw predicate observations and their repeats, validates Table II and redraws the empirical figures. It overwrites generated tables and plots in place. The saved run exports stay unchanged.

| Command | Purpose |
|---|---|
| `python reproduce.py --verify-only` | Check all released input hashes using only the standard library. |
| `python reproduce.py --tables-only` | Recompute the numerical evidence and run the paper checks without rendering figures. |
| `python reproduce.py --diagrams` | Also compile Figures 1–4. Requires Bash and a TeX installation with pdfLaTeX, standalone, TikZ and mathptmx. |
| `python reproduce.py --all --diagrams` | Rebuild the paper and all supplemental analyses and plots, including the Study A+ tests. |

The [collection guide](COLLECTION.md) describes how to check the original experiment schedules and how to collect fresh data in a separate directory. Fresh collection requires paid inference, Docker and Containerlab. Exact numerical reproduction uses the archived runs.

## Which runs enter the paper?

There are **two different totals of 1,040**. The first study collected 1,040 main episodes on five models. The paper uses 800 of those episodes and 240 from the six additional models in Study A+. The [attempt index](paper/tables/attempts.csv) gives one row per JSON file, with the assigned block, model, arm, status, cohort and path.

| Export directory | Paired H0/HF | Paper ablations | Other completed arms | Smoke | Replaced attempts |
|---|---:|---:|---:|---:|---:|
| [Study A](results/study_a) | 200 | 600 | 240 | 0 | 17 |
| [Study A+ main](results/study_a_plus/main) | 240 | 0 | 0 | 0 | 5 |
| [Study A+ smoke](results/study_a_plus/smoke) | 0 | 0 | 0 | 6 | 0 |
| **Total** | **440** | **600** | **240** | **6** | **22** |

- **Paired comparisons** use 11 models × 20 randomized blocks × 2 harnesses. Match arms by model and `block`. An episode is one execution. A block can contain multiple arms.
- **Ablations** use Qwen, DeepSeek and Gemma × 20 blocks × 10 extra arms. These comprise seven single features and three subsets. With H0 and HF this gives 12 arms on those models. Figure 5 reuses their 120 paired runs, so the 720 observations in that figure do not add another 120 to the paper total.
- **Other completed arms** are `order`, `all`, `router` and `inert`. The broader analyses cover all 1,280 main episodes. Exclude these four arms when computing paper totals.
- **Reviews and smoke tests** remain available for audit. Only completed main runs enter the paper. Low scores, length stops, timeouts and other valid terminations remain in the sample. Every review job has a completed replacement.

[The selection script](scripts/audit.py) applies these rules, checks the 52 model-arm cells and writes [episodes.csv](paper/tables/episodes.csv). Its `path` column leads to the original JSON. Look in `assignment` for the randomized schedule and image, `reasoning_trace` for model responses and proposed calls, `execution_log` for dispatches and refusals, `audit` for measured events, `metrics` for cost and termination, and `property_results` and `repeat_property_results` for the 45 checks. These logs contain model-generated text and commands. Treat them as observations.

## Setup, notation and Table I

| Manuscript item | Source and interpretation |
|---|---|
| Sections I–II, equations 1–11 | The definitions and propositions are mathematical. The 44-of-45 illustration and Figure 3 are examples. [Distribution functions](analysis/analyze_study_a.py) implement the empirical CDF, threshold success, quantiles, variance bound, signed areas and Wasserstein distance. [The decision loop](benchmark/scripts/harness_loop.py) implements the execution sequence. |
| Section III, task | [Task JSON](benchmark/tasks/bgp_gao_rexford/bgp_gao_rexford.json) and [generator](benchmark/tasks/bgp_gao_rexford/make_task.py) define seven routers in seven autonomous systems, nine links and the Gao-Rexford policies. [Solutions](benchmark/tasks/bgp_gao_rexford/solutions) and [validation logs](benchmark/tasks/bgp_gao_rexford/validation) cover the reference and five controls. |
| 45 binary requirements | The property IDs in `intent.properties` yield 9 session, 21 reachability, 11 export and 4 preference checks. [Evaluator](benchmark/src/benchmark/evaluator/property.py) and [independent readback](analysis_a_plus/analyze.py) implement the checks. [Summary](paper/tables/summary.json) counts them by prefix. |
| FRR 8.4, lab and timing | [Pinned image](benchmark/scripts/validate_harness.py), [lab setup and 30-second wait](benchmark/scripts/pilot.py), [Containerlab implementation](benchmark/src/benchmark/infrastructure/containerlab.py) and each run's `assignment.image`. The runner overrides the template image tag with the recorded digest. |
| Limits and model settings | [Request builder](benchmark/scripts/smoke_bgp.py) sets low reasoning effort, 16,384 output tokens, 50 decisions, 50 command batches and 600 seconds. [Context renderer](benchmark/scripts/interventions.py) enforces 114,688 serialized bytes with a 4,096-byte reserve. [Model identifiers](analysis_paper1/tables/model_regimes.csv) map short names to provider IDs. |
| [Table I](paper/table1.tex) | [Harness protocol](HARNESS_PROTOCOL.md), [features](benchmark/scripts/interventions.py), [stop gate](benchmark/scripts/harness_loop.py), [contract tests](benchmark/scripts/test_harness.py) and [scripted controls](benchmark/scripts/validate_harness.py). The assumed limitations and prerequisites are design judgments. Their observed frequencies come from the probes. |
| Zero violations and zero repeat disagreements | [Audit](scripts/audit.py) checks `audit.violations`, recomputes each bit from the raw observations, compares scores and requires matching repeat vectors. The repeat is a stability check on the same run. |

**Identifier translation.** In the archived code, `G1` is the invalid-AS guard (paper `E1`) and `G2` is the stop gate (paper `E2`). The raw arm `I1+G1` is `I1+E1`, `information` is `Info`, and `control` is `Ctrl`. In the paper, G1 through G4 label outcome regimes. The episode index retains both arm names.

## Numerical results by manuscript section

### Reading the scores and Table II

A run passing *k* checks scores *k*/45. Exact completion requires all 45. A change of 0.01 in a probability or normalized mean equals one percentage point (pp). Compute differences before rounding. Within a model and arm, the empirical CDF at *k*/45 is the fraction of the 20 scores at or below *k*. At this sample size the fifth percentile is the minimum.

[Table II in LaTeX](paper/table2.tex) is the manuscript extract. [Its CSV](paper/tables/table2.csv) retains the printed precision. [check_table.py](scripts/check_table.py) independently recomputes its values from the paired episodes and checks every printed number. [Model summaries](analysis_paper1/tables/model_regimes.csv) and [group summaries](analysis_paper1/tables/regime_summary.csv) provide the underlying estimates.

| Table II columns | Calculation |
|---|---|
| Mean quality | Sum of the 20 integer scores divided by 900, expressed as a percentage. |
| Exact completion | Perfect runs divided by 20, expressed as a proportion. All changes compare HF with H0. |
| Fifth percentile | Difference between the two minima, divided by 45 and multiplied by 100. |
| Distance and gap | Sum the absolute CDF differences at *k* = 0 through 44, then divide by 45 to get W₁. Subtract the absolute change in normalized mean to obtain the mixing gap. |
| Effect type | Compare H0 CDF minus HF CDF across thresholds. Positive and negative indicate one-sided dominance, mixed indicates both signs, and null indicates equality. |
| W/T/L | Count higher, equal and lower HF scores within the same block. Group rows sum these counts and average the model summaries with equal weights. Use `mean_model_W1` and `mean_model_gap` for group rows. Distances between averaged CDFs can differ. |

### Section IV opening and RQ2

**Worked example.** Under H0, DeepSeek had 19 perfect runs and [one zero](results/study_a/runs/bgp_gao_rexford/main-deepseek-10-H0_attempt510.json), giving 855 passed checks. Under HF, 18 perfect runs plus [26](results/study_a/runs/bgp_gao_rexford/main-deepseek-2-HF_attempt77.json) and [33](results/study_a/runs/bgp_gao_rexford/main-deepseek-5-HF_attempt241.json) gave 869. The gain of 14 checks out of 900 raised the mean from 95.0% to 96.6% while exact completion fell from 95% to 90%. [All 20 scores per cell](paper/tables/model_counts.csv) make this calculation repeatable for every model.

| Result | Source |
|---|---|
| 109 → 95 complete runs out of 220 per arm, mean 69.3% → 68.1%, 65 wins, 79 ties and 76 losses | [Pooled results](paper/tables/summary.json), computed only from paired episodes by [audit.py](scripts/audit.py). |
| Inference spend USD 5.24 → USD 7.73, up 47.4% | Sum `metrics.cost_usd` for the 220 completed runs per arm before rounding. See [summary](paper/tables/summary.json) and [costs by model](analysis/tables/arm_summary.csv). This excludes replacements, smoke and ablation spend. |
| Nemotron +22.4 pp, GPT-6-Luna −18.9 pp, and all other model changes | [Table II](paper/tables/table2.csv), column `change_pp`. |
| 53.9% model, 0.03% harness, 2.01% interaction, ratio 74.3 | [Variance decomposition](analysis_paper1/tables/variance_decomp.csv). [analyze_paper1.py](analysis_paper1/analyze_paper1.py) divides each sum of squares by total variation across 440 scores. The ratio uses unrounded interaction and harness sums of squares. |
| Four mean and four exact reversals when changing harnesses, five when changing metrics under HF | [All 55 comparisons](paper/tables/comparisons.csv). Sum the three flip columns. A reversal requires opposite strict orderings. A tie on either side cannot reverse. The Kimi/Qwen example uses the same rows. |
| Checklist I3 on Qwen, DeepSeek and Gemma (+16.0, 0.0, −19.7 pp), alert I4 on Gemma and DeepSeek (+19.4, −20.0 pp) | [Effect profiles](analysis/tables/effect_profiles.csv). Select model and arm and multiply `delta_mu` by 100. DeepSeek has zero W₁ under I3. |
| Qwen I1 and E1 each +13.3 pp, together +3.2 pp. Gemma I1 +18.1 pp, together −16.8 pp. DeepSeek Info −1.3 pp, Ctrl −15.0 pp | Same [effect profiles](analysis/tables/effect_profiles.csv), using the raw names above. Each change uses the same model's H0. |
| All six empirical combinations depart from additivity | [Interaction table](analysis/tables/interactions.csv). For each model, compare the joint change at each threshold with the sum of the two separate changes. The pairs are I1 with E1 and Info with Ctrl. See `additive_in_dist` and the integrated absolute discrepancy. |

### RQ3, threats to validity and conclusion

The outcomes define the regimes. Probes help investigate them after classification. [The classifier](analysis_paper1/analyze_paper1.py) assigns positive dominance to G1 first. Among the others, G2 requires W₁ below 0.02 and unchanged completion. G3 covers W₁ from 0.02 to 0.15 inclusive. G4 requires W₁ above 0.15 and a mean change below −0.15. These descriptive cutoffs cover the observed panel. They are separate from the four mathematical effect types.

| Result | Where to check it |
|---|---|
| G1, G2, G3 and G4 contain 3, 2, 4 and 2 models. Group membership accounts for 81.3% of variation in mean change and 67.0% in W₁. | [Group summaries](analysis_paper1/tables/regime_summary.csv) and [plot data](analysis_paper1/tables/paper1_summary.json). Each percentage is one minus the ratio of within-group to total squared deviations across the 11 model estimates. The same sample defines and describes these groups. |
| G1. Qwen completes 11 → 13, with variance 0.10341 → 0.04813. Nemotron completes 4 → 7 and has 10 first-turn length stops at zero. Its HF variance reaches about 94% of the bound. Granite completes 0 → 0. | [Counts](paper/tables/model_counts.csv), [variance columns](analysis_paper1/tables/model_regimes.csv) and [episodes](paper/tables/episodes.csv). Filter Nemotron HF by `stop=length`, `turns=1`, `score=0`. The variance ratio divides population variance by mean × (1 − mean). |
| G2. Muse completes 20 → 20 and has 56 → 12 batches with diagnostics. GLM completes 13 → 13 and hits the command limit in 10 of 14 incomplete episodes. | [Counts](paper/tables/model_counts.csv), columns `exact`, `diagnosed_batches` and `command_cap_incomplete`. The 10 is the sum of five under each harness. |
| G3. The mean falls 2.4 pp and completion falls 13.8 pp. Both Inkling models lose four completions. DeepSeek and Kimi minima shift by +57.8 and −71.1 pp. | [Table II](paper/tables/table2.csv) and [integer scores](paper/tables/model_counts.csv). Mini moves from 11 to 7 completions and Small from 14 to 10. The minima change from 0 to 26 and 32 to 0, respectively, out of 45. |
| G4. Gemma completes 3 → 0 and Luna 6 → 1. Mean changes are −17.9 and −18.9 pp. | [Counts](paper/tables/model_counts.csv) and [Table II](paper/tables/table2.csv). GLM and Gemma have crossing CDFs with losses differing by about 16.6 pp. |
| Invalid peer declarations reach routers in 19 → 0 episodes. In G4 the invalid proposal rate rises from 0.4% to 5.0%. | [Pooled counts](paper/tables/summary.json) and [group probes](analysis_paper1/tables/regime_probes.csv). Dispatch counts episodes with at least one invalid dispatch. R1 counts proposals, including blocked ones. The denominators differ. |
| G1 invalid peer declarations fall 9.7% → 5.8% and missing route maps 31.7% → 18.3%. G2 and G3 baseline R1 rates are below 0.5%. G3 diagnostics rise 11.1% → 17.9%. | [Per-model exposures](analysis/tables/probes_exposure_rates.csv) and [group probes](analysis_paper1/tables/regime_probes.csv). Pool opportunities within each model and arm, then average the rates across exposed models. [Probe code](benchmark/scripts/harness_audit.py) and [denominators](analysis/analyze_study_a.py) distinguish invalid declarations, diagnosed batches and missing direct route-map attachments. Unclassified opportunities are excluded. |
| G3 export pass rate falls 5.2 pp. G4 reachability and export pass rates fall 23.6 and 18.4 pp. | [Layer changes](analysis_paper1/tables/regime_categories.csv), column `delta_pp`. For each layer, divide satisfied predicates by all opportunities in that layer. |
| Gemma HF has eight zero scores, five ending at the token limit, and five other session-only scores. Luna HF establishes all sessions 19 times. Six runs share a score of 22 and fail 19 of 21 reachability checks. | [Counts](paper/tables/model_counts.csv) and [episodes](paper/tables/episodes.csv). Inspect `length_at_zero`, `only_sessions` and `all_sessions`. The six Luna rows share the same `failed_ids` and each has `reach=2`. The audit checks that the failed IDs match. |
| Section V. All ten estimable simultaneous 95% intervals for mean changes include zero. Muse has no variation. | [Paired contrasts](analysis/tables/hf_paired_contrasts.csv), columns `bonf11_low` and `bonf11_high`. [Bootstrap implementation](analysis/analyze_study_a.py) samples 20 whole block differences with replacement 10,000 times per model. The seed is 20261225 plus its zero-based position in `MODEL_ORDER`. The tail probability is 0.05/(2 × 11). The separate `ci95` columns are unadjusted. |
| Abstract and conclusion | The four responses follow the group counts above. Opposite effects follow the single-feature rows of [effect profiles](analysis/tables/effect_profiles.csv). The claim about model ordering follows the [strict pairwise reversals](paper/tables/comparisons.csv). These are observations on one task and budget. |

## Figure index

Figures 1–4 are the manuscript's TikZ drawings with standalone wrappers. [build.sh](paper/diagrams/build.sh) compiles them. The remaining six figures are generated by [plot_paper1.py](analysis_paper1/figures/plot_paper1.py). Each empirical PDF has a PNG beside it. The original file stems predate the final paper numbering.

| Figure | What it shows | Source or generator | Inputs |
|---|---|---|---|
| [1](paper/diagrams/figure1.pdf) | Model, mediation, environment and feedback | [TikZ](paper/diagrams/figure1.tex) | Execution semantics in Section II, illustrated by [harness_loop.py](benchmark/scripts/harness_loop.py). |
| [2](paper/diagrams/figure2.pdf) | Assumption, specification and evidence for the completion gate | [TikZ](paper/diagrams/figure2.tex) | Table I, E2. The raw gate is G2. |
| [3](paper/diagrams/figure3.pdf) | Trajectories and score probabilities | [TikZ](paper/diagrams/figure3.tex) | Illustrative probabilities 0.4, 0.3, 0.2 and 0.1. Two states scoring 0.7 contribute 0.5 in total. Including the state scoring 0.2 gives a CDF of 0.6 at 0.7. |
| [4](paper/diagrams/figure4.pdf) | Experimental pipeline | [TikZ](paper/diagrams/figure4.tex) | Task, model panel, harness and evaluator settings in Section III above. |
| [5](analysis_paper1/figures/p1_fig_feature_ablation.pdf) | Individual features and bundles | `plot_fig_feature_ablation` | [Effect profiles](analysis/tables/effect_profiles.csv). The three selected models and eleven candidate arms use their respective H0 baselines. |
| [6](analysis_paper1/figures/p1_fig1_regime_map.pdf) | Mean change versus W₁ | `plot_fig1_regime_map` | [Model estimates](analysis_paper1/tables/model_regimes.csv) and [group fit](analysis_paper1/tables/paper1_summary.json). |
| [7](analysis_paper1/figures/p1_fig2_regime_cdfs.pdf) | Equal-weight group CDFs | `plot_fig2_regime_cdfs` | [CDF arrays](analysis_paper1/tables/paper1_summary.json) and [annotations](analysis_paper1/tables/regime_summary.csv). Each model contributes equally at each threshold. |
| [8](analysis_paper1/figures/p1_fig3a_mean_vs_exact.pdf) | Mean and exact success changes | `plot_standalone_splits` | [Model estimates](analysis_paper1/tables/model_regimes.csv), `delta_mu_pp` and `delta_exact_pp`. |
| [9](analysis_paper1/figures/p1_fig4a_bgp_layers.pdf) | Pass-rate changes in four routing layers | `plot_standalone_splits` | [Layer changes](analysis_paper1/tables/regime_categories.csv). |
| [10](analysis_paper1/figures/p1_fig4b_incapability_probes.pdf) | Error-rate changes and baseline rates | `plot_standalone_splits` | [Probe rates](analysis_paper1/tables/regime_probes.csv), rows R1–R3. |

## Supplemental analyses and release notes

- [Unified analysis](analysis/analyze_study_a.py) computes distributions for 64 model-arm cells, including the 12 additional cells outside the paper. [Failure forensics](analysis/failure_forensics.py) and [plots](analysis/figures/plot_study_a.py) use the broader collection. The archived [Study A report](results/study_a/primary_analysis.json) is reconstructed by [replay_primary.py](scripts/replay_primary.py) using the original statistical code with an in-memory database. Its original ten contrasts are separate from the paper's 11-model comparison.
- [Additional analyses](analysis/angles/analyze_angles.py) and [their figures](analysis/angles/figures/plot_angles.py) examine caching, inert controls, pathways, bundling and serving variation. [Study A+ analysis](analysis_a_plus/analyze.py) and [figures](analysis_a_plus/figures/plot.py) address the extension's separate prespecified comparisons. Its [summary](analysis_a_plus/tables/summary.json) retains the review flag for mixed serving fingerprints. See [fingerprints](analysis/tables/fingerprints.csv) for the wider panel.
- The release keeps the run JSONs intact. It replaces absolute ledger paths in three session summaries with relative paths and excludes credentials, private ledgers and unrelated data. The optional ledger-only cross-check in Study A+ is outside the export-based workflow. The benchmark retains its [existing license](benchmark/LICENSE).
- The plotting scripts live next to their outputs. The extension explicitly selects the original five models from the merged analysis. The paper script computes strict reversals before any display tie-breaking. Plot appearance can vary with fonts, and PDF metadata can vary across software versions.
