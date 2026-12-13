# Factorized comparative-advantage prediction

**Development decision: STOP.** Explicitly predicting rescue and harm yielded no reliable targeting or cost advantage over the existing formulations. At 1.019 s/query, the best new point was query-only preselection with separate rescue and harm predictors. It reached 45.11% exact match (EM) against 43.95% for cost-matched random preselection, a gain of **1.16 percentage points** (paired pointwise 95% interval **−2.28 to +4.70 pp**, familywise **−4.53 to +7.11 pp**). Direct signed-benefit regression reached 45.31% at the same budget. All three factorized answer-first methods fell below random preselection at every prescribed budget. These are retrospective development results.

## Scope and separation

The compatible TriviaQA cache contains 1,280 paired Qwen2.5-1.5B-Instruct and Qwen2.5-14B-Instruct results. The earlier benefit-aware extension used all 1,280: 1,024 to fit, 128 to calibrate, and 128 to assess. The engineering smoke run repeats eight IDs. Earlier Phi-based data lack the required Qwen small-model outputs and features. The separate timing export covers the already-used calibration and assessment cohort. The cache therefore supports a newly separated internal holdback, with historical exposure to those questions. [Evidence audit](INFORMATION_HEADROOM.md), [paired-cache provenance](../results/benefit_provenance.json).

We allocated the 1,024 historical fitting queries to 512 fit, 256 calibration and 256 evaluation using a salted hash of normalized question text. Splits are disjoint by ID and normalized text. The runner refits all models on the 512 rows and writes the calibration thresholds before loading evaluation records. The 256 previously inspected calibration/assessment rows were excluded. The reserved 512 and the consumed confirmatory test were untouched. The frozen protocol records the candidate set, allocation and budget grids, bootstrap, and decision rule. An initial run halted before loading the holdback when one calibration query had a negative strong-minus-small cost gap. The oracle was generalized to handle either cost ordering before evaluation. The candidate set and decision rule stayed fixed. [Protocol](../results/factorized_advantage/protocol.json), [calibration record](../results/factorized_advantage/calibration_freeze.json).

An independent repeat of this size would require 256 previously unused, nonreserved official training questions with prior IDs and normalized texts excluded. The minimum collection for that design is 256 small QA calls with the ordinary hidden-state hook and 256 strong QA calls, with paired EM and warm service times. IC calls are unnecessary. This sample size gives an independent development estimate and may still have limited precision for harms. No such inference was run.

## Scores and cost comparisons

Let $Y_S,Y_T\in\{0,1\}$ be the paired EM labels and $D=Y_T-Y_S$. Rescue is $D=1$, harm is $D=-1$, and the expected value of switching is $E[D\mid x]=P(D=1\mid x)-P(D=-1\mid x)$. The refit cheap baseline ranks by $1-P(Y_S=1\mid x)$. The direct baseline uses the clipped ridge estimate of $D$ with the archived regularizers. An additional control reproduces the original cost-adjusted ridge formulation with its calibration utility and penalty grid. Archived weights would have seen the holdback, so the baseline formulations were refit alongside the candidates:

- **Separate rescue and harm.** Two regularized logistic marginals, scored by their difference.
- **Disagreement × win.** With $q=P(D\ne0\mid x)$ and $w=P(D=1\mid D\ne0,x)$, score $q(2w-1)$.
- **Rescue + harm prior.** Fit a rescue predictor and use $P(Y_S=1\mid x)\,\widehat P(Y_T=0\mid Y_S=1)$ for harm. Estimate the latter from fit labels with a $\mathrm{Beta}(1/2,1/2)$ prior. No second-stage model trains on fitted confidence scores.

Both architectures use the same predictors within their feature family. Query-only preselection uses fit-only word TF–IDF and generates only the selected model's answer. The answer-first cascade uses standardized cached 1,536-dimensional prompt features and pays for the completed small answer before escalation. For strong-route probability $a$, per-query warm QA times $S,T$, and feature/scoring time $P$, total cost is $S+a(T-S)+P$ for preselection and $S+aT+P$ for the cascade. Direct model endpoints bypass feature acquisition. Mean CPU overhead was **0.137–0.184 ms** for query-only features and **0.116–0.145 ms** for the hidden-feature policies. The GPU measurements come from the compatible historical warm NF4 QA cache. The CPU timing is local, so their sum is service-time replay. There is no assumed prefill or KV-cache saving.

We used allocations and budget fractions of 10%, 25%, 50% and 75%. Allocation quotas rank holdback scores without labels and isolate targeting under equal expected strong calls. Budget fractions $u$ define $B=E[S]+u(E[T]-E[S])$, giving **0.467, 0.674, 1.019 and 1.363 s/query** on the holdback. Random preselection chooses strong with probability $u$ independently of the query. For each learned family, we interpolated the closest bracketing calibration-threshold policies by holdback mean cost alone. A secondary replay fixes the mixture weights on calibration and compares against random at its realized holdback cost. Both use cohort-level mixtures without per-query runtime knowledge.

## Results

The holdback had 65 shared successes, 96 shared failures, 85 rescues and 10 harms. Small-only achieved **29.30% at 0.329 s/query**, strong-only **58.59% at 1.708 s/query**. Perfect correctness selection would reach **62.50%**. The full correctness-and-cost oracle already reaches that ceiling at the midpoint budget by paying for rescue switches only. The reported headroom share is the gain over matched random divided by the gain of that unattainable oracle over matched random. Negative shares reflect underperformance relative to random.

| Architecture and score | Rescue recall at 50% allocation | Harms per 100 queries at 50% allocation | Signed gain over small at 50% allocation | EM at 1.019 s/query | Gain vs. matched random (95% pointwise) | Oracle headroom |
|---|---:|---:|---:|---:|---:|---:|
| Random preselection | 50.00% | 1.95 | +14.65 pp | 43.95% | reference | 0% |
| Query-only correctness | 44.71% | 1.56 | +13.28 pp | 41.78% | −2.17 [−5.98, +1.58] pp | −11.7% |
| Query-only direct | 50.59% | 2.34 | +14.45 pp | 45.31% | +1.36 [−2.31, +5.04] pp | 7.3% |
| Query-only separate | 54.12% | 2.73 | +15.23 pp | 45.11% | +1.16 [−2.28, +4.70] pp | 6.3% |
| Query-only disagreement | 54.12% | 3.12 | +14.84 pp | 44.82% | +0.88 [−2.48, +4.72] pp | 4.7% |
| Query-only harm prior | 50.59% | 2.73 | +14.06 pp | 44.27% | +0.32 [−3.46, +3.71] pp | 1.7% |
| Answer-first cheap confidence | 49.41% | 1.17 | +15.23 pp | 40.88% | −3.07 [−6.76, +0.88] pp | −16.5% |
| Answer-first direct | 48.24% | 2.73 | +13.28 pp | 41.08% | −2.86 [−6.39, +0.57] pp | −15.4% |
| Answer-first separate | 45.88% | 3.12 | +12.11 pp | 40.28% | −3.66 [−7.29, −0.43] pp | −19.7% |
| Answer-first disagreement | 45.88% | 2.73 | +12.50 pp | 39.53% | −4.41 [−8.15, −1.29] pp | −23.8% |
| Answer-first harm prior | 47.06% | 2.73 | +12.89 pp | 40.46% | −3.49 [−7.00, −0.24] pp | −18.8% |

At the midpoint, the original-style cost-adjusted direct control was 0.48 pp below random in query-only preselection and effectively reproduced random using the direct endpoints in the answer-first architecture. Fixing the mixture on calibration gave the query-only separate model **+0.98 pp** versus random at its realized cost. Its fixed-rate gain over direct at 50% allocation was **+0.78 pp** (familywise 95% **−2.34 to +3.52 pp**). The best new economic gain at any prespecified budget was **+1.16 pp**, under the 3 pp development threshold. No candidate met the joint gate.

The refit hidden correctness probe had **0.752 AUROC** for small-model correctness but **0.470** when its routing score ranked rescues. The query-only analogues were **0.620** and **0.421**. Across the new formulations, rescue-ranking AUROC ranged from **0.495 to 0.509** with query-only features and **0.485 to 0.489** with hidden features. The query-only disagreement model's explicit harm probability had **0.724 AUROC** on just ten harms. Its greater rescue recall at 50% also came with more harmful escalations than direct regression, limiting net benefit. The hidden correctness score therefore captured a different target from rescue. At the midpoint budget, the separate rescue/harm cascade could afford strong on 42.50% of queries versus random preselection’s 50%. Its weak targeting did not offset that allocation disadvantage.

Intervals use 10,000 paired query-bootstrap resamples. Each draw preserves paired labels, scores and costs, recomputes quotas or cost matching, and keeps the calibration rules fixed. They reflect evaluation-query variation conditional on the fitted models and historical cohort, with no refit or hardware uncertainty. The report table uses pointwise intervals. The aggregate includes familywise intervals for 48 economic contrasts and six midpoint allocation contrasts. Ten harmful cases limit the precision of harm-related conclusions. The architectural comparisons use different feature access as well as different inference paths.

![Targeting at fixed allocation and EM gain at matched total cost](../results/factorized_advantage/matched_comparisons.png)

The zero line is the relevant randomized baseline. Midpoint bars show pointwise 95% paired intervals for the new methods and are offset horizontally for visibility. The [rescue–harm plot](../results/factorized_advantage/rescue_harm.pdf) shows the trade-off at all four allocations and marks 50%.

## Reproduction and stopping decision

From the repository root with the existing CPU dependencies and the compatible paired cache from the earlier benefit extension:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_factorized_advantage.py \
  --paired-cache outputs/kaggle-benefit-development-v1/development \
  --out outputs/factorized-advantage-reproduction
python scripts/plot_factorized_advantage.py \
  outputs/factorized-advantage-reproduction/analysis.json \
  --out outputs/factorized-advantage-reproduction
python -m pytest -q
```

The [saved aggregate](../results/factorized_advantage/analysis.json) can render the figures without access to the private cache. A refit requires the paired cache. Per-query prediction and timing files remain under the ignored `outputs/` directory, and exact CPU timing varies across reruns.

Stop this extension. The results do not justify consuming the reserved test, adding intermediate-difficulty routing, or training an IC acquisition policy. The original confirmatory and later exploratory results retain their separate evidence status.
