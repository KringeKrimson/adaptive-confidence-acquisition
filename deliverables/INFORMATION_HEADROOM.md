# How much routing headroom can affordable information recover?

At the archived 0.587 s/query development budget, independent random preselection scores
40.49% exact match (EM). Free perfect small-model correctness reaches 43.49%, free rescue
identification reaches 58.63%, and the full correctness-and-cost oracle reaches 59.21%.
The frozen adaptive rule reaches 40.63%, recovering **0.7% of the 18.71-point oracle gap**
on these 128 questions. The useful missing information is whether escalation repairs a
specific error. Predicting small-model correctness exposes only a fraction of that
headroom even when the prediction is perfect and free.

## Evidence and cache audit

This retrospective analysis uses the original Qwen2.5-1.5B → Qwen2.5-14B TriviaQA
development cohort. Its manifest contains 1,024 training entries and 256 development
entries. Only the 128 calibration and 128 assessment records enter this analysis.
The loader checks the committed methods fingerprint and disjoint split IDs. All 256
paired EM labels agree with the original component records and independently
rescored predictions. The stored probe reproduces all cheap scores from the cached
1,536-dimensional features. The 6×29 IC matrices reproduce the original weighted
scores. Replaying all eight frozen adaptive and cheap rules matches the archived
assessment decision arrays and aggregates. The analyzer also replays the eight
always-IC controls. The original held-out and reserved fresh test records were outside
the analysis. The original confirmatory conclusions retain their existing evidence status.

| Split | Both correct | Both wrong | Rescue | Harm | Small / strong / IC / probe, mean seconds |
|---|---:|---:|---:|---:|---|
| Calibration | 34 | 48 | 45 | 1 | .3272 / 1.6259 / .1337 / .000494 |
| Assessment | 42 | 50 | 31 | 5 | .3485 / 1.6322 / .1335 / .000473 |

These are warm batch-one service components from the original timing run. The separate
prefill export agrees on all 256 IDs, scores and correctness labels. It has a different
assessment strong-model mean (1.9563 s) and unresolved collection boundaries. Its times
are excluded from all calculations below. The review document itself was unavailable
in the workspace. The derivations below use the research question and signal
definitions in the task and can be compared with the review when it becomes available.

## Information-restricted oracle frontiers

Let $Y_S,Y_T\in\{0,1\}$ be the two correctness labels, $D=Y_T-Y_S$, and
$K=T-S>0$ the incremental cost of preselecting strong in place of small.
Write $r=P(D=1)$, $h=P(D=-1)$, $s=P(Y_S=1)$ and $t=P(Y_T=1)$.
All oracles below see their stated information for free before choosing one model.
If the signal is $Z$, a policy restricted to that signal can assign just one
escalation probability $a_z$ per information cell. Its expected accuracy and cost are

$$
s+\sum_z a_z P(Z=z)E[D\mid z],\qquad
E[S]+\sum_z a_z P(Z=z)E[K\mid z].
$$

A switch in a nonpositive-gain cell consumes budget and cannot improve the objective.
For positive-gain cells, fill by descending $E[D\mid z]/E[K\mid z]$, fractionally at
the boundary. An exchange that replaces a unit of lower-density allocation by a unit
of higher-density allocation increases EM at fixed cost. This proves the
expected-budget optimum. In the conditional-cost calculation, every query in a cell
has the same escalation probability. Realized individual runtime is privileged only
in the full oracle, which can sort the rescued questions by their own $K$.

For a constant cost gap $k$, define $p=(B-E[S])/k\ge 0$. The formulas below use
the observed regime $r>h$.

| Information | Gain over small at constant cost | Why |
|---|---|---|
| None | $(r-h)\min(p,1)$ | Every query shares one escalation probability |
| Small correctness | $r\min(p/(1-s),1)$ | Escalate only among small errors |
| Strong correctness | $r\min(p/t,1)$ | Escalate only among strong successes |
| Correctness disagreement | $(r-h)\min(p/(r+h),1)$ | The signal pools rescues with harms |
| Rescue identification | $\min(p,r)$ | Every selected rescue adds one correct answer |
| Full labels and costs | $\min(p,r)$ | Cost information adds nothing when all increments are equal |

These formulas presume nonempty useful cells. For a nonpositive mean difference,
the random or disagreement cap-optimum spends zero on escalation. The observed
assessment gaps $K$ are all positive (minimum 0.489 s). The full empirical
frontier matches the earlier cached oracle calculation. With equal unit-gain
rescues, taking the most affordable rescues also gives the deterministic optimum
at a hard sample-wide cap. It reaches 58.59% at 0.587 s/query. Expected cost caps
generally allow fractional policies and do not guarantee per-query latency.

![Information-restricted oracle curves](../results/information_headroom/information_frontiers.png)

The dotted vertical line marks the archived adaptive `λ=.4` operating cost.
Each conditional-cost curve uses the conditional means measured in this cohort.
These are sample-optimal benchmarks, including hindsight knowledge of the group
outcome rates. They are not estimates of generalization to unseen questions.

| Free information | EM at .587 s, constant costs | EM at .587 s, measured costs | Share of empirical oracle gain | Largest fixed fee for +3 pp over random |
|---|---:|---:|---:|---:|
| None | 40.49% | 40.49% | 0% | Infeasible |
| Small correct | 43.83% | 43.49% | 16.0% | Infeasible even at zero fee |
| Strong correct | 44.61% | 45.68% | 27.7% | 58 ms |
| Disagreement | 50.14% | 52.22% | 62.7% | 134 ms |
| Rescue | 55.30% | 58.63% | 96.9% | 165 ms |
| Full labels and costs | 55.30% | 59.21% | 100% | 181 ms |

For an illustrative target EM $A$, the maximum unconditional mean acquisition fee
is $B-\min\{c:V_Z(c)\ge A\}$, where $V_Z$ is the corresponding free oracle
frontier. Fees above use 3 points over random. For a tie, the small-correctness
ceiling can pay up to 106 ms in this ideal preselection model. Actual acquisition
may require computing features, consuming small-model prefill, or executing a model
before routing. Those costs and timing constraints still have to be charged.
The strong-correctness oracle presumes the label exists before execution.
These fee budgets are necessary ceilings under perfect information and additive
cost, not a way to acquire the labels. The rescue/full difference is 0.58 pp at
this budget. Thus most of this cohort's gap comes from knowing the paired outcome,
with a smaller contribution from knowing the individual runtime.

## Matched-cost decomposition

Write $a$ for the frozen policy's escalation probability, $q=E[a]$,
$g=E[D]$, $k=E[K]$, and $m=g/k$ for the slope of the random preselection line
in accuracy per second. Let $U$ be duplicated inference, $P$ the charged
probe time and $J$ the charged IC time per query. In answer-first adaptive
routing $U=aS$ and $J=bI$, where $b$ indicates acquisition. The policy spends
$C=E[S]+E[aK]+E[U+P+J]$. Random direct preselection at exactly the same cost requires
$p=(C-E[S])/k$. Subtracting its EM $s+pg$ from $s+E[aD]$ gives

$$
\underbrace{\operatorname{Cov}(a,D)}_{\text{targeting}}
-m\underbrace{\operatorname{Cov}(a,K)}_{\text{selected-query cost}}
-m\underbrace{E[U]}_{\text{duplication}}
-m\underbrace{E[P]}_{\text{probe}}
-m\underbrace{E[J]}_{\text{IC}}.
$$

The selection term uses **incremental** cost $T-S$. Using $T$ in that
covariance while still charging $E[aS]$ would double-count the selection
effect of small-model runtime. Both effects can be large because the model
times vary by query. The identity requires $p\in[0,1]$. For out-of-range points
the JSON reports a comparison to the clipped endpoint separately and leaves the
exact gain undefined. Differences between two policies at the same feasible
cost follow by subtracting their decompositions against the common random line.

![Decomposition of the frozen adaptive assessment comparison](../results/information_headroom/routing_decomposition.png)

At `λ=.4`, escalation is 18/128 and IC acquisition 20/128. Targeting earns
1.050 pp and cheaper selected increments add 0.288 pp. Duplicate small QA
costs 54.79 ms/query (−0.867 pp), versus 20.96 ms for IC (−0.332 pp) and
0.473 ms for probe scoring (−0.007 pp). The sum is **+0.131 pp** (pointwise
paired 95% interval −3.19 to +3.37 pp). Calibration gives −0.166 pp at its
own 0.688 s operating cost. The bootstrap recomputes the random matching
probability from costs within each resample. This is a fixed-policy
development diagnostic. Large-budget frozen points can exceed strong-only cost,
so those comparisons do not supply exact matched-cost evidence.

## Does low confidence identify useful escalation?

![Paired outcomes and conditional accuracy by cheap-confidence band](../results/information_headroom/confidence_benefit.png)

Cutpoints are calibration quintiles (.01770, .07666, .16781, .41663). All
assessment bins and both prespecified exploratory contrasts are reported.
The plot uses pointwise Wilson intervals for probabilities and 10,000 paired
bootstrap resamples for net gain, keeping band membership fixed. Conditional
probabilities use only the indicated subpopulation. For example, the lowest
assessment band contains only two correct small answers, so its conditional
harm estimate is very imprecise.

| Band, low to high | Assessment n | Rescue | Harm | Shared failure | Strong correct given small error | Net benefit |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 15 | 20.0% | 6.7% | 66.7% | 3/13 (23.1%) | +13.3 pp |
| Q2 | 34 | 32.4% | 2.9% | 58.8% | 11/31 (35.5%) | +29.4 pp |
| Q3 | 19 | 21.1% | 0.0% | 47.4% | 4/13 (30.8%) | +21.1 pp |
| Q4 | 21 | 28.6% | 4.8% | 19.0% | 6/10 (60.0%) | +23.8 pp |
| Q5 | 39 | 17.9% | 5.1% | 17.9% | 7/14 (50.0%) | +12.8 pp |

The assessment point estimates are nonmonotone. The lowest band's errors often
defeat both models, while the highest band has fewer errors to rescue.
Pooled Q2–Q4 net benefit exceeds Q1 by 12.34 pp (Bonferroni-adjusted 95% interval
−19.73 to +43.15) and Q5 by 12.86 pp (−7.94 to +33.78). Calibration instead
has its largest gain in Q1 (50.0%) and the pooled middle trails Q1 by 19.74 pp.
Both segments are small, reused samples. The evidence does not establish a
stable middle-band advantage, and no new cutoff was selected on assessment.

## Free IC and hindsight acquisition

Making IC free while replaying the **same frozen decisions** preserves 40.63%
EM at 0.566 s/query on assessment. After rematching random preselection at the
lower cost, the gain is +0.46 pp (pointwise paired 95% interval −2.85 to
+3.71 pp). Calibration gives +0.72 pp at its realized cost. This sensitivity
sets $bI$ to zero while retaining the original acquisition window and duplicated QA.

The perfect gate compares the cheap action with the alternative that pays the
measured IC cost and routes on the existing IC cut. Hindsight may choose these
alternatives only if they keep or improve individual correctness. Cheaper
non-worsening alternatives enter first. Remaining beneficial actions are
ranked by incremental cost and can use fractional capacity. This is a bound
for this safeguarded gate class on the cached action pair. It presumes outcome
and runtime information that a real gate would need to predict.

At `λ=.4`, within the frozen 20-query window there are six beneficial IC
decision changes and one harm. A perfect within-window gate attains 41.41% EM
at 0.427 s/query at saturation (+3.45 pp against random at that cost), or
+0.91 pp against random at the original 0.587 s cap. The extra budget at the
cap cannot expose new useful decisions inside the window. An unrestricted
gate using the **same thresholds** sees 27 beneficial changes and two harms.
It reaches 52.54% at the same 0.587 s cap (+12.05 pp). These points reflect
what choosing the gate with unavailable answers and costs can do. They assign
no cost to the clairvoyant gate itself and give no evidence that observed
cheap confidence predicts these useful switches. The unrestricted diagnostic
relaxes the window only. It keeps both thresholds, cached IC values and
answer-first costs fixed.

## Decision on the next extension

- **Intermediate-difficulty routing:** the assessment pattern is a candidate
  explanation for poor low-score targeting. The calibration reversal and wide
  intervals give insufficient support for a fixed middle-band routing rule.
- **Factorized comparative advantage:** the most defensible hypothesis for a
  later development check is to estimate
  $(1-p_S(x))P(Y_T=1\mid Y_S=0,x)-p_S(x)P(Y_T=0\mid Y_S=1,x)$
  and model incremental cost separately. This identity targets rescue minus
  harm, while plain small correctness has a low ceiling. Five observed
  assessment harms and one calibration harm make reliable harm estimation
  difficult. It would need separate calibration and evaluation, affordable
  features, and a matched-cost comparison against random and simple routers.
- **Learned IC acquisition:** the unrestricted gate is a sizeable diagnostic
  gap, while free IC with the current gate has little value. A gate would
  need features that predict **whether seeing IC changes a decision enough
  to pay for it**, including any change in downstream runtime. Distance to the
  current confidence threshold has no demonstrated ability to target that
  quantity. Selective IC interposition with retained QA prefill remains unmeasured.

The evidence supports at most a bounded, independently specified development
check of comparative advantage. It does not justify a confirmatory extension,
an intermediate-band deployment rule, or a new GPU or acquisition study now.
The literature provides context: RouterBench defines a probabilistic
model mixture on the cost–quality hull, Chen et al. introduce query-level IC
before answer generation, and Dekoninck et al. formulate routing and
cascading around expected quality and cost. This analysis derives its bounds
for the project's paired binary outcomes. [RouterBench](https://arxiv.org/html/2403.12031v2)
[Query-Level Uncertainty](https://arxiv.org/abs/2506.09669v4)
[A Unified Approach to Routing and Cascading](https://arxiv.org/abs/2410.10347v4)

## Reproduction

```bash
python scripts/analyze_information_headroom.py \
  --development-cache outputs/kaggle-qwen15-v6/outputs/qwen15screen \
  --saved-decisions outputs/pregeneration-audit/assessment_decisions.json \
  --out outputs/information-headroom
python -m pytest -q
```

The optional `--separate-timing-csv` audits the later export's alignment only.
The [saved aggregate JSON](../results/information_headroom/analysis.json)
contains both splits, every budget knot, exact-match flags, all frozen contrasts,
fee ceilings, bin counts and intervals. Cache and methods fingerprints identify
the original inputs. The oracle LP tests compare the analytical frontiers and the
acquisition bound with an independent linear solver. The other tests verify
constant-cost formulas, the exact decomposition and endpoint clipping.
