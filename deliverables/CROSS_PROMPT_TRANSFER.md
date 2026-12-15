# Cross-prompt transfer of rescue information

This development diagnostic asks whether **knowing which questions were rescued by the strong model under one prompt gives additional routing information under a paraphrased instruction**. The error-informed control already knows where the small model failed under the original prompt. Any advantage over that control isolates the contribution of knowing which of those errors the strong model repaired. The original confirmatory and subsequent exploratory evaluations remain unchanged.

## Frozen design

Condition A uses the archived answers for the 256-question [factorized-advantage holdback](FACTORIZED_ADVANTAGE.md). These questions had historical development exposure. Condition B changes only the ordinary QA system instruction.

| Condition | Exact system instruction |
|---|---|
| A | Answer the question with only the short entity answer. Do not explain. |
| B | Give only the short entity that answers the question, without any explanation. |

Both instructions ask for the same short entity without explanation. The user message remains byte-identical with its original `Question:` prefix. There is no paraphrasing of questions, added context, change to aliases, or change to formatting instructions. The experiment retains the archived Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and Qwen2.5-14B-Instruct revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, double-quantized NF4 with FP32 compute, eager attention, batch-one greedy QA, the first-answer-line stop with a 64-token cap, and the original TriviaQA exact-match scorer. The small-model feature hook still runs during its timed QA path for comparability. B does not retain those features and collects no IC. The [frozen protocol](../results/cross_prompt/protocol.json) was hashed before the run was submitted. Its design follows the independent reassessment supplied with the task.

There are **85 A rescues**, **96 A shared failures**, **10 A harms**, and **65 A shared successes**. Rescue-informed preselection sends the 85 A rescues directly to strong. Error-informed preselection draws 85 of the 181 A small errors uniformly without replacement. Its expected EM is computed from its per-query inclusion probability $85/181$. Unconditional random preselection uses inclusion probability $85/256$ on every query. Every policy executes only the model it selects under B. All use archived and privileged A information for free, so this is a stability diagnostic.

Let $D_B=Y_{T,B}-Y_{S,B}$. The primary contrast is

$$
G_{A\to B} = \frac{85}{256}
 \left(E[D_B\mid D_A=1]-E[D_B\mid Y_{S,A}=0]\right).
$$

If all paired outcomes repeat, the conditional means are 1 and $85/181$. The verified identical-outcome reference is **+17.61 percentage points**. This reference is distinct from measured transfer. The 10,000 paired query-bootstrap draws recompute the equal-call allocation within each resample. Pointwise percentile intervals represent cohort variation under this one prompt change. The decision is meaningful persistence when the estimate is at least +3 pp and the paired 95% lower bound exceeds zero, limited transfer when the upper bound is below +3 pp, and inconclusive otherwise. [Archive verification](../results/cross_prompt/archive_validation.json).

The economic comparison replays $S_B+a(T_B-S_B)$ with warm service times measured under B. It keeps the rescue-informed route fixed and adjusts each comparator's inclusion probability to match its mean cost, when feasible. The B oracle sees both B correctness labels and per-query costs, and can fractionally allocate the last beneficial switch under an average budget. GPU loading, warm-ups, deployment latency, and the cost of obtaining the privileged A labels are outside this ceiling. The archived A times combine compatible historical collection stages. They describe A and estimate run duration. Every matched cost and oracle budget for transfer uses only the B timings.

## Execution status

Version 1 reached the Tesla T4 worker and passed the archived runtime preflight. It failed after **201.1 seconds**, before the small model loaded. The latest Kaggle image supplied torchvision built for CUDA 13.0. After the notebook installed the frozen PyTorch CUDA 12.8 build, Transformers imported torchvision while resolving the Qwen2 class and its CUDA version check raised an exception. The failure was a binary dependency mismatch during import. The output archive contains only `inference_manifest.json` and `runtime_preflight.json`, with no Condition B predictions or service-time records to resume. [Kaggle Version 1 logs](https://www.kaggle.com/code/sushobhanrai/notebook34fdb56514/log?scriptVersionId=381728292).

The complete 75,394-byte log is saved under `outputs/cross-prompt-kaggle/cross-prompt-v1.log` (SHA-256 `d26b0530b66659d494cd37a0bea6720332abed6b14a5205703410f362516ecf8`). The original 1.7 KB output archive is saved as `outputs/cross-prompt-kaggle/results(8).zip` (SHA-256 `b5aff4c58961cfe6d50154566608de11b6f019eef270a023df4c851970207583`).

The single retry removes optional torchvision only inside the Kaggle runtime and checks the Qwen2 import in a fresh Python process before it loads weights. Local validation confirmed the import with Transformers 4.46.3 and no torchvision. All 63 tests passed. The cohort, frozen protocol, inference source, pinned model revisions, and runner cells match Version 1 byte for byte. The analysis and both figure exports were also validated on the archived identical-outcome fixture.

Version 2 completed on T4 ×2 in **1,055.7 seconds**. The preserved 359,432-byte
archive is `outputs/cross-prompt-kaggle/results(9).zip` with SHA-256
`c07261a7bc4c3535c5ad832bb508d2ba5b03f365389978d82f02d372ece5762d`.
The analysis verified archive integrity and all 512 Condition B records against
the frozen cohort, prompt, source hash, model revisions, critical runtime versions,
and saved completion marker. Both model warm-ups reproduced the archived
predictions and token counts. The remaining runtime differences are recorded
alongside the [aggregate results](../results/cross_prompt/analysis.json).
[Kaggle Version 2 logs, access restricted](https://www.kaggle.com/code/sushobhanrai/notebook34fdb56514/log?scriptVersionId=382277340).

## Empirical results

**Decision: meaningful persistence under the frozen criterion.** At the same
allocation of 85 strong-model calls per 256 questions, rescue-informed routing
achieved 60.16% expected EM versus 42.96% for the error-informed control. The
difference was **+17.20 percentage points** (paired pointwise 95% interval
**+15.30 to +18.94 pp**). This exceeded the prespecified +3 pp threshold and
retained 97.65% of the +17.61 pp identical-outcome reference.

| Condition B policy | Expected strong calls | Warm s/query | Expected EM |
|---|---:|---:|---:|
| A rescue-informed | 85.00 | 0.7144 | 60.16% |
| A error-informed, equal calls | 85.00 | 0.7933 | 42.96% |
| Random preselection, equal calls | 85.00 | 0.7778 | 38.24% |
| A error-informed, matched cost | 70.15 | 0.7144 | 40.30% |
| Random preselection, matched cost | 72.64 | 0.7144 | 36.71% |
| B hindsight oracle, matched cost | — | 0.7144 | 61.43% |

At the rescue-informed route's cost, its paired gains were +19.86 pp versus
the error-informed control (95% interval +17.07 to +22.51) and +23.44 pp versus
random preselection (95% interval +20.39 to +26.15). It recovered **94.84%**
of the full hindsight oracle's gain over random at that budget (95% interval
90.63% to 98.18%). Equal-call and matched-cost comparisons answer different
questions. The fixed-call result is primary.

Of the 85 original rescues, **83 stayed rescues** (97.65%, 95% interval 93.98%
to 100%) and two became shared failures. No original rescue turned into a
harm. Signed benefit agreed on 91.80% of questions. Condition B contains
93 rescues, 92 shared failures, 12 harms, and 59 shared successes. Small-only
and strong-only EM were 27.73% and 59.38%, respectively. The normalized answers
changed on 89 small-model and 40 strong-model predictions, so correctness
could persist even when answer text changed.

![Condition A to B correctness transitions and accuracy–cost frontier](../results/cross_prompt/transfer.png)

The figure reports row percentages for the transition matrix. The vertical line
marks the realized rescue-informed service cost. [Vector figure](../results/cross_prompt/transfer.pdf).

The gains quantify stability across one instruction paraphrase on a development
cohort. The A-informed policies receive paired outcomes for free, so this
experiment leaves open how much of that gain a deployable router could achieve.
Transfer to other prompts, datasets, or model pairs also remains open.

## Reproduction

Build the private Kaggle notebook from the verified paired development cache. Select T4 ×2 and enable Internet for the pinned public checkpoints. The runner checks critical inference versions and archives Python, package versions, driver and device details. Each model's normal warm-up replays one archived A question, checking its prompt token count and recording answer agreement. Every B prediction is checkpointed atomically. Save and download the completed notebook output before ending the GPU session.

```bash
python scripts/build_cross_prompt_notebook.py \
  --paired-cache outputs/kaggle-benefit-development-v1/development \
  --out outputs/cross-prompt-kaggle
python scripts/analyze_cross_prompt.py \
  --paired-cache outputs/kaggle-benefit-development-v1/development \
  --condition-b outputs/cross-prompt-download/cross-prompt-results \
  --out results/cross_prompt/analysis.json
python scripts/plot_cross_prompt.py results/cross_prompt/analysis.json \
  --out results/cross_prompt
python -m pytest -q
```

All collection and evaluation is limited to this cohort and intervention. This experiment provides evidence about persistence under one wording change. It cannot establish universal prompt stability or instability, or show whether a real router can affordably learn the transferred information.
