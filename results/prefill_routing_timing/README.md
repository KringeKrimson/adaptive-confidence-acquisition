# Prefill routing on TriviaQA

This development follow-up measures moving the frozen confidence decision from after the Qwen2.5-1.5B-Instruct answer to immediately after prompt prefill. Both paths use the same probe and escalate to Qwen2.5-14B-Instruct. The early path reuses its prefill KV cache when the small model answers and skips the small model's decoding when it escalates. The run uses the 128 calibration and 128 assessment questions from the [archived method configuration](https://github.com/KringeKrimson/adaptive-confidence-acquisition/blob/9db8910458914f92fa6e5bbef725cd659dee8182/results/qwen15_methods.json). Both 4-bit NF4 models ran sequentially on GPU 0 of a Kaggle T4 x2 session. Timings are synchronized, warm batch-one component measurements.

## Assessment results

| Comparison | Prefill | Reference | Difference |
| --- | ---: | ---: | ---: |
| Mean service time with identical routing decisions | 547.84 ms | 564.13 ms after the small answer | 16.29 ms saved (2.89%), paired 95% CI 7.74 to 26.17 ms |
| Exact Match with identical routing decisions | 38.54% | 38.54% after the small answer | 0.00 percentage points |
| Exact Match at the frozen prefill policy's realized cost (0.54784 s/question) | 38.54% | 39.38% with random direct model selection | −0.84 percentage points, paired 95% CI −4.16 to +2.30 |

At the planned 0.58709 s/question budget, the higher of the two frozen prefill thresholds reached 0.58452 s/question on assessment. The two thresholds therefore did not bracket the planned target. At that target, the answer-first comparison reached 38.40% Exact Match and random direct model selection reached 39.87%. The timings and uncertainty intervals describe this development cohort and this Kaggle run. The bootstrap uses 10,000 paired resamples of the assessment questions.

At the frozen prefill policy, 7.83% of queries are expected to escalate. An exploratory check of the exported measurements gives an AUROC of 0.789 for predicting small-model correctness. Among the small-model errors, ranking by low confidence gives an AUROC of 0.405 for identifying questions the larger model answers correctly. This helps explain why moving the decision earlier saved time while the routed answers did not show an accuracy advantage over the cost-matched random reference.

![Exact Match versus warm component time on the TriviaQA assessment split](accuracy_cost.png)

The open green marker shows the frozen prefill policy at its realized cost. The solid line joins the available matched-budget points for visual reference. The plot has no measured prefill point at the vertical primary-budget line.

- [Kaggle analysis report](report.json) with the calibration plans, measured costs, and paired comparisons.
- [Per-question measurements](measurements.csv) for the calibration and assessment splits.
