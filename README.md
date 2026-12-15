# When Is Confidence Worth Its Cost? Decomposing Oracle Headroom in LLM Routing

**Sushobhan Rai and Noah Breidung** · HKUST COMP4901B, Fall 2026

Course research project. Six-page manuscript draft for author review.

[Manuscript PDF](deliverables/COMP4901B_report.pdf) · [LaTeX source](deliverables/REPORT.tex) · [Code ZIP](deliverables/COMP4901B_code.zip) · [Existing slides](deliverables/COMP4901B_research.pptx) · [Submission review](deliverables/SUBMISSION_REVIEW.md)

**Presentation video:** link pending. Noah's presentation materials remain separate.

## Research overview

We study small-to-strong routing on closed-book TriviaQA with Qwen2.5-1.5B-Instruct and Qwen2.5-14B-Instruct. A router needs to identify questions on which the stronger model adds value and recover the cost of making that decision. We measure both pieces with frozen policy comparisons, retrospective oracles, and a cross-prompt diagnostic.

![Development-assessment oracle frontiers and the matched-cost gain decomposition](deliverables/paper_figures/paper_information.png)

- **Frozen confirmation.** Selective Internal Confidence failed the three-percentage-point target versus cost-matched cheap routing on the 512-query test. Independent model preselection exposed the cost of unnecessary small generation in a subsequent post-test comparison.
- **Development diagnostics.** At 0.587 warm seconds/query, free small-correctness information recovered 16.0% of the gain available to a full hindsight oracle. Free rescue information recovered 96.9%. Direct and factorized comparative-advantage predictors did not clear their development gates.
- **Privileged cross-prompt diagnostic.** Under one frozen instruction paraphrase, 83 of 85 rescues persisted. The rescue-informed policy gained 17.20 percentage points over the error-informed control at equal strong calls (paired 95% interval 15.30 to 18.94). This measures persistence for the tested paraphrase on the development cohort.

## Reproduce the paper from saved aggregates

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
python scripts/reproduce_paper.py --out outputs/paper-reproduction
python scripts/build_paper.py --out outputs/paper-build
```

The aggregate workflow regenerates figures and tables on CPU. PDF compilation uses pdfLaTeX and BibTeX. Full paired replay uses separately shared caches and fitted artifacts. Original inference requires compatible CUDA hardware. See the [reproducibility and data-availability guide](deliverables/REPRODUCIBILITY.md).

| Location | Contents |
|---|---|
| [`deliverables/`](deliverables/) | Paper, bibliography, official ACL style, figures, historical manuscript and presentation |
| [`src/aca/`](src/aca/) and [`kaggle/`](kaggle/) | Router, accounting, evaluation and historical collection code |
| [`results/`](results/) | Frozen protocols, provenance and aggregate results |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Reproduction entry points and regression tests |

Supplementary analyses: [architecture and timing](deliverables/PREGENERATION_AUDIT.md), [oracle headroom and decomposition](deliverables/INFORMATION_HEADROOM.md), [factorized comparative advantage](deliverables/FACTORIZED_ADVANTAGE.md), and [cross-prompt transfer](deliverables/CROSS_PROMPT_TRANSFER.md). The [longer manuscript](deliverables/REPORT.md) records the earlier synthesis and derivations.

## Citation and contributions

[Citation metadata](CITATION.cff) describes a course report. The draft contribution statement credits Sushobhan Rai with the adaptive-IC evaluation pipeline, frozen evaluation and subsequent analyses. It credits Noah Breidung with the budget-constrained oracle, the separate prefill timing export and preparation of the presentation. Both authors are reviewing the final wording.

```bibtex
@techreport{rai2026confidence,
  author = {Rai, Sushobhan and Breidung, Noah},
  title = {When Is Confidence Worth Its Cost? Decomposing Oracle Headroom in LLM Routing},
  institution = {The Hong Kong University of Science and Technology},
  type = {COMP4901B Course Research Report},
  year = {2026},
  url = {https://github.com/KringeKrimson/adaptive-confidence-acquisition}
}
```

The repository currently has no project-wide license. See the [license review](deliverables/SUBMISSION_REVIEW.md#licensing-and-data-availability) for upstream terms and the proposed decision for the authors.
