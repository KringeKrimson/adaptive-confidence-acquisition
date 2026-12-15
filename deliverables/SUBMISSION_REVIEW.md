# Course submission notes

**Course due date:** December 20, 2026. Noah Breidung produced the presentation
video. The PDF displays a placeholder for its pending URL.

## Manuscript structure

| Pages | Contents |
|---|---|
| 1 | Research questions and related work |
| 2–3 | Experimental setup, frozen test and execution-order comparisons |
| 4 | Privileged oracle diagnostics and routing-gain decomposition |
| 5–6 | Comparative-advantage predictors, cross-prompt transfer and limitations |
| 7 | References, acknowledgments and contributions |

The earlier [long manuscript](REPORT.md) remains available for context and
derivations. The paper examples are paraphrased questions with short recorded
outputs from zero-based holdback positions 12 and 15 in the archived cross-prompt
order. They illustrate transitions and were chosen after collection. The paper
adds notes on how these examples were selected. The underlying per-query export
remains private.

To embed the presentation video, replace the empty
`\videourl` macro with the verified link and rebuild with
`python scripts/build_paper.py --require-video --out outputs/paper-build`.
Verify that the instructor can open the link from the PDF.
The source is [REPORT.tex](REPORT.tex).

## Reference repositories

| Published work | What the repository exposes | Convention adopted |
|---|---|---|
| **IRT-Router**, ACL 2025 | The root separates `router/`, `utils/` and `data/`. Its experiment-first README gives training commands, paths to in- and out-of-distribution CSVs, a checkpoint and a test script with explicit parameters. The paper citation is linked through the project description and Anthology. The release page shows no formal release, and the root README does not present a separate aggregate-results catalog. [Repository](https://github.com/Mercidaiha/IRT-Router), [releases](https://github.com/Mercidaiha/IRT-Router/releases), [paper](https://aclanthology.org/2025.acl-long.761/). | Put task-specific reproduction commands and evaluation inputs immediately after the findings. Identify which files are required for an exact replay. Keep the project caches separate. |
| **Dolma**, ACL 2024 Best Resource Paper | The root separates `configs/`, `docs/`, `scripts/`, code and sources. The README links versioned dataset artifacts and toolkit documentation, gives an install command and a BibTeX citation, and points to tagged releases with changelogs. Corpus artifacts live in versioned external resources. [Repository](https://github.com/allenai/dolma), [releases](https://github.com/allenai/dolma/releases), [award](https://aclanthology.org/2024.acl-long.840/). | Keep citation metadata, saved aggregate inputs and a release manifest discoverable. Put the instructions and data-access boundary in one guide. Tag the course snapshot after approval. |

## Licensing and data availability

The project itself has no agreed license file. Apache-2.0 is a proposed license
for original code. The paper, data, models and vendored files have separate
terms. The hosted ACL template lists CC BY
4.0 and links the official style sources. The exact style files in the
repository were compared with unmodified upstream copies at
`d5adc823ff0f80f98c80405ca0ab66c68e684409`. The two Qwen model cards specify
Apache-2.0, and model weights and raw TriviaQA records are obtained separately.
Any redistribution of upstream code, data or outputs should follow the
applicable artifact terms. This review makes no change to distribution rights.
[ACL template](https://www.overleaf.com/latex/templates/association-for-computational-linguistics-acl-conference/jvxskxpnznfj),
[small model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
[strong model](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct),
[TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa),
[IC project](https://github.com/tigerchen52/query_level_uncertainty).
