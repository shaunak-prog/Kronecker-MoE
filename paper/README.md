# Paper — *Kronecker-Factorized Mixture-of-Experts: Memory Efficiency Under Matched Compute Budgets*

Academic paper for the locked Kronecker-MoE study: **CC-BY-4.0** (see
[`LICENSE`](LICENSE)). The repository **code** is MIT; the official ICLR
style files in `style/` are redistributed unmodified (see provenance below).

## What is here

| File | Purpose |
|---|---|
| `content.tex` | Single shared body: abstract, intro, related work, method, protocol, results, mechanisms, limitations, conclusion, appendix, reproduction commands |
| `arxiv.tex` | Author-identified preprint wrapper (`\arxivtrue`). Uses repo metadata name and repo URL, `plainnat` bibliography |
| `doubleblind.tex` | Anonymous conference wrapper (`\arxivfalse`). Uses the official ICLR 2026 style, no author block, no acknowledgements, no repo URL |
| `references.bib` | BibTeX database |
| `figures/` | Tracked PNG+SVG figures referenced by the paper, produced by `analyze_results.py` and `make_diagnostic_figures.py` |
| `style/` | Official ICLR 2026 template files (`iclr2026_conference.{sty,bst}`, `fancyhdr.sty`, `natbib.sty`) |
| `LICENSE` | CC-BY-4.0 for paper text/figures; notes MIT code and unmodified style files |

The paper reports only the locked 40-run TinyStories sweep and the
asymmetric-initialization diagnostic. The exploratory calibrated asymmetric
initialization (V3) / iso-total pilot lives separately in
[`analysis/research/`](../analysis/research/) and is intentionally excluded
from the paper source and figures.

Compiled PDFs (`arxiv.pdf`, `doubleblind.pdf`) and build logs are produced
locally and gitignored (`*.pdf` in the repository `.gitignore`).

## Building

From the repository root, generate all figure inputs first:

```bash
python analyze_results.py                 # locked-sweep analysis + main figures
python diagnose_slow_learning.py --out results/diagnostics/slow_learning_init.json
python make_diagnostic_figures.py         # paper overview/init/lineage figures
```

Then build from `paper/` with either Tectonic (recommended; self-contained,
downloads packages on first run) or a TeX Live install:

```bash
cd paper

# arXiv preprint (author-identified)
tectonic arxiv.tex

# Double-blind conference PDF (official ICLR 2026 style)
TEXINPUTS="$(pwd)/style:" tectonic doubleblind.tex

# Equivalent with TeX Live
pdflatex arxiv.tex && bibtex arxiv && pdflatex arxiv.tex && pdflatex arxiv.tex
pdflatex doubleblind.tex && bibtex doubleblind && pdflatex doubleblind.tex && pdflatex doubleblind.tex
BIBINPUTS="$(pwd):" BSTINPUTS="$(pwd):" pdflatex doubleblind.tex
```

Note: Tectonic resolves `\bibliographystyle{style/iclr2026_conference}`
directly on disk; with classic `bibtex` set `BSTINPUTS` (or use `bibtex`
from `paper/` where the `.bst` path resolves).

## arXiv workflow

1. Regenerate analysis figures and rebuild `arxiv.pdf`.
2. Verify the PDF contains the author block, CC-BY-4.0 license statement
   (footer text in `content.tex`), citations, and all figures.
3. Upload `arxiv.tex` (renamed to `main.tex` if desired), `content.tex`,
   `references.bib`, and `figures/*.png` (or `*.svg` + `\includesvg` not
   required; PNG is used). The `style/` directory is only needed for the
   double-blind variant; arXiv runs its own LaTeX/BibTeX and `plainnat` is in
   standard TeX Live.
4. Select **CC-BY-4.0** as the arXiv license. Add the arXiv DOI/link to
   `README.md` after announcement (do not invent an arXiv ID before then).

## Double-blind conference workflow (ICLR/NeurIPS/ICML-style)

- `doubleblind.tex` uses the official ICLR 2026 style and leaves
  `\iclrfinalcopy` unset, so the style prints **“Anonymous authors / Paper
  under double-blind review”** and the correct venue header. `\arxivfalse`
  removes the author line, acknowledgements, and public repository URL from
  `content.tex`.
- **Do not** modify author metadata in the PDF properties; keep the
  anonymized filename convention required by the venue.
- **Checklist before submission:**
  1. Rebuild `doubleblind.pdf` after any `content.tex` change.
  2. Confirm the PDF text contains no author name, email, GitHub URL, or
     acknowledgement (e.g. `pdftotext doubleblind.pdf - | grep -i
     "shaunak\|github.com"` returns nothing).
  3. Confirm main text (abstract through conclusion, excluding references
     and appendix) fits the venue page limit using the official style;
     move material to the appendix rather than shrinking fonts.
  4. Verify figures render in the PDF and every `\ref`/`\cite` resolves
     (no `??` in the compiled text).
  5. Keep dual submission / arXiv policies of the chosen venue in mind:
     check the venue's current policy on posting to arXiv before or during
     review, and choose a venue rather than assuming one.
  6. Final camera-ready: set `\iclrfinalcopy`, restore the author block, and
     re-enable the repository/acknowledgement text.

## Provenance of style files

`style/iclr2026_conference.sty`, `style/iclr2026_conference.bst`,
`style/fancyhdr.sty`, and `style/natbib.sty` are copied unmodified from the
official ICLR Master Template (`ICLR/Master-Template`, `iclr2026/`
directory), as required by the ICLR submission instructions. Their original
licensing terms apply; they are not covered by this project's CC-BY-4.0.

## Honesty rules encoded in the paper

- Every number in Tables and text comes from tracked JSON artifacts under
  `results/` or generated analysis tables; rerun the analysis scripts rather
  than hand-editing results.
- The locked 40-run sweep is frozen. Exploratory post-Phase-4 pilots live in
  a separate `results/research/` directory and `analysis/research/` report;
  none of those results or calibrated-asymmetric-init material appears in the
  paper.
- Mixed-device timing (4/40 runs CUDA, 36 CPU) and missing quantized
  baselines are disclosed in Limitations; no GPU wall-clock or convergence
  claim is made. CPU/NVMe offloading, external memory tables, distributed
  serving, and edge deployment are explicitly listed as not evaluated.
- Do not add an arXiv ID, acceptance claim, or venue decision before it
  actually exists.
