# From Medical Images to Predictive Digital Twins of Brain Tumors: Mathematical Models, Radiogenomics, and Treatment Planning

**Critical methods survey for _Medical Image Analysis_ · Research draft · 30 December 2026**

[Read the paper](manuscript/main.pdf) · [Browse the evidence supplement](manuscript/supplementary.pdf) · [View the graphical abstract](figures/graphical-abstract.pdf) · [Review the submission checklist](submission/readiness.md)

[Explore the English visual encyclopedia](visual-encyclopedia/README.md) · [Download the standalone 3D glossary](https://raw.githubusercontent.com/andandandand/braintumorgeometry/codex/digital-twins-survey/digital-twins-survey/visual-encyclopedia/index.html)

## What is the strongest claim a study can support?

An accurate map of recurrence under the treatment a patient received leaves a clinical question open. Would using the map to change that treatment improve outcomes? The survey examines the evidence for each step from estimating infiltration to choosing between plans. Its main application is adult diffuse glioma, especially glioblastoma. Comparisons with meningioma, pediatric diffuse midline glioma and brain metastasis identify assumptions that may fail in other diseases.

Among 49 core reports, six received a molecular role in the extraction. Two used biological measurements to condition a model parameter. The selected studies did not establish the entire sequence from a measured molecular update through a better independent spatial forecast to better patient outcomes under a changed treatment policy. These counts describe the selected material. They cannot establish field-wide prevalence.

The three numerical demonstrations use generated observations. They isolate ambiguity in growth rate, sensitivity to contour definition and a reversal in the value of an additional measurement when its calibration changes. No patient data are included. The code has no clinical use.

## Reading and reusing the material

| Question | Starting point |
| --- | --- |
| What did the searches return and what was selected? | [Protocol](literature/search-protocol.md), [queries](literature/screening/queries.csv), [ranked records](literature/screening/retrieved.csv) and [decisions](literature/screening/decisions.csv) |
| What supports each claim? | [155 extracted records](literature/evidence.csv), [49 model descriptions](literature/core-methods.csv) and [trial links](literature/trial-links.csv) |
| Which datasets support a particular experiment? | [Twelve resources and analysis sets](datasets/catalogue.csv), with timing, linkage, selection, licensing and overlap cautions |
| How can a future study be evaluated? | [Six tasks](benchmarks/tasks.csv) and [15 reporting domains](benchmarks/reporting.md) |
| How do I reproduce the numerical results? | [Experimental protocol](experiments/README.md), [solver and inference](experiments/simulate.py), [tests](tests/test_experiments.py) and [figure code](figures/source/) |
| Where are the editable files? | [Main LaTeX source](manuscript/main.tex), [sections](manuscript/sections/), [BibTeX](manuscript/references.bib) and [supplement source](manuscript/supplementary.tex) |
| What remains before submission? | [Readiness checklist](submission/readiness.md), [statement of significance](submission/statement-of-significance.pdf), [highlights](submission/highlights.txt) and [cover letter](submission/cover-letter.md) |

Use the study key to join the evidence and methods files to references in the LaTeX source. Each key in the supplement links to the cited work. The separate [clinical](submission/clinical-review.md) and [methods](submission/methods-review.md) notes describe checks performed during drafting. They do not substitute for independent scientific or clinical review.

## Reproduce the release

Run the following from the directory containing this file. For a quick offline check of the committed PDFs, evidence and results, use Python 3 and Poppler.

~~~sh
python3 tools/verify.py
~~~

For a full rebuild use Python 3.13, the [pinned packages](tools/requirements.txt), Poppler and a TeX Live installation with pdfLaTeX, BibTeX, latexmk, elsarticle, elsarticle-harv and newtx. The following command provisions Python dependencies with uv. Once installed, the build uses only the archived review inputs. It rewrites generated files in place.

~~~sh
uv run --no-project --python 3.13 --with-requirements tools/requirements.txt sh tools/rebuild.sh
~~~

In an environment with these dependencies already installed, run `sh tools/rebuild.sh`. To compile just the article using the archived figures and references, run `cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`. Preserve the directory structure. PDF metadata, typesetting and numeric roundoff can differ across platforms.

The four source TSVs in [literature](literature/) are curated extractions. Editing a generated CSV will not change those sources. The [supplement generator](tools/supplement.py) assigns papers to topics explicitly. To add studies, revise the extraction, metadata, source citations, topic assignment, counts and release checks together. The bounded discovery sample is frozen. A new search requires new screening and reconciliation.

## Use and disclosure

This work used OpenAI Codex for research, evidence coding, writing, software and figure preparation. The draft identifies where independent author checks and declarations remain necessary. Nothing has been submitted to the journal. The publication records and links do not grant rights to the underlying articles, software or datasets. Obtain any third-party resources from their original providers under their respective terms.
