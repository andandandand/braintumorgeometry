# Before submitting to Medical Image Analysis

**Author review is pending.** This package is a working draft. No journal submission or editorial contact has been made as part of its preparation. The [journal’s Guide for Authors](https://www.sciencedirect.com/journal/medical-image-analysis/publish/guide-for-authors) was checked on 30 December 2026. Recheck it when preparing the final upload.

## Scientific checks

- [ ] Read the source papers behind the central technical and clinical claims. Check study design, patient counts, cohort overlap, exclusions, scan timing, denominators, effect directions, uncertainty and adverse events. The [clinical review notes](clinical-review.md) support this check. They do not establish clinical sign-off.
- [ ] Refresh the [search protocol and records](../literature/search-protocol.md). Reconcile search counts, targeted additions, peer-reviewed versions, corrections and retractions against the [evidence table](../literature/evidence.csv). The selection is a bounded critical survey. Preserve the limits on coverage and reviewer independence.
- [ ] Rebuild the [synthetic examples](../experiments/README.md) from a clean environment. Review the equations and implementation independently. Verify the raw percentages, paired differences, confidence intervals, grid convergence and sensitivity experiments. Keep synthetic findings separate from observed outcomes.
- [ ] Confirm the main text describes novelty and reproducibility in enough detail to answer items 4–12 of the Statement of Significance. Check that the release links, counts, figures, captions and citations agree across files.

## Author decisions and declarations

- [ ] Confirm names, order, complete affiliations, countries and corresponding author contact information. Replace the draft byline and running labels when the authors approve the manuscript. Provide each author's editable biography of up to 100 words, contribution roles using CRediT, acknowledgments, funding and sponsor involvement.
- [ ] Establish prior journal submissions and any earlier peer-reviewed versions with all authors. Supply the related article and describe its relationship to the review where applicable. Confirm originality, exclusive consideration, permissions and approval of the final version.
- [ ] Complete the publisher's [declaration of interests](https://declarations.elsevier.com/). Disclose relevant financial and personal interests, including any associated commercial software, patents, employment, grants or collaborations. Check code and figure licenses separately.
- [ ] Select three to five eligible [Associate Editors](https://www.sciencedirect.com/journal/medical-image-analysis/about/editorial-board). Check countries, roles and conflicts against every author. Give a specific reason for each selection. Omit Senior Editors and Executive Committee members.
- [ ] Review and edit the AI disclosure. OpenAI Codex assisted with literature discovery, screening and extraction, synthesis, drafting, program code, diagrams and checks. Confirm the tools used, verify every reference and numerical claim, and state what the authors actually reviewed. Include the disclosure before the references, in each relevant caption and in item 16. The [publisher policy](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) and the journal guide govern acceptable uses. Never present simulated images as observed patient data.
- [ ] Check the final text, metadata and archive for confidential material or participant identifiers. Keep licensed data, credentials and unpublished research inputs outside the public release. Confirm any applicable ethical requirements with the authors' institutions.
- [ ] Archive the shareable review data, software and generated results in an appropriate repository and verify the link in a logged-out session. Cite the exact version. State any justified limits on sharing. Cataloguing an external cohort conveys no right to redistribute it.

## Files for the submission system

- [ ] Provide the editable LaTeX source, bibliography, all included source files and compiled PDF. Check the title page, unnumbered abstract of at most 250 words, one to seven keywords, numbered sections, Discussion and alphabetical author–year references.
- [ ] Finalize the [editable highlights](highlights.txt). The draft contains four bullets within the 85-character limit, including spaces. Supply a separate editable file accepted by the upload system. Include “highlights” in its filename.
- [ ] Provide a separate landscape graphical abstract. Verify readability at 13 cm and an export at least 1,328 pixels wide. Check that each figure has a separate file, a caption, appropriate disclosures and a citation in the text. Include all cited supplements and their captions.
- [ ] Complete the [Statement of Significance draft](statement-of-significance.pdf) using the [editable source](statement-of-significance.tex). Its 18 numbered labels summarize the prompts. Copy the full current questions from the [official submission checklist](https://www.sciencedirect.com/journal/medical-image-analysis/publish/guide-for-authors) into the final form with the verified answers. Resolve every author flag and remove draft instructions. Submit a single Word or PDF file under the required designation. The guide warns that absent, incomplete or irrelevant responses may cause desk rejection without resubmission.
- [ ] Finalize the [cover letter](cover-letter.md), review upload metadata and obtain corresponding author approval before any transmission.

To rebuild the working response document, run the following from the submission directory. It reads current source counts when the manuscript directory is present.

~~~sh
pdflatex -halt-on-error -interaction=nonstopmode statement-of-significance.tex
pdflatex -halt-on-error -interaction=nonstopmode statement-of-significance.tex
~~~
