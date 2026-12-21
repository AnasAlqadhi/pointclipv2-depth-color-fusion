# Journal-format version: notes

**21 Dec, latest:** Anas said the course PDF must follow the course's own criteria, not a journal look. The final
course PDF is now built from `report/REPORT_DRAFT.md` with `scripts/build_report.py --final` (D14). This folder
keeps the journal-format version (output `submission/*_journal_format_DRAFT.*`, not committed) for the Q2 plan.

## Earlier note

**21 Dec, later:** Anas asked for the FINAL course paper from this source (not for IEEE Access; a Q2 journal later,
see `docs/PUBLICATION_TRACK.md` §7). Built: `submission/Alqadhi_YZM5110_Practical.pdf` (+ `.docx`), 11 pages.
Changes from the IEEE draft: course line on top instead of DOI/date, no journal logo, footer "YZM5110 PRACTICAL
PROJECT, FALL 2026", repository line on page 1, no biography, short AI statement (Claude did most of the work,
like the 18 Nov research report), one future-work sentence (SUN RGB-D, other fusion methods, frozen label-free check).
Items 2, 6 below are done; the repository URL `github.com/AnasAlqadhi/pointclipv2-depth-color-fusion` only works
after the push (item 7).

# (Earlier) IEEE Access version of the report

Built 21 Dec 2026 by Claude Code at Anas's request ("rewrite this paper again with all the requirements and the
requirements of IEEE Access"). Files:

- Text source: `report/ieee_access/paper_source.md` (edit this, not the .docx)
- Builder: `report/ieee_access/build_ieee_access.py` → `submission/Alqadhi_YZM5110_Practical_IEEEAccess_DRAFT.docx` + `.pdf` (11 pages)
- Number check: `report/ieee_access/check_numbers.py` (every number in the text is found in a saved result file)
- Rebuild after any edit (from `practical/`): `../project/.venv/Scripts/python.exe report/ieee_access/build_ieee_access.py`

## ✅ Course brief requirements covered
| Brief item | Where in the manuscript |
|---|---|
| Intended user, use, measurable success criteria | I Introduction; VI-C (criteria checked) |
| Novelty: 4 questions + comparison table | II-E + Table I |
| Data, modalities, ethics | III |
| Method, architecture diagram | IV, Fig. 1 |
| Six evaluations (main, scene-disjoint, ablation, resources, failure analysis, demo) | VI-A to VI-H, Tables III–V, VIII–X, Figs. 2–6 |
| Limitations | VIII |
| AI-use disclosure | ACKNOWLEDGMENT |
| Repository link on page 1 | front matter, `[REPOSITORY URL]` placeholder |

## ✅ IEEE Access requirements covered
- Official IEEE Access Word template (styles, page size, logo, two columns). Only a sanitized copy of the styles
  (`access_base.docx`, styles only, no text) is kept here.
- Abstract 248 words (limit 250), one paragraph; INDEX TERMS in alphabetical order.
- Roman-numbered sections, lettered subsections; "TABLE I" + small-caps title above tables; "FIGURE n." below figures.
- IEEE-style references, numbered by first citation; American spelling in the text; italic variables, upright functions.
- AI use disclosed in the Acknowledgment (IEEE policy).

## 👉 Anas must do (in this order)
1. **Read the whole PDF.** The text was drafted by Claude. The AI sentence in the Acknowledgment says you
   "reviewed and edited the text": it is only true after you do. Change anything that does not sound like you.
2. **Fill the placeholders:** affiliation, e-mail, funding line (or "This work received no external funding."),
   repository URL (after the push), your biography and photo (IEEE Access needs both for every author).
3. **Check these references** (Claude wrote them from memory and could not open every paper):
   - [18] DTTD-Mobile: authors, exact title and venue (I used CVPR Workshops 2025; please confirm on the dataset page).
   - Page numbers of [1]–[8], [11], [13], [16], [17], [19].
   - OpenShape [9], Uni3D [10]: no page numbers given (NeurIPS / ICLR); fine for IEEE, but check the titles.
4. **Read at least QMF [5]** before you defend the novelty claim (it is the closest prior method).
   Literature in `docs/LITERATURE.md` was compiled by Claude; do not say you read papers you did not read.
5. **Figures still say "colour"** inside the images (Figs. 2–6; Fig. 1 was redrawn as "color").
   Redrawing Figs. 2–5 needs `scripts/analyse_test.py`, which reloads the test outputs; I did not re-run it, to
   keep the test split untouched. For the course this is fine; for a real IEEE submission ask me to redraw them
   from the saved per-object results.
6. **Decide which PDF you upload for the course.** This IEEE version is complete and covers the brief.
   The older draft `submission/Alqadhi_YZM5110_Practical_DRAFT.pdf` is still there. After your approval I copy
   the chosen one to the required name `Alqadhi_YZM5110_Practical.pdf`.
7. **Approve the public push + tag `practical-v1`.** Section VII uses the code in `pub/` and the results in
   `results/pub/`; they must be in the repository before the tag (decision D13). DTTD data is never committed.
8. Record the demo (`demo/RECORDING_GUIDE.md`) and upload the PDF + repo link by **23 Dec**.

## Before a real IEEE Access submission (later, not for the course)
- Redraw figures in American spelling; add your photo; fill the real affiliation and funding.
- Consider a second real dataset (OmniObject3D account) to strengthen Section VII.
- A course report is not a prior publication, but check the course rules on reusing it.
