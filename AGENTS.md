# Rules for any AI model working in this folder

For every assistant: Claude Code, Antigravity, Codex, Cursor, anything else. The project is graded on honesty
and rigour, so a broken rule here is academic misconduct, not just a bug.

## The rules
1. **Never write a number you did not measure.** Not in the report, README, STATUS, slides or a commit message,
   not as a placeholder or "approximately". If something has not run, its status is `not run`.
2. **Published and measured numbers never mix.** A paper's number is labelled as the paper's, in its own column.
3. **The test split is touched once.** Every prompt, view weight, threshold, gate and hyperparameter is chosen on
   the validation split (carved from the training split, by scene). The final test run happens after the
   design is frozen, and that freeze is written in `DECISIONS.md` first. This is the issue we found in the
   released PointCLIP V2 code, so we must not repeat it.
4. **`WORK_LOG.md` is append-only.** One row per session or run, including failed and disappointing ones.
   Never edit or delete an earlier row; add a correction row instead.
5. **Never weaken a test to make it pass.** Run `pytest tests -q` before every commit.
6. **Stay inside your task.** Work one task at a time from `TASKS.md`. Do not change the topic, dataset,
   modalities or the success criteria. Those are Anas's decisions (see `DECISIONS.md`). If you think the plan
   is wrong, write it in the task's notes and stop.
7. **Never commit data.** `data/` is gitignored: ScanObjectNN is licensed (Anas accepted the terms on
   14 Nov 2026). Never commit credentials, checkpoints or upstream code; record upstream commit hashes instead.
8. **Disclose AI use.** One row per session in `../AI_USE.md`, naming the tool and what it did.
9. **Negative results are results.** If the gate does not beat the baselines, report that clearly. Do not keep
   searching for a configuration that wins and present only that.
10. **Credit and understanding.** Anas has to explain everything in the defence. Never present literature
    notes compiled by a model as Anas's own reading. Explain steps simply and say which steps Anas must do.

## Working agreement
- Each experiment = one script in `scripts/` + one config in `configs/` + saved outputs in `results/` + one
  `WORK_LOG.md` row. No results from notebooks or ad-hoc one-liners.
- Set and record seeds. Repeat anything random (gate training) with 5 seeds.
- Laptop: Anas teaches on it. At most 4 workers, low process priority, check free RAM before GPU jobs.
- Commit small, with messages that say what was measured.

## Who decides what
Anas decides the direction, the success criteria, the novelty statement wording and everything about the
submission. Models implement, measure and draft.
