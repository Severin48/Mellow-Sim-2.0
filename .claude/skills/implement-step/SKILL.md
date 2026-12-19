---
name: implement-step
description: Implement the next step (or a given step id) of the Mellow Sim roadmap, verify it, and update the checklist and handoff notes so a fresh session can continue with no prior context.
argument-hint: "[step-id] [commit]"
disable-model-invocation: true
---

# Implement one roadmap step

Arguments: `$ARGUMENTS`. Optional: a step id (e.g. `P1.3`), and the word `commit` to commit
after the step passes all checks.

Do **one** step per run. Keep reading to the minimum: the docs are structured so you never need
to read whole files or explore the repo.

## 1. Orient
1. Read `docs/plans/checklist.md`. Take the step from the arguments, otherwise **Next step**.
   - The current phase has no unchecked steps → go to *Starting a new phase* below.
   - The step is ambiguous, or blocked by a user decision → ask before coding.
2. In the phase plan (`docs/plans/NN-*.md`), read only that step's section: find its line with
   `grep -n "^### P1.3" docs/plans/*.md`, then read with offset/limit up to the next `### `.
   Also read the conventions block at the top of the plan file (it is short).
3. Read only the architecture sections listed under **Refs** (`grep -n "^#"
   documentation/architecture.md` for line numbers, then offset/limit).
4. Read the files listed under **Files**. Use CLAUDE.md's crate map instead of searching.
5. Run `git status --short` to see any uncommitted work from earlier sessions.

## 2. Implement
- Stay inside the step's scope and keep to the phase order in CLAUDE.md. Work you discover
  that belongs elsewhere becomes a new step in the plan, not extra code now.
- When unsure of a crate API, read the source in `~/.cargo/registry/src/` rather than guessing.
- Add unit tests for all logic. Every public item gets a doc comment saying what it is for.

## 3. Verify
Run these and fix until they pass:
```
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
Then do the step's **Verify** items (run the CLI, launch the GUI briefly and check its log, and
so on). If an item needs the user's eyes (for example, how the window looks), say so explicitly.
In that case, mark the step done only if everything else passed, and add "needs user check" to
the handoff note.

## 4. Update the docs (always: this is what lets the next session start cold)
1. `docs/plans/checklist.md`:
   - Tick the step `[x]` and set **Next step** to the next unchecked id and title.
   - Add a handoff note at the **top** of *Handoff notes*: `- YYYY-MM-DD · P1.3 · ` followed by
     1–3 lines: what exists now, anything surprising, anything left half-done or needing the
     user. Keep at most 10 notes. When removing old ones, first move any lasting fact into
     CLAUDE.md (gotchas) or architecture.md.
2. Phase plan: if the scope changed, edit the step's text. Put new work in a new step section
   (e.g. `P1.3a`) and list it in the checklist too.
3. `documentation/architecture.md`: update it when a design decision was made or changed, and
   log the decision in §9.
4. `CLAUDE.md`: only for facts every session needs (new commands, gotchas). Keep it short.
5. If the phase is now complete: mark it done in the checklist and the roadmap, then point
   **Current phase** at the next phase ("steps not yet written").

## 5. Finish
- If `commit` was passed and all checks pass: stage the step's files and commit with the message
  `P1.3: <step title>`, followed by the attribution lines from the system reminder. Otherwise,
  don't commit; give the suggested message instead.
- Final message (short): what was built, the check results, anything the user must look at, and
  the next step's id and title.
- End the final message with a small progress table, percentages rounded to whole numbers:

  | Scope | Progress | % |
  |---|---|---|
  | Step P2.2 (title) | 5/5 items | 100% |
  | Phase 2 (name) | 2/4 steps | 50% |
  | Project | Phase 1 done, Phase 2 at 50% | 25% |

  - **Step:** share of the step's **Details** bullets and **Verify** items that are done (100%
    once the step is ticked; less if something was deferred or left half-done).
  - **Phase:** ticked steps / steps of the current phase.
  - **Project:** Phases 1–6 of `00-roadmap.md` weigh equally (Phase 0 is setup and does not
    count): (done phases + current phase's share) / 6. Phases not yet broken into steps count
    0 until they start. Say it is an estimate when a later phase is still unplanned.

## Starting a new phase
When every step of the current phase is checked:
1. Read that phase's section in `docs/plans/00-roadmap.md` and the architecture sections it
   implies, plus the latest handoff notes and Baselines.
2. Write `docs/plans/NN-<short-name>.md`: a goal paragraph, a conventions block (decisions that
   hold for the whole phase), then one `### PN.k — Title` section per step, using the template
   below. Make steps coarse: group related tasks into one step (a whole feature, end to end,
   e.g. library code + CLI command + measurements), so a phase has about 2–4 steps. Each step
   still fits one session and ends in something testable and preferably visible.
3. List the steps in `checklist.md` and set **Current phase** and **Next step**.
4. Stop and show the step list to the user for review. Do not implement in the same run.

## Step template
```
### P1.3 — Title
**Goal:** one sentence.
**Files:** paths to create or change.
**Refs:** architecture §x.y; other docs.
**Details:** what to build; decisions already made; known pitfalls.
**Verify:** commands and observations that prove it works.
```
