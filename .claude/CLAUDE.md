# Instructions for Claude — mutools-dti

Refactor in progress on branch `refactor`: start with [docs/plan/README.md](../docs/plan/README.md)
(index and status), then the file of the current phase only. Global design and decisions D1–D22:
[docs/plan/overview.md](../docs/plan/overview.md) (grep the section needed).

## Working rules

- Work one logical step at a time and stop for review after each, unless told to continue without
  stopping.
- Commit only when asked; push only when explicitly asked.
- If the project defines a commit subagent (e.g. `.claude/agents/git-commit.md`), every commit goes
  through it: give it the files to stage and the message; never run `git commit` in the main session.
- Every report or proposal gives an overview of the modules, classes and functions created, changed or
  removed.
- Say plainly when something is bad practice or inefficient; ask when instructions are unclear; debate
  whether added complexity is worth it before adding it.
- Rationalization rule: one responsibility per module, one definition per concept, one mechanism for
  similar cases, no duplication.
- Review documents are debated item by item before acting; once done they go to an archive folder, their
  outcomes in the plan.
- Each change updates its documentation, kept limited: `CHANGELOG.md` and the plan (status and
  decisions). No architecture document beyond overview §3; no examples, no benchmarks (for now).

## Plan (keep the reading small)

- `docs/plan/README.md`: the index and status of every step; read it first.
- `docs/plan/phase-<n>.md`: design, decisions and measurements of a phase; open only the file of the
  phase being worked on.
- At the end of a step: its status line in the README and its decisions in the phase file, in the same
  commit.
- Commit state is not recorded in the plan: a step committed with its plan update is written
  "done (date)", without a hash or "uncommitted" (a commit cannot hold its own hash; no follow-up commit
  to mark it); the commit message names the step (found by `git log --grep`). "Uncommitted" only for
  work left uncommitted at a `/clear`.
- Large documents (overview, changelog, archive): grep or read the relevant section, not the whole file.

## Context: when to suggest /clear or /compact

- Suggest `/clear` at the end of a step, once its work is committed (or described as uncommitted in the
  plan) and its status line and decisions are written in the plan: a new conversation resumes from the
  plan.
- Suggest `/compact` in the middle of a step when the conversation has grown large (long outputs:
  comparison tables, test logs) and the step must go on with its working state (what was tried, what
  remains).
- Never suggest either while a background run is going (its output would be lost) or while decisions
  agreed in the conversation are not yet written.
- Before suggesting, write what a new conversation would need (status line, decisions, pending items) and
  say in one line what it will resume from.

## Tests

- Single unit-test suite (no fast/slow tiers): during work, only the tests relevant to the change; the
  whole suite before commits and at the end of each plan step.
- Unit tests only for the functions listed in overview §6, on dummy (synthetic) data, writing only to
  `tmp_path`. No data-dependent test in the repo: parity scripts live outside it (`DATA_ROOT\parity\`).
- New code comes with its tests (within the overview §6 list); an optimized path, if any, is covered by a
  test comparing it with the reference path.

## Conventions

- Naming: functions named after what their signature does; a function never has the name of its module.
- Third-party code under incompatible licences (e.g. AGPL) is never copied into the project.
- Releases and versions are decided by the user.
- Commit messages: imperative, type prefix (`feat`, `fix`, `refactor`, `test`, `docs`, `chore`), ≤ 72
  chars, naming the plan step.

## Project rules

- Keep the `machines` API (toolbox, program and target names, CLI `mutools-dti`).
- `legacy/mutools_dti`: old code, read-only reference (D22); never edit, import or test it. Deleted in
  phase 11.
- No new `mutools` imports. Only `src/mutools_dti/fatwater/fwqpbo.py` may import `mutools` (temporary,
  replaced in phase 10b).
- I/O, interpolation, registration: `tomio`; DICOM: `dicomstack`. Fix their bugs in their repos (with a
  test there), not with workarounds here.
- Until parity (phase 7) keep the old numerical behaviour, including known bugs, marked `# PARITY: ...`.
- Data root `C:\Users\py.baudin\Documents\Projets\projects-2025\2025_diffusion\tests\` (`DATA_ROOT`):
  parity scripts in `DATA_ROOT\parity\`, baseline in `DATA_ROOT\baseline\`. Never write into
  `DATA_ROOT\data\` or `DATA_ROOT\work\`; never commit data.
- Old code / baseline: conda env `mutools` (do not modify). New code: conda env `mutools-dti`.
