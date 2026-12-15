# Test strategy

Policy for what gets tested, at which tier, and how. Read it before adding, changing, moving or
deleting a test. The harness mechanics (markers, fixtures, the corpus, thinning, the wrappers'
flags) are in `tests/README.md`; this file says which of them a test should use and why.

## The principle

DEscape edits files the user made, in a format the game owns. A test exists to stop a bad
failure, chiefly one that loses or damages a scenario, or makes AoE2:DE reject it. Everything
else (the look of a panel, copy, layout pixels, tuned constants, the exact shape of the code) is
free to change, and a test that blocks a deliberate design change has failed at its job: loosen
it to the behaviour or delete it, never re-pin the new value.

## What stays rigorous

These are this project's impact cues. A change on one of them owes tests that fail on revert,
and a bug fix on one of them gets a regression test.

- The write path, and round trips against files the game wrote (`write_scenario()`,
  `build_patched()`, byte identity of an unedited save).
- The verbatim rule and its listed exceptions; the `unit_const`, `garrisoned_in_id` and
  `reference_id` rules; the per-game and pre-DE write guards; the compatibility-mode writer
  (`AGENTS.md`, "Hard rules").
- The scripting facade: `ScriptRun` rolls back a run that bypasses it.
- The `mods/subscribed` refusal in every writer, tools included, and the game-profile backups.
- Undo and redo.
- Persisted user files: settings, key bindings, macros, prefabs, themes. A file an older version
  wrote must still load.
- The app starting, and crash reports.
- The release render diff (`tests/test_release_render_diff.py`).

## Layers and tiers

Put a check at the lowest layer that sees its failure.

| Layer | What it catches | When it runs |
|---|---|---|
| ruff and the lints | style, import layering, private-API and module-family reach | every quick run (`test_lint.py` and the lint tests) |
| quick suite | everything that needs no local data and is not `slow`, the test map items included | `./run_quick_tests.sh`, CI, `tools/ci_parity.sh`; the per-change gate |
| full suite | quick plus `slow` plus every `corpus` item on the complete `examples/` | `./run_full_tests.sh`: before a release, after touching rendering or write-path internals |
| install-backed leg | real game art and data: sprite reach, real-asset composites, the release render diff | any run with `AOE2DE_INSTALL_PATH` set; a release full run sets it |
| review packs | whether a render reads right (`tools/REVIEW_PACK.md`) | render-affecting changes |
| in-game check | what only AoE2:DE can say: it opens, shows and saves the file | write-path features, through a before/after scenario pair |

About 600 items need an install and skip without one, including the release render diff. A plain
`./run_full_tests.sh` does not set the variable, since it cannot know where the game is, so a
full run that should cover them sets it:
`AOE2DE_INSTALL_PATH=/path/to/AoE2DE ./run_full_tests.sh`.

## Admission

What a change owes follows its risk: impact (a miss is costly, one of the rigorous surfaces
above) and likelihood (new logic, timing, a bug that came back, code no test exercises).

- **A new test names the failure it catches** that no cheaper layer catches, and sits at the
  lowest layer that sees it.
- **A bug fix gets a regression test when the bug is on a rigorous surface or came back.** Run
  the revert to see it fail. A low-risk fix needs none: the suite stays green and the fix's
  reproduction is re-run.
- **New logic gets contract tests**: invariants, boundaries, decision tables. Not one test per
  plan step.
- **A new test with a mean item over 1 s, on a surface not listed as rigorous, goes `slow`**, or
  its commit message says why it stays quick.
- **Refactor goldens, tool self-tests and harness self-tests go `slow`.** Exceptions stay quick:
  back-compat goldens (what a saved file or macro replays), outside oracles (a reference the code
  did not produce), drift guards on shipped or generated files, write guards in tools
  (`test_tool_write_guards.py`), harness guards whose failure would silently weaken, misroute or
  hang every run, and the lints.
- A test that reads the test map is marked `test_map`, and a corpus test that asserts counts
  measured on `examples/` calls `conftest.require_reference_corpus()` (`tests/README.md`,
  "Adding a test").

## Shape

- **Contract and table tests**, not per-step tests. An exhaustive small domain is one looping
  test that reports every failing input; parametrize only where setup or meaning differs.
- **No equality pins on values a human tunes**: colours, layout pixels, tuned constants, copy.
  Read the source constant or assert a relation. For copy, pin the behaviour (a message names
  Edit > Undo, not a hard-coded key), not the sentence.
- **A census of the private corpus pins per-file rows and skips unpinned files**, and a coverage
  count is a floor. Adding a scenario to the corpus then needs no re-pin, while a pinned file
  that changes still fails.
- **A source-text pin** is only for what no behaviour test can reach (import layering, a
  read-only module). It is deleted, not rewritten, when that code is redesigned.
- **A redesign deletes the old design's pins** in the same commit; a test that only checks
  something is gone protects nothing.

## Budgets

- **Quick suite: 15 min wall and 60 CPU-min of summed item time**, on 4 workers at a load
  average under 10. On 2026-12-12 it ran 19:03 and 75 CPU-min with the load average rising
  from 3.6 to 28.7 during the run, and 18:50 and 74.2 CPU-min at load 9-13 after the moves that
  came with this file. On 2026-12-14, after cutting two scenario-load hot spots and freezing
  the session baseline between periodic collections (`tests/README.md`), it ran 12:46 and 50.1
  CPU-min, then 12:13 and 48.1, at load 5-9: under budget.
- **Full suite: 50 min** on 4 workers at a load average under 10, without the install. With
  `AOE2DE_INSTALL_PATH` set it is longer and needs more memory per worker: on 2026-12-12 it ran
  1:58 on 3 workers at load 14-28, peaking near 23 GB.
- Both are warnings, never failures, since load stretches every item. A quick run with no `-m`,
  `-k` or test paths prints a `budget:` warning past either limit, with the load average beside
  it (`conftest.py`'s terminal summary).
- **A change that adds over 10% to the quick suite** says why in its commit message, or tiers the
  new test `slow`.
- Past the budget, the costliest parametrized sweeps are thinned to the full suite
  (`tests/README.md`, "Thinned to the full suite").

## Never go green by removing

Never delete, skip or filter out a failing test to make a run pass. Fix the code or fix the
test. A test that moves tier, merges or retires does so in its own commit with the reason, and
the commit names the check that still covers its behaviour. There is no count guard: moves are
checked by comparing collection before and after (`pytest --collect-only -q`, with and without
`-m "corpus or not corpus" --corpus-full`).

## Audit cadence

Re-audit the suite at a release, or when the quick suite passes its budget: per module, what it
guards (and which rigorous surface), its catch record, its cost from a `--junitxml` run, and a
verdict (keep, move tier, merge, retire).
