# SPRT (protected)

Spec Section 9 and D-023. `configs/` holds one file per test (engines, options, limit, concurrency, maximum pairs, opening order, SPRT bounds, adjudication). `results/` holds the summary output of every test, kept whether H0 or H1 was accepted, inconclusive or aborted, and the stored compliance, machine and determinism evidence.

## Pins

`fastchess.lock` holds the fastchess tag, commit and version line, and the opening book's name, URL, archive and file SHA-256 and line count, the shuffle seed and the SHA-256 of the shuffled book. fastchess is built from source at the pinned commit, outside the repository. The book is not committed. It is shuffled once with the pinned seed (`enginetools.book shuffle`) and played in sequential order, so no opening repeats. `run.sh` refuses to run if the fastchess version line, the SHA-256 of the book or of its shuffled copy, or the line count differ from the lock file, if the book has fewer lines than the config's `pairs_max`, or if it has a duplicate position (first four FEN fields).

PGNs, engine logs and fastchess autosave files stay outside the repository, in run directories under `$SPRT_RUNS`. Their SHA-256 hashes are written into the results files.

## Environment

| Variable | Meaning |
| :- | :- |
| `FASTCHESS` | absolute path of the pinned fastchess binary |
| `SPRT_PINNED_BOOK` | absolute path of the pinned `.epd` |
| `SPRT_BOOK` | absolute path of its shuffled copy |
| `SPRT_RUNS` | directory for run directories, outside the repository |

The Python tooling lives in `train/enginetools/` and runs as `uv run --frozen --no-sync --offline` from `train/`, so a run never syncs, resolves or downloads.

## Modes

`run.sh` builds the engine in `build-match/` from the current HEAD each time, writes `build-match/BUILD_INFO` (commit, configure line, compiler, binary SHA-256), and runs its checks in this order, stopping at the first failure:

1. fastchess version line equals the lock file;
2. book: hashes, line count, duplicate positions, shuffled copy;
3. Python environment (`train/.venv`, `import enginetools`);
4. `ALLOW_PROTECTED=1` (run mode and `--record` only);
5. clean tree: no entries in `git status --porcelain --untracked-files=all` except untracked files under `sprt/results/`, so that an aborted run's results file can stay in place while the run restarts;
6. HEAD is an ancestor of the local `origin/main`, with no fetch; the SHA is recorded (run mode only; `--unmerged` skips it and marks the header);
7. Release build with warnings as errors;
8. `engine bench` equals the `Bench:` line of HEAD's commit message (`cmake/check_bench_commit.cmake`); a commit without one fails, so every commit the scripts run on carries a `Bench:` line;
9. `compliance.sh` passes (INV-I1);
10. canary.

| Mode | Checks | Plays | Writes |
| :- | :- | :- | :- |
| `--dry-run [--unmerged]` | none | nothing | nothing; prints the command and header |
| `--preflight` | 1 to 3, 5 to 9 | nothing | `build-match/`; `preflight.log` in a run directory |
| `--canary` | 1 to 3, 5 to 10 | 4 pairs, fixed rounds, SPRT off | as preflight, plus the canary's PGN, engine log and check output |
| `--determinism --rounds N --concurrency C` | 1 to 3, 5 to 9 | N pairs, fixed rounds, SPRT off | as preflight, plus the PGN and log |
| `--determinism-compare ID ID ID [--record]` | 4 with `--record` | nothing | stdout; with `--record`, `results/YYYY-MM-DD-determinism.txt` |
| run mode `[--unmerged]` | 1 to 10 | the config's SPRT, up to `pairs_max` pairs | as canary, plus `results/YYYY-MM-DD-<test_id>[-N].txt` |

The canary checks the engine log: each option goes only to its engine, every search command is exactly the configured `go nodes`, every game starts with `ucinewgame`, no option error, the HCE's reported scores not all equal, not every pair 1-1, and nothing is written into the repository. The determinism comparison matches games of three runs by opening and colour and requires identical movetext.

A results file holds a header (commit, clean tree, main or unmerged, local `origin/main` SHA, machine, compiler, configure line, bench total, binary SHA-256, compliance, fastchess version, book, config, the exact command, times), fastchess's output verbatim, and a footer recomputed from the PGN by `enginetools`: pairs keyed by opening, duplicate openings (any marks the run aborted), pentanomial counts recounted and compared with fastchess's, `Termination` counts, an independent LLR from both sets of counts, and PGN and log hashes. The verdict is taken from the LLR and the bounds: when the last scheduled game finishes inside the bounds, fastchess 1.8.3 prints "H1 was accepted", which is wrong. A watchdog stops fastchess if neither the PGN nor its output grows for 5 minutes, since fastchess has no bestmove timeout under a node limit.

An interrupted or aborted run is kept and labelled with its reason, and the run restarts with the same seed into a new results file. A run is never repeated with a different seed or settings.

### Test-only options

`--test-lock FILE`, `--test-config FILE` and `--test-skip book-count` replace the committed lock file or config, or skip the book line count, for exercising failure cases. They are accepted only with `--preflight`, `--canary` or `--determinism` without `--record`, refused in run mode and with `--record`, and they stamp `TEST` into `run.sh`'s own output lines and the run id.

## Other scripts

| Command | Writes |
| :- | :- |
| `compliance.sh [--record]` | stdout; with `--record`, `results/YYYY-MM-DD-compliance.txt`. Runs `fastchess --compliance` on `build-match/engine` with a 60 s timeout; passes only on exit 0 with every step passed |
| `compliance.sh --engine PATH` | stdout only (`--record` refused); for testing the failure path |
| `python -m enginetools.machine [--record]` | stdout; with `--record`, `results/YYYY-MM-DD-machine.txt` (`sysctl` core tiers and model, `sw_vers`) |
| `python -m enginetools.b2 [--record]` | stdout; with `--record`, `bench/results/YYYY-MM-DD-b2-evaluator-nps.txt`. Refuses unless the tree is clean and `build-match/` was built at HEAD; with `--record`, refuses on battery power |

## Protected writes

Every `--record` and run mode refuse to write without `ALLOW_PROTECTED=1`. This is a convention, not a barrier: setting the variable inline on the command line passes it in any session, and the editor hooks do not see writes made by scripts. Results are written only in sessions started with `ALLOW_PROTECTED=1`.
