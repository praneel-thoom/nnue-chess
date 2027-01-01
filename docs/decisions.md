# Design decisions

Format: ID, date, decision, rationale, alternatives rejected, revisit condition.

## D-001 Engine base: own engine on a vendored movegen library (2026-12-20)

Decision: search, HCE, NNUE, datagen and UCI are implemented in this repo. Board representation and legal move generation come from Disservin/chess-library (`chess.hpp`, MIT, C++17, header only), vendored and pinned to a commit hash in `third_party/README.md`.

Rationale:
- The project's focus is the training pipeline and the inference path. Legal move generation is a solved, well-tested problem with a high bug cost.
- Perft (INV-B1) still verifies the integration end to end.
- Feature deltas for the NNUE (moved piece, captured piece, promotion, castling rook, en passant pawn) are computed in `src/board/` from the move before it is applied, so the logic that matters for incremental inference lives in this repo.
- MIT license permits vendoring.

Rejected:
- Writing movegen from scratch: delays the NNUE work with little benefit to the project's goals.
- Forking an existing engine: the baseline evaluation would not be under this project's control, which weakens the comparison.

Revisit when: profiling shows movegen dominates nps, or the library's API blocks clean make/unmake hooks.

## D-002 HCE: PeSTO tapered tables plus a small term set, Texel-tuned on the same data (2026-12-20)

Status: partly superseded by D-019 (tables written for this project, not PeSTO) and D-020 (small term set moves to M3b).

Decision: start from the published PeSTO midgame/endgame tables with phase tapering; add passed pawns, isolated and doubled pawns, king shelter, mobility and bishop pair. Tune all terms with Texel tuning on the M3 dataset.

Rationale: comparing an NNUE against an untuned HCE overstates the gain. Fitting both evaluators to the same labels makes the Elo comparison about representation rather than about which evaluator was tuned.

Rejected: PeSTO alone (too weak a baseline); a large HCE (out of proportion to its role as a baseline).

## D-003 Network: (768 -> 256) x 2 -> 1, CReLU (2026-12-20)

Decision: 768 inputs per perspective (2 colors x 6 piece types x 64 squares, mirrored for black), shared feature transformer, hidden size 256, single output, CReLU.

Rationale:
- Simplest feature set with a cheap, exact incremental update: a quiet move is one subtraction and one addition per perspective, a capture adds one more subtraction, and king moves never force a refresh.
- Trains well on tens to hundreds of millions of positions, which is what single-machine selfplay can produce. HalfKP and HalfKA style inputs need far more data to outperform it.
- 256 int16 lanes per perspective map cleanly to NEON (8 lanes per 128-bit register) and AVX2 (16 lanes per 256-bit register).
- A widely used shape among small engines, so results are comparable.

Planned ablations, each with its own SPRT: hidden 128 vs 256; SCReLU vs CReLU; 8 output buckets by piece count; king buckets with horizontal mirroring (requires refresh logic and a per-king-square accumulator cache, stretch only).

## D-004 Quantization: QA = 255, QB = 64, SCALE = 400, int16 weights, int32 output (2026-12-20)

Rationale: standard for CReLU perspective networks. int16 accumulators fit the overflow bounds in INV-T3 with margin. Integer arithmetic makes the SIMD and scalar paths bit-exact (INV-N2) and the bench signature platform independent (INV-S1).

## D-005 Training stack: PyTorch, sparse inputs, memmap records (2026-12-20)

Decision: feature transformer implemented as `nn.EmbeddingBag(mode="sum")` over active feature indices (at most 32 per perspective); AdamW with a cosine schedule; weight clamping to quantization-safe ranges; MSE in sigmoid space. Data read through a numpy memmap of fixed 32-byte records with vectorized decoding. Device: CPU or Apple MPS, whichever measures faster at M4.

## D-006 Datagen (2026-12-20)

Status: the opening rule ("8 random plies after a book line") is superseded by D-030. The other parameters stand.

Initial parameters, confirmed by measurement at M3: fixed nodes per move (start at 5,000), 8 random plies after a book line, adjudication of decisive games at a stable large score, the first 8 plies and noisy positions skipped (INV-D3), shards of 10M records with a SHA-256 manifest.

## D-007 SPRT tooling and protocol (2026-12-20)

Decision: fastchess (MIT), pinned version. Two tests, at fixed nodes and at 10+0.1, with bounds [0, 10] for NNUE vs HCE. Details in spec Section 9.

Rationale for two tests: fixed nodes alone favors the evaluator that costs more per node. Fixed nodes isolates evaluation quality; the time control measures practical strength.

## D-008 SIMD: scalar reference plus NEON and AVX2, selected at compile time (2026-12-20)

Decision: CMake option `NNUE_SIMD` in {AUTO, SCALAR, NEON, AVX2}. The scalar path is always built and serves as the parity reference in tests. No runtime dispatch in v1.

## D-009 Compute (2026-12-20)

Decision: all datagen, training and testing run on a single local machine (Apple Silicon). Throughput numbers in this repo refer to that machine unless stated otherwise.

## D-010 Train, validation and test split by game id (2026-12-20)

Rationale: positions from one game are highly correlated, so a position-level split leaks and inflates validation scores. The test split is also the pool for the analysis section.

## D-011 Additional HCE terms are hypotheses, each with its own SPRT (2026-12-20)

Decision: hand-designed terms (outposts, rooks on open files, king attack, bad bishop and similar) enter the HCE one at a time. Weights come from Texel tuning, never hand-set. Each term gets an SPRT against the HCE without it, at Test A conditions with bounds [0, 5]. Every result, pass or fail, is recorded below.

Rationale: terms that sound right often add nothing once search is involved. A recorded pass/fail table is more informative than a feature list, and a stronger HCE makes the NNUE comparison more credible.

Limit: M3b is time-boxed. The HCE is the baseline, not the product.

| Term | SPRT result | Games | Commit |
| :- | :- | :- | :- |

## D-012 Lichess deployment (2026-12-20)

Decision: after M8, run the engine as a Lichess BOT through the open-source lichess-bot bridge (UCI, Python 3.11 or later) on a dedicated BOT account.

Rules:
- The OAuth token is supplied through the environment and never stored in the repository. `lichess-bot/` and `config.yml` are gitignored.
- Casual games only until the M8b gate passes, then rated.
- The Lichess rating is reported as a demo with game count and time control. The Elo claim remains the SPRT (spec Section 9).

## D-013 Vendored chess-library pin and exact en passant keys (2026-12-20)

Decision: vendor chess-library at `e6ef6b7a54a38534864f4cdafe8354162cd3e23e` (0.9.12), unmodified. All moves go through `Position::make`, which uses `makeMove<true>`, so an en passant square is recorded only when a legal en passant capture exists.

Rationale: by default the library records the square even when the capture is illegal, while its FEN parser drops it. The same position could then have two Zobrist keys depending on the path, which affects the transposition table, repetition detection, dedup (INV-D5) and INV-N3. Comparing the incremental key with a recomputed key does not detect this, so the tests also compare with the key of the reparsed FEN.

Rejected: the default mode, which saves a legality check on some double pawn pushes; editing the vendored header.

Revisit when: the pin is updated. Rerun INV-B1 to INV-B3.

## D-014 Perft oracle: sources and depth split (2026-12-20)

Decision: `tests/oracle/perft_test.cpp` enforces INV-B1 at two sizes. The full-depth counts are those in spec Section 4.1. The FENs and the reduced-depth counts, which the spec does not list, come from the Chess Programming Wiki perft table (https://www.chessprogramming.org/Perft_Results).

- Reduced, label `oracle`, run in CI: every depth from 1 up to startpos d4, Kiwipete d3, pos3 d5, pos4 d4, pos5 d3, pos6 d3.
- Full, label `perft_full`, run locally before each milestone gate: `ctest -L perft_full`. CI selects labels with the regex `fast|oracle`, so this label must contain neither word.

Rationale: the full depths visit about 594 million leaf nodes, too many for every pull request, above all in the sanitizer build. Running every reduced depth shows the shallowest depth that fails. The wiki table agrees with the spec on all six full-depth counts.

Rejected: generating the reduced counts with this engine or the vendored library, since the oracle would then check the code against itself.

Revisit when: the reduced depths prove too slow in CI, or miss a bug that the full depths catch.

## D-015 Search conventions (2026-12-21)

Decision: fail-soft negamax with these rules.

- Mate scores count plies from the root: being mated at ply p scores -(32000 - p). A draw scores 0.
- Below the root, one earlier occurrence of a position counts as a draw if it came after the root. Occurrences up to and including the root count only when there are two, which is the threefold rule. Checkmate takes precedence over the 50-move rule. The root is never scored as a draw without searching, because a move is required.
- Quiescence searches all evasions when in check. Otherwise it stands pat and searches captures and queen promotions, with or without capture. It detects checkmate but not stalemate, which is left to the main search.
- An interrupted iteration is discarded.

Rationale: a side that can repeat once inside the search can repeat again, so the first repetition there already shows the draw. A position that occurred once in the game is not a draw yet, and scoring it as one would misjudge a return to it. Leaving out the other quiet moves keeps quiescence nodes cheap; the cost is that a stalemating move at the last ply is scored by material until the next iteration.

Rejected: counting any single earlier occurrence, including those before the root; requiring threefold repetition inside the search; generating all moves in quiescence to detect stalemate; using the partial result of an interrupted iteration while moves are not ordered.

Revisit when: move ordering puts the previous best move first.

## D-016 Core code explanations are due at milestone close (2026-12-21)

Status: superseded by D-017.

Decision: every change to core code (`src/nnue/`, `src/search/`, `src/eval/`, `train/model.py`, `train/export.py`) gets a short written explanation of what the code does and why. It is required before the milestone that contains the change closes, in addition to the milestone conditions in spec Section 7. It is no longer required before the pull request is merged.

Rationale: the parts of a milestone build on each other and later ones revise earlier ones, so an explanation written at the end describes the code that remains. Pull requests are not held up by it, and the milestone gate still ensures that none is skipped.

Rejected: requiring the explanation before each merge, as before; dropping the requirement.

Revisit when: explanations pile up at the end of a milestone, or core code is merged that cannot be explained at the gate.

## D-017 No separate explanations of core code (2026-12-21)

Decision: supersedes D-016. Changes to core code no longer need a separate written explanation, neither before a merge nor before a milestone closes. The milestone conditions are those in spec Section 7.

Rationale: the reasons behind the code are already recorded in comments next to non-obvious choices and in this file. A separate text repeats them and can go out of date.

Rejected: keeping the requirement at milestone close (D-016).

Revisit when: comments and decision entries prove insufficient to understand a core component.

## D-018 Transposition table and move ordering (2026-12-21)

Decision:

- The caller owns the table and passes it to the search. Size 0 switches it off. Entries are 16 bytes with the full 64-bit key, in buckets of four.
- Replacement is by generation, then depth. An 8-bit generation counter advances once per search, and each entry records the generation that wrote it. A store takes, in this order: the entry with the same key, an empty entry, the shallowest entry of an older generation, the shallowest entry of the current generation. A new result is always stored. An overwritten entry for the same key keeps its move if the new result has none.
- Mate scores are stored as distances from the node and converted to distances from the root on probe.
- Draw tests come before the probe. The root never returns a stored score. A position that has occurred before is neither cut off nor stored. The same holds when the halfmove clock plus the depth or mate distance of the score reaches 90.
- Quiescence does not use the table.
- A table move is played only if it is in the list of legal moves.
- Moves are ordered: table move, captures and queen promotions by value, two killers per ply, quiet moves by history, underpromotions. At the root the best move of the previous iteration takes the place of the table move. Killers and history start empty at every search.
- An interrupted iteration is still discarded (D-015).

Rationale: the key contains neither history nor clock, but draw scores depend on both. Without these rules, the entry of the root position can hide a perpetual check, and a mate can be reported that the 50-move rule prevents. Using an interrupted iteration would now be sound, since the previous best move is searched first, but its benefit is playing strength and needs a measurement.

Known limits: a stored score can still include a repetition that exists only on the path where it was computed. Scores that rest on deeper entries can overlook a 50-move draw beyond the nominal depth.

Rejected: a global table; mixing the halfmove clock into the key; ignoring path dependence; keeping killers and history between searches, which would make results depend on more than the table.

Revisit when: strength tests are available for quiescence probing and for partial iterations, or search uses more than one thread.

## D-019 Handcrafted evaluation: self-written piece-square tables with tapering (2026-12-22)

Decision:

- The handcrafted evaluation is material plus midgame and endgame piece-square tables, blended by game phase. The tables are written for this project. Each is produced by a short formula from stated design rules (for example: knights lose value with distance from the centre and on the rim; pawns gain value as they advance; the king is sheltered on the wings in the middlegame and central in the endgame). The rules and formulas are stated in the header of `src/eval/hce/pst_tables.hpp`, so the tables can be regenerated from them. No published table is used.
- Material uses textbook values, the same as the material-only evaluation: pawn 100, knight 320, bishop 330, rook 500, queen 900, equal in the midgame and the endgame. Material is added outside the taper.
- Tables are indexed from the piece's own side with a1 = 0: a white piece on square s reads entry s and a black piece entry s ^ 56, as in the NNUE feature index.
- Game phase: knight and bishop 1, rook 2, queen 4, summed over both sides and capped at 24. The table part is (mg * phase + eg * (24 - phase)) / 24 from the side to move, with division truncating toward zero, so that the same board with the other side to move scores exactly the negative. The colour flip of INV-S5 changes neither sum and keeps the score exactly.
- The search takes the evaluation from `SearchLimits::evaluator`, either the HCE (default) or material only. Material stays as the baseline of the M2 SPRT and for search tests whose expected scores were derived by hand from material values.
- Checks: a unit test recomputes every table entry from the stated formulas; rule tests check the orderings the rules imply; orientation, phase, taper, bounds and colour symmetry are tested. A local self-play check plays the HCE against material from 32 fixed openings with both colours at fixed nodes and requires the HCE to score at least 36 of 64 points (wins minus losses at least 8). It is a smoke check against gross errors, not a strength measurement; the M2 gate is the SPRT.

Rationale: published table sets carry licence terms that are unclear or incompatible with this repository (the Chess Programming Wiki copy of the PeSTO tables is CC BY-SA 3.0 without a revision id, and the PeSTO author's page says nothing about reuse), so the tables are written here. Stating them as formulas from rules makes them reproducible and reviewable, and they are untuned on purpose: Texel tuning in M3b replaces the values. Equal material in both evaluators makes the M2 SPRT measure the tables and the taper alone.

Rejected: copying published tables (licence); tables set entry by entry by hand without stated rules (not reproducible); generating the tables at compile time from the formulas (the tables become literal data to be tuned in M3b, so they are written out); phase-dependent material values before tuning; recomputing every hand-derived search test for the HCE; a function pointer or template parameter for the evaluator; floor division in the taper, which breaks the exact negation when the side to move changes.

Revisit when: Texel tuning (M3b) replaces the values (the formula test is then removed), the small term set of D-002 is added, a tempo term is added (it breaks the exact negation when the side to move changes), or the NNUE becomes a third evaluator (M8).

## D-020 M2 handcrafted evaluation is piece-square tables only; the small term set moves to M3b (2026-12-22)

Decision: the HCE of milestone M2, and of its SPRT against material only, is the piece-square-table evaluation of D-019 with no further terms. The small term set of D-002 (passed, isolated and doubled pawns, king shelter, mobility, bishop pair) moves to M3b and is added with the Texel tuner, so that its weights come from tuning. This supersedes D-002 in two points: the source of the tables (D-019) and the timing of the term set. D-002's aim stands: the HCE that the NNUE is measured against in M8 has the term set and is tuned on the same data.

Spec edits needed in a later change-controlled session: Section 7, M2 deliverable, "HCE (PeSTO tables + small term set)" becomes "HCE (piece-square tables with tapering, see D-019, D-020)"; Section 7, M3b deliverable, gains "the small term set of D-002 (passed, isolated and doubled pawns, king shelter, mobility, bishop pair)". Until that edit, the spec's M2 row is out of date and this entry records why.

Rationale: weights set by hand for these terms would be replaced at M3b, and tuning them needs the M3 data. A smaller M2 reaches UCI, `bench` and the first SPRT sooner.

Rejected: a separate task before the M2 SPRT with hand-set or cited weights.

Revisit when: M3b starts.

## D-021 UCI protocol and bench (2026-12-22)

Decision:

- Threads: a reader thread reads standard input. It sets the stop flag on `stop`, on `quit` and at end of input, answers `isready` at once while a search runs, and queues every other line. The main thread executes the queue, the search included, so the search keeps the main thread's stack. A timer thread sets the stop flag for `movetime` and clock limits; the search never reads the clock. A `stop` applies to the running search and to any `go` still queued, never to a later one.
- Ordering: when `bestmove` is written, the search already counts as over. An `isready` sent after `bestmove` is queued behind the commands sent before it and answered once they have run, unless a `go` sent before it has started its search by then, in which case it is answered at once.
- Commands: `uci`, `isready`, `ucinewgame` (clears the table), `position startpos|fen ... [moves ...]`, `go` with `depth`, `nodes`, `movetime`, `infinite`, `wtime`, `btime`, `winc`, `binc`, `movestogo`, `stop`, `quit`, `setoption`, `perft`, `bench`. An invalid `position` leaves the position unchanged. In infinite mode, and for a `go` without any limit that applies, `bestmove` follows `stop` only. `quit` and end of input stop a running search, which prints its `bestmove`, then exit.
- Output: one `info` line per completed iteration with depth, score (`cp`, or `mate` in moves, negative when mated), nodes, time, nps and the best move as `pv`. Errors and notices use `info string`.
- Options: `Hash` 1 to 1024 MiB, default 16 (spec Section 9); the table uses the largest power of two that fits, and the size allocated is reported. `Evaluator` is `HCE` (default) or `Material` and maps onto `SearchLimits::evaluator`.
- Known limits: `quit` does not interrupt a running `bench` or `perft` (they are not searches and do not read the stop flag); a `go` with only the other side's clock (`btime` when White is to move) has no limit that applies and runs until `stop`; `go infinite movetime T` ends at T, because `movetime` sets a deadline even in infinite mode.
- Clock, temporary: budget = remaining / min(movestogo, 30) + increment / 2, at most remaining minus 50 ms, at least 1 ms; 30 moves are assumed without `movestogo`. Clock management (queue row 19, M8b) replaces this rule. The SPRT of queue row 18 (Test B, 10+0.1) runs on this rule unless row 19 is done first.
- `bench`: 16 fixed positions (the six perft positions of D-014, six opening lines of the self-play check, four positions from the search tests), depth 7, the HCE, its own 16 MiB table cleared before each position, independent of the options. Standard output is deterministic and ends with `Nodes searched: <total>`; time goes to standard error. The total is the signature (INV-I2). The depth was chosen by measurement as the largest whose run stays under about 5 s in a local Release build.
- Signature in commit messages: every commit that changes the bench total, and the head commit of every pull request, carries a line `Bench: <total>` in its message body, with the value measured locally. The CI job `bench-signature` builds the engine with GCC and clang on Linux and with clang on macOS and runs `bench` on every event. On a pull request, each build also checks the head commit's `Bench:` line against its own output and fails if they differ or the line is missing; the head commit is taken from the event (`pull_request.head.sha`), not the merge commit that a pull request checkout gives by default. Pushes to `main` skip the message check, so any merge method is allowed. On every event, pushes included, the job `bench-agreement` fails unless the three builds print the same `bench` output line for line. Earlier commits of a pull request are checked locally before review.
- `bench/signature.txt` stays protected. The per-commit check above touches no protected path, so a task that changes search behaviour needs no protected session. `signature.txt` is brought up to date in one batch, a one-line change in a protected session at merge time, not as a gate per task. The comparison of the bench total with `signature.txt` comes in a later change; it is not part of the oracle change (D-022).

Rationale: a search on the main thread needs no platform call for its stack, and `stop`, `quit` and `isready` are never blocked by a search. Reporting each iteration costs nothing in the node loop and gives tools the score they adjudicate on. Clearing the table before each `bench` position makes every line reproducible with `ucinewgame`, `position` and `go depth`, which localises a cross-platform difference to one position. The `Hash` maximum keeps a request far from the table's 1 TiB cap; a failed allocation would otherwise leave the table off. Checking the `Bench:` line against the real output on every build keeps the commit messages truthful (INV-I2) without a protected edit per task.

Rejected: a search thread with a platform-specific stack size; a clock check inside the search; a principal variation from the table or a PV array (deferred); ignoring `wtime` and `btime`; a `bench` that uses the `Hash` and `Evaluator` settings; timing on standard output; a protected `signature.txt` update in every task that changes the total.

Revisit when: clock management lands (row 19, M8b), the NNUE adds an evaluator option (M8), a full principal variation is added, search uses more than one thread, or the bench definition changes (positions, depth, table size, evaluator).

## D-022 Mate suite and symmetry oracles; bench signature recorded (2026-12-22)

Decision:

- `tests/oracle/mate_suite_test.cpp` (INV-S2, INV-S4): positions composed for this project. Expected distances and key moves come from hand analysis, cross-checked by an exhaustive mate prover in `tests/support/mate_prover.hpp` that uses only the board wrapper; it reruns on the suite under the local label `mate_proof`. Each case runs with the table off, on a new table, again on the same table, and, for mates in three or more, on a child position with the same table, under both evaluators. Stalemate cases cover a stalemate at the root, a stalemate trap beside a longer mate, and a position whose only move stalemates. The last runs at depths 2 and 3, not 1: at depth 1 the child is scored by quiescence, which does not detect stalemate (D-015), so the draw appears from depth 2. The planned mate in 5 was replaced by a third mate in 4 (`mate4_rook_cut`) to keep the suite within its sanitizer build time budget; the mate in 5 is kept in the local prover checks (`mate_proof`) only.
- Known survivor M2 (a mate scored one ply off in `negamax`): equivalent while the search has no extensions and stops at the first proven mate, because the deciding mate is always scored in quiescence. Rerun it when extensions are added or the mate stop rule changes.
- `tests/oracle/symmetry_test.cpp` (INV-S5): hand-written flipped pairs and flips along seeded random games, exact equality, for material and the HCE. The NNUE is added at M5.
- `bench/signature.txt` holds the `bench` total. Nothing compares it yet: the comparison of the `bench` output with this file in the CI job `bench-signature`, and the pull request check that every commit changing the file states `Bench: <value>`, come in a later change. Until then the job checks only the head commit's `Bench:` line against each build's output and that the three builds agree (D-021).
- The reference was recorded with the command and raw output in `bench/results/2026-12-22-bench-signature.txt`. A later update of the signature is recorded by its commit message and the CI log; a results file and a decisions entry are required only when the bench definition changes (positions, depth, table size, evaluator).

Rationale: published mate problems raise licence questions (see D-019); positions checked by hand and by an independent prover do not check the search against itself. A second run and a child run on the same table are what pass mate scores through store and probe at different plies. Three platform and compiler combinations show determinism (INV-S1) on every pull request.

Rejected: generating expected values with the engine's search; published problem collections; a decisions entry for every routine signature update.

Spec edit needed in a later change-controlled session: Section 12 to state that a routine update of `bench/signature.txt` is recorded by its commit message (INV-I2).

Revisit when: the NNUE becomes an evaluator (M5, symmetry; M8, bench), or the bench definition changes.

## D-023 SPRT tooling and the M2 gate protocol (2026-12-23)

Decision:

- fastchess is built from source at a pinned tag and commit. The lock file `sprt/fastchess.lock` holds the tag, commit and version line, plus the opening book's name, URL, archive and file SHA-256 and line count, the shuffle seed and the shuffled book's SHA-256. The book is `UHO_Lichess_4852_v1.epd` from `official-stockfish/books` (CC0 1.0). Neither the book nor PGNs are committed; their SHA-256 hashes are recorded. `run.sh` and `compliance.sh` refuse to run if the fastchess version differs, and `run.sh` also if the SHA-256 of the book or of its shuffled copy differs. The archive SHA-256 is recorded for the download and not checked by the scripts.
- Openings: the pinned book is shuffled once with a fixed seed and played in sequential order, so no opening repeats. The book check rejects duplicate positions (first four FEN fields) and a book with fewer lines than the maximum number of pairs, because fastchess wraps around a short book without a warning. A duplicate opening found in the games still aborts a run.
- `sprt/run.sh` builds the engine in `build-match/` from a tree that is clean apart from untracked files under `sprt/results/`. It checks that `engine bench` equals the `Bench:` line of the commit it was built from (`cmake/check_bench_commit.cmake`) and fails if that line is missing, so every commit the scripts run on carries a `Bench:` line. That extends D-021, which requires the line only on pull request heads and on commits that change the total. It runs `sprt/compliance.sh` (INV-I1). In run mode it also requires the commit to be an ancestor of the local `origin/main` (its SHA recorded, no fetch; or marked unmerged for per-change tests) and `ALLOW_PROTECTED=1` for writing `sprt/results/`. A canary of 4 pairs at fixed rounds with the SPRT off checks the engine log. Each run writes one results file: the header, the runner's output, and a footer recomputed from the PGN with an independent LLR. Aborted and inconclusive runs are kept. A watchdog stops fastchess when neither the PGN nor its output grows for 5 minutes, because fastchess has no bestmove timeout under a node limit. The `ALLOW_PROTECTED=1` checks inside scripts are a convention: the hooks do not see writes made by scripts, and a variable set on the command line passes them.
- M2 gate: HCE against material only, the same binary with `Evaluator=HCE` and `Evaluator=Material`. Fixed 25,000 nodes per move, no clock, `Hash` 16 MiB, one thread, concurrency 4, no adjudication, 300-move cap. SPRT [0, 10], logistic, alpha = beta = 0.05, pentanomial, decided by fastchess's built-in SPRT, with no minimum number of pairs: fastchess 1.8.3 has no native minimum option, and a post-hoc minimum is rejected below.
- The verdict is taken from the LLR and the bounds, not from fastchess's final message: when the last scheduled game finishes with the LLR inside the bounds, fastchess 1.8.3 prints "H1 was accepted".
- Independent LLR: `train/enginetools/llr.py` recomputes fastchess's logistic pentanomial LLR (Van den Bergh, Proposition 1.1; zero cells set to 1e-3; ITP root finding with tolerance 1e-3, derived from fastchess, MIT). Its test values were produced by fastchess's own `sprt.cpp` from the pinned build, linked into a small driver outside the repository that calls `SPRT(0.05, 0.05, 0, 10, "logistic").getLLR(stats, true)` and prints with `%.17g`. Agreement means equality to fastchess's printed precision and the same verdict.
- Claims: alpha and beta are the stated error rates. No Elo figure or interval is claimed for M2. The claim format of spec Section 9 is changed for M2: the Elo term is dropped, and machine, compiler and flags (spec 1.4), fastchess version, pentanomial counts, conditions and the results file are added. Spec 1.4's "uncertainty where one applies" is met by the stated error rates. The spec is not edited.
- Concurrency is the number 4. This machine has two core tiers, 5 and 10 cores (`sprt/results/2026-12-23-machine.txt`), so 4 is no more than "performance cores minus one" under any reading.
- The per-node cost of the two evaluators is measured in `bench/results/2026-12-23-b2-evaluator-nps.txt` by the method of benchmark B2 (spec Section 8). Measuring HCE against Material extends B2, which the spec words as "HCE and NNUE builds"; the NNUE does not exist yet. The driver `enginetools.b2` runs on the binary `run.sh` built at HEAD (checked by commit and SHA-256), alternates the evaluators over 20 runs, and checks each HCE node count against `engine bench`. It records the power source and refuses to record if `pmset -g batt` reports battery power before or after the runs. This entry is the Section 12 record for adding that file under `bench/`.
- M2 gate validity: the SPRT result stays valid for closing M2 only if `git diff <SPRT commit> <closing commit> -- src/` touches nothing but 07e's UCI error path; otherwise the SPRT is rerun as a new run on `main`.

Measured (commit d84f1f9, Apple M5 Pro, macOS 27.0, Apple clang 21.0.0, Release, AC power): median nps HCE 13,682,804 (IQR 75,891), Material 17,960,678 (IQR 104,064), ratio of medians HCE / Material 0.762 (`bench/results/2026-12-23-b2-evaluator-nps.txt`). From these medians, the HCE takes about 31% more time per node than material only. At fixed nodes this ratio does not affect the gate result: both engines search exactly 25,000 nodes per move whatever their speed. Material's speed advantage must be remembered for any time-control gate, where it buys Material more nodes per move. Each position's time is the engine's whole-millisecond figure, and some positions report 0 ms, so the nps values are overstated by about 1 to 2%; the effect on the ratio is under about 1%.

Commit d84f1f9 is the PR 08 branch commit at which the B2, compliance, machine and determinism files were produced; pull requests are squash-merged, so it is not an ancestor of `main`. The merge commit changes nothing under `src/` relative to it, and the binary is identified by its SHA-256 376024215519ca92730a773dee86f63f2761b6981c64e1c2f8468db7d8ab6c2e in every file.

Result (M2 gate, 2026-12-23): SPRT [0, 10] logistic, alpha = beta = 0.05, pentanomial, accepted H1 at LLR = 2.95 (bounds -2.9444, 2.9444) after 208 games, 104 pairs. Pentanomial counts (LL, LD, WL, DD, WD, WW) 0, 0, 10, 0, 8, 86; 190 wins, 8 draws, 10 losses for the HCE; all 208 games ended normally, with no cap hits and no duplicate openings. Engine commit f9db903, binary SHA-256 376024215519ca92730a773dee86f63f2761b6981c64e1c2f8468db7d8ab6c2e; Apple M5 Pro, macOS 27.0; Apple clang 21.0.0; `-DCMAKE_BUILD_TYPE=Release -DNNUE_WERROR=ON -DNNUE_BUILD_TESTS=OFF`; fastchess v1.8.3-alpha d7b47e8; book `UHO_Lichess_4852_v1.epd`, shuffle seed 20261223. Header, command, runner output and footer: `sprt/results/2026-12-23-m2-hce-vs-material.txt`. The verdict is taken from the LLR and the bounds. The independent LLR is 2.950105 from fastchess's final counts and from the PGN recount (footer of the results file, written by `sprt/run.sh`; cross-checked in `sprt/results/2026-12-23-m2-hce-vs-material-llr-check.txt`). The run stopped after 104 pairs; no minimum number of pairs is set (above). No Elo figure is claimed.

Rationale: at fixed nodes, games are deterministic, so load and scheduling do not reach the result: two runs at concurrency 4 and one at concurrency 1 gave identical movetext for all 40 games (`sprt/results/2026-12-23-determinism.txt`). Comparing with the commit's `Bench:` line follows D-021: `bench/signature.txt` is updated in batches and can lag the code. Battery power is refused for B2 because macOS may lower clocks on battery, which moves nps but not node counts.

Rejected: a time control for M2; score adjudication with a material-only engine; comparing with `bench/signature.txt`; a magnitude run for M2; a custom stop rule or a post-hoc minimum number of pairs (games are deterministic and a restart reuses the seed, so an early stop would recur); fastchess's random opening order (a pre-shuffled book played in order cannot repeat an opening, and needs no check that sampling avoids repeats).

Later gates: Test B (M8) needs a time control and inherits its risks (load, core tiers, sleep, clock rule, forfeits, and the evaluators' different per-node costs). It is planned with task 18.

Revisit when: a time-control test is planned, the book or fastchess pin changes, or the engine gains threads.

## D-024 Sanitizer builds compile at -O1 (2026-12-23)

Decision: when `NNUE_SANITIZE` is on, a Debug build compiles with `-O1` instead of the Debug default of no optimization. Assertions stay on, because Debug does not define `NDEBUG`. A Release sanitizer build keeps its own optimization level. The CI job `linux-clang-asan-ubsan` and a local `build-asan` pick this up from `CMakeLists.txt`, so both build the same way. No test, timeout or budget changes.

Rationale: in the sanitizer job, the searches of `UciLoop.HashResizesTheTable` ran within reach of its per-wait backstop (`kBackstop`), the mate suite case `mate4_smothered_black` alone took about as long as the whole suite's local time budget (D-022; not enforced in CI), and the times of both varied widely between runs. Measurements on the local machine showed that both tests are CPU-bound: their wall time equals their CPU time, and neither waits or sleeps. The time goes to search at no optimization, where small accessor functions are not inlined and small copies go through the address sanitizer's `memcpy` interceptor. The same sanitizer build at `-O1` ran these tests and the whole `fast` and `oracle` label set many times faster on the local machine, passed the same tests, and still reported a heap buffer overflow, a use after free and a signed integer overflow in a separate check. The variance in CI affected every test, wait-free single-threaded tests included, which points to the runners (not confirmed: the job logs do not record the CPU model); it is not addressed here. Clang's AddressSanitizer documentation says: "To get a reasonable performance add -O1 or higher." The measurements were made locally and are not stored in the repository, so no figure is claimed here.

Cost: optimization can remove code whose result is unused, together with any undefined behavior in it, so `-O1` can hide some undefined behavior that a `-O0` build would execute and report. Stepping through a sanitizer build in a debugger is also less direct. Only clang is used for the sanitizer build (CI and locally); GCC at `-O1` enables flow-based warnings that `-O0` does not, so a GCC sanitizer build with `NNUE_WERROR=ON` is untested.

Rejected: making the tests cheaper (in `HashResizesTheTable`'s position, the table size changes node counts only from depth 6, and the mate suite is an oracle whose coverage would shrink); raising `kBackstop` or the mate suite budget (treats the symptom and keeps the slow build); setting `-O1` only in the CI workflow (the local and CI sanitizer builds would differ).

Revisit when: a sanitizer report is suspected to depend on the optimization level, or a test needs a `-O0` sanitizer run to reproduce a failure.

## D-025 Bench signature check against `bench/signature.txt` (2026-12-23)

Decision:

- `cmake/check_bench_signature.cmake` compares the `bench` total with `bench/signature.txt`. It takes the file (`SIGNATURE`) and exactly one of `ENGINE` (runs `ENGINE bench`) or `BENCH_OUTPUT` (a saved standard output). It fails if the file is missing or badly formatted, if the engine exits non-zero, if the output does not end with `Nodes searched: <total>`, or if the totals differ.
- File format (`cmake/bench_signature_format.cmake`): the total as digits on one line, with or without a final newline. Spaces, a second line and CRLF endings are rejected, not trimmed. CMake's `file(READ)` and `execute_process` both turn `\r\n` into `\n`, so a carriage return is detected from the raw bytes (a hex read of the file, or the blob size reported by `git cat-file -s`).
- `cmake/check_signature_commits.cmake` checks every non-merge commit in `merge-base(BASE, HEAD)..HEAD` that changes `bench/signature.txt` (`git rev-list --no-merges --full-history`). The commit must leave the file in the format above, and its message must state exactly one value on lines `Bench: <digits>`, equal to the file. Deleting the file fails. Merge commits are skipped as a defensive measure: under rebase-only updates and "Rebase and merge" (below), a range should hold none, and if one appears (a merge in the middle of a branch, or a merge method the setting should forbid), its changes come from commits checked in their own right and git or GitHub writes its message. The script fails when `BASE` or `HEAD` is empty or does not resolve, or when the range holds no commit, so a wrong expression in the workflow or a shallow checkout cannot pass silently. Because `execute_process` drops the carriage return, a `Bench:` line with a CRLF ending counts as stated.
- CI, job `bench-signature`, every event and blocking: each of the three builds compares its uploaded `bench` output with `bench/signature.txt`. The GCC entry runs the commit check, on pull requests over the PR's range and on pushes to `main` over the commits the push added (`github.event.before..github.sha`). The bench output is uploaded before any check runs, and `bench-agreement` runs even when a check failed, so the cross-platform comparison (INV-S1) is still reported.
- Local: the ctest `bench_signature` (label `signature`, not selected by CI's `fast|oracle`) runs the comparison on the build's own engine. Two `fast` ctests, `check_bench_signature_negative` and `check_signature_commits_negative`, assert that both scripts fail on wrong input. The second builds a temporary git repository under the build directory. It ignores the user's and the system's git config, unsets `GIT_DIR` and related variables, runs every git call in the temporary repository, and fails if the project repository's HEAD changed.
- Every pull request that changes the bench total also updates `bench/signature.txt` (a protected path, so an `ALLOW_PROTECTED=1` session) before it merges. Branches must be up to date with `main` before merging (a repository setting), so two pull requests that each change the total cannot both merge on checks run against an older `main`.
- A branch is brought up to date by rebase only: "Update with rebase" in the "Update branch" dropdown, or a local rebase. Updating by merge makes the pull request's head a merge commit whose message has no `Bench:` line, and the head commit check (D-021) fails on it; that check does not skip merge heads.
- Only "Rebase and merge" is allowed (a repository setting): no squash merges and no merge commits. Each commit of a pull request reaches `main` with its own message, so the push-time commit check sees the commits that changed the file under the messages that were reviewed.
- The header comment of `tests/oracle/mate_suite_test.cpp` is corrected in a follow-up change limited to that comment; no test logic, inputs or expected values change.

Supersedes: D-021's batch update of `signature.txt` ("brought up to date in one batch ... not as a gate per task"), its rejection of "a protected `signature.txt` update in every task that changes the total", and its "Pushes to `main` skip the message check, so any merge method is allowed"; D-022's "Nothing compares it yet"; D-023's "`bench/signature.txt` is updated in batches and can lag the code", and its "pull requests are squash-merged" as the practice from here on (it stays true of the commits it describes). The comparison in `sprt/run.sh` with the commit's `Bench:` line (D-023) is unchanged.

Rationale: INV-I2 names the CI job `bench-signature` as its enforcement. A comparison that does not block would leave the invariant unenforced between gates, and a file that may lag the code means `main` can never be checked against it. Requiring the update in the pull request that changes the total keeps `main` equal to the file at all times, at the cost of one protected line per such pull request. Total-changing tasks usually record an SPRT under `sprt/results/`, which needs a protected session anyway. Committed negative tests keep the proof that each check can fail, so an edit that makes a check always pass is caught.

Rejected: reporting the comparison on pull requests and blocking only on `main` (a red `main` after every behaviour change); reporting only and enforcing at gates (INV-I2's enforcement would no longer be the CI job); trimming whitespace in the file; checking merge commits' messages; letting the head commit check skip a merge head (a rebase keeps every commit's own message, so nothing needs skipping).

Spec note: spec Section 12 still asks for a decisions entry for every change under `bench/`. The clarification for routine signature updates (pending since D-022) is made in a follow-up change-controlled session.

Revisit when: the bench definition changes, a merge queue is introduced, or the protected-path rules change.

## D-026 Follow-up to D-025: spec Section 12, bench README, mate suite header (2026-12-23)

Decision:

- `docs/spec.md` Section 12: a routine update of the value in `bench/signature.txt`, with the bench definition (positions, depth, table size, evaluator) unchanged, is recorded by its commit message stating the new value (INV-I2) and checked by the CI job `bench-signature`, with no decisions entry. A change to the bench definition still needs one. This is the clarification D-022 left pending and D-025's spec note deferred, and it matches INV-I2's "Enforced by" line.
- `bench/README.md`: one sentence on the CI comparison and the update procedure (the update is made in the pull request that changes the total, in an `ALLOW_PROTECTED=1` session, with a `Bench:` line; branches are updated by rebase).
- `tests/oracle/mate_suite_test.cpp`: only the header comment changes, so that it points at committed sources (the prover and the local label `mate_proof`) instead of notes that are not committed; no test logic, inputs or expected values change.
- D-023's sentence that `bench/signature.txt` "is updated in batches and can lag the code" stays superseded by D-025.

Rationale: Section 12 read literally asked for a decisions entry on every signature update, which D-022 rejected and which D-025's per-pull-request update would make routine. The commit message and the blocking CI comparison already record and check each update.

Rejected: editing D-025 in place (the log is append-only, and Section 12 needs an entry for the spec edit itself); no entry for the comment-only change to `tests/oracle/` (Section 12 makes no exception for comments).

Revisit when: the bench definition changes or the change control rules change.

## D-027 An invalid `go` writes `bestmove 0000` (2026-12-23)

Decision:

- A `go` whose arguments cannot be parsed (a numeric keyword without a value, or with a value that is not a whole number or does not fit in 64 bits) writes `info string error: ...` and then `bestmove 0000` at once. Nothing is searched, no timer starts, and neither the table nor the position changes.
- This holds also when the line contains `infinite`. It narrows D-021's "In infinite mode ... `bestmove` follows `stop` only" for an invalid `go`: no search runs, so there is nothing for a `stop` to end.
- `bestmove` is written after the search counts as over, as for a valid `go` (D-021, Ordering).
- A `go` received during a search is queued and runs after that search; each `go` writes its own `bestmove`. A `stop` sent before a queued `go` starts covers it too (D-021), so that `go` returns at once with a legal move; it writes `0000` if it is invalid, or, after `info depth 0 ...`, if the position has no legal move.
- Unknown tokens are unchanged: ignored with `info string ignored: ...`, and the rest of the line is used. On a line that fails to parse they are not reported: the error is the only `info string` line, so `go foo depth x` writes no `info string ignored: foo`.

Rationale: the UCI protocol text says "for every `go` command a `bestmove` command is needed", and a GUI that waits for it would otherwise hang. `0000` states that no move was searched, which is true: with unknown limits there is no search to run. A legal move from the move generator would look like a searched move.

Rejected: writing the first legal move (it would look like a searched move); a search with a node limit of 1 (it reads and writes the table, so the next search could differ, and its move depends on the table); treating a bad value as an ignored token (`go depth x` would become infinite and still wait for `stop`); waiting for `stop` when the line contains `infinite`.

Not changed: a `go` that has no limit that applies, for example `go mate 3`, `go searchmoves e2e4` or a line with only unknown tokens, is infinite (D-021) and writes `bestmove` only after `stop`.

Revisit when: `mate`, `searchmoves` or `ponder` is supported, or the handling of a `go` without a limit changes.

## D-028 SPRT tooling follow-ups: build checks, no overwrites, footer and header evidence (2026-12-23)

Decision:

- `sprt/compliance.sh --record` refuses unless the tracked tree is clean (`git status --porcelain --untracked-files=no` is empty; `build-match/` is untracked), `build-match/BUILD_INFO` exists, its commit is HEAD, and the SHA-256 of `build-match/engine` equals its `binary_sha256`. These checks come before the `FASTCHESS` check. Without `--record` nothing changes, so `run.sh` check 9 behaves as before. A test drives the refusals in a temporary repository without fastchess.
- No record overwrites a stored file. `compliance.sh`, `run.sh --determinism-compare`, `enginetools.machine`, `enginetools.b2` and the footer's recheck write `YYYY-MM-DD-<name>.txt`, or `<name>-2.txt`, `<name>-3.txt`, ... when the name is taken, as run mode already did for results files, with exclusive creation.
- `enginetools.b2.main()` is tested with the build check, `engine bench` (moved unchanged into `bench_positions`), the shell commands and the runs replaced, and the output directory redirected to a temporary directory. The tests fail if either battery refusal is removed, if the after-run refusal moves below the write, or if the `ALLOW_PROTECTED=1` check is removed.
- The determinism file opens with date, the `--determinism-compare ... --record` command, machine, compiler and configure line (spec 1.4), and each run lists the same fields from its `run-info.txt`, which `run.sh` now writes. `--record` refuses when a run lacks a field or the runs differ in binary SHA-256, compiler or configure line.
- Results footer:
  - Games running when fastchess stops are never written to the PGN: fastchess 1.8.3 writes a game, and prints its `Finished game` line, only when the game was not interrupted and no stop is set. The footer lists the games the runner output shows as started and not finished, with game id and round (game 2R - 1 of round R has engine 1 as White), separately from complete games whose pair is incomplete. A fixed-rounds run (canary, determinism) with such a game is aborted.
  - The number of `Finished game` lines must equal the games in the PGN, apart from a game stopped with no recover option (below); otherwise the run is aborted.
  - Time forfeits, illegal moves, abandoned games and unterminated games each get a line, zero included, followed by each such game by number. fastchess 1.8.3 has no crash termination: a failed command to the engine or a process error (a crashed engine among them) is recorded as a disconnect (`Match::setEngineCrashStatus`), or as an interrupt when a stop is already set, and an `isready` timeout is a separate termination, a stall; the PGN writes both disconnects and stalls as `abandoned`. The `Crashed: N` lines fastchess prints at exit are a per-player count, raised for the losing player of each disconnect or stall game that reaches its tracker. Without the recover option (off by default, turned on only by `-recover` or `-quick`), every disconnect or stall game returns before the tracker, the game that stops the tournament and any game after the stop alike; `run.sh` passes neither option, so under its settings these lines are always 0. Neither is a separate crash count, so the footer prints none. Any abandoned game in the PGN aborts the run, since games cut by the stop never reach the PGN; so does a game named in fastchess's "stalled / disconnected and no recover option set" line, which gets a `Finished game` line but is not written to the PGN.
  - From the engine log: each engine's `uci` option lines, the options fastchess sent with their counts, and the number of `Threads` options sent. A log with no engine traffic, fewer than two engines, no option replies or no `setoption` for an engine aborts the run.
  - `enginetools.footer --record DEST --original FILE` writes a recheck of a stored run with the current footer, after checking that the run's PGN and engine log hash to the values in `FILE`'s footer. It refuses, writing nothing, when the hashes differ or the option evidence is missing.
- Results header: the engine's `uci` option lines and whether it offers a `Threads` option, both from one parsed reply to `uci` after the build (check 7); a binary that lists no options stops the run. The `Bench:` and untracked-results lines no longer end in a space, and the compliance line no longer repeats "fastchess" before the version line.

Thread count: the header and footer show that the engine offers no `Threads` option and that fastchess sent none, so a thread count was never set. That the search itself runs on one thread comes from D-021 (the search runs on the main thread; the reader and timer threads do not search), not from these lines.

Not changed: `sprt/results/2026-12-23-m2-hce-vs-material.txt` and every other stored file stay as written. The determinism file is regenerated, and a recheck of the M2 gate run is stored, in a separate change recorded at a commit on `main`. No file under `src/` or `bench/` changes, and the bench total is unchanged, so D-023's M2 gate validity condition is unaffected.

Rationale: a compliance record names HEAD, so it must come from HEAD's build and tracked files. Every record file is named by date only, so a second record on the same day replaced committed raw output, which is never edited after the fact. A refusal that no test exercises can be deleted unnoticed. The footer read only the PGN, so games cut by the stop and the kinds of termination that did not occur were invisible, and "one thread" rested on the config and the source rather than on a stored file.

Rejected: checking the build in `compliance.sh` without `--record` (`run.sh` calls it right after its own build); treating untracked files as dirty for compliance (`build-match/` is untracked); a separate crash count (fastchess has no crash termination, and its `Crashed: N` lines count disconnects and stalls per losing player, and are always 0 without the recover option); putting the options sent in the header (the log exists only after play); editing the stored M2 results file.

Revisit when: the fastchess pin changes (output formats, PGN writing at a stop), the engine gains a `Threads` option, or a time-control test is planned.

## D-029 M2 closed (2026-12-23)

Decision: milestone M2 closes at commit 6685a96 on `main`. Each item of the spec Section 7 gate, with its evidence:

- INV-S1: the CI jobs `bench-signature` and `bench-agreement` on the closing pull request (three CI builds on two OSes). For the gate configuration, 40 of 40 games were identical over three runs (concurrency 4, 4 and 1) in each determinism file: `sprt/results/2026-12-23-determinism.txt` covers the gate binary (same SHA-256; it was recorded at d84f1f9, which is not an ancestor of `main`, and D-023 ties it to the gate binary by SHA-256 376024215519ca92730a773dee86f63f2761b6981c64e1c2f8468db7d8ab6c2e), and `sprt/results/2026-12-23-determinism-2.txt` covers the binary built at 0f4a11c, after 07e; the second does not cover the gate binary.
- INV-S2 and INV-S4: `tests/oracle/mate_suite_test.cpp` (label `oracle`) in Release and in the sanitizer build, locally and in CI, and the prover checks (label `mate_proof`) locally.
- INV-S3: `tests/unit/search_legal_test.cpp`. INV-S5: `tests/oracle/symmetry_test.cpp`, for the HCE and the material evaluation.
- INV-I1: `sprt/results/2026-12-23-compliance-2.txt`, recorded at 6685a96 by `sprt/compliance.sh --record`.
- INV-I2: the CI job `bench-signature` and the local ctest `bench_signature`.
- Full sizes (spec Section 5): the perft oracle at full depths (label `perft_full`) and the mate prover (label `mate_proof`), run locally at 6685a96; commands and output in `bench/results/2026-12-23-m2-gate.txt`.
- Mutations: MUT-10 and MUT-11, the Section 6 rows that name M2 files, MUT-11 also at the root only, and the survivor of D-022, with results in `bench/results/2026-12-23-m2-gate.txt` and in the closing pull request. MUT-10, MUT-11 and MUT-11 at the root were killed; the D-022 survivor survived again. MUT-10 does not compile with warnings as errors (it leaves a parameter unused), so the mutation builds used `NNUE_WERROR=OFF`, as the task 07 runner did. This entry is the Section 12 record for adding that file under `bench/`.
- SPRT: the result recorded in D-023 (`sprt/results/2026-12-23-m2-hce-vs-material.txt`, engine commit f9db903). It stays valid under D-023's M2 gate validity rule: `git diff f9db903 6685a96 -- src/` is one hunk in the `ParseError` branch of `UciEngine::go` in `src/uci/uci.cpp` (07e, D-027), which adds a comment and writes `bestmove 0000` before returning. That branch runs only for a `go` that fails to parse. fastchess was configured with `nodes=25000` (the fastchess command in the results header), and the search commands in the gate run's engine log are counted in `sprt/results/2026-12-23-m2-gate-go-commands.txt`; `go nodes 25000` parses, so the games do not reach the branch. No build input for the Release match build changed outside `src/`: the `CMakeLists.txt` change of D-024 applies only to Debug sanitizer builds, and the configure line and compiler in the header of the SPRT results file `sprt/results/2026-12-23-m2-hce-vs-material.txt` are the same as in the header of `sprt/results/2026-12-23-determinism-2.txt` (the mutation and oracle file `bench/results/2026-12-23-m2-gate.txt` uses another build and is not part of this comparison). The binary differs from the gate binary, since a source file changed.
- The gate run's footer was rechecked with the footer of D-028 in `sprt/results/2026-12-23-m2-hce-vs-material-recheck.txt`. Its header names 0f4a11c, the commit of the tool that ran the check, not f9db903; the run is identified by its run directory and by PGN and engine log SHA-256 equal to the original footer's.
- `docs/spec.md` Section 7: the M2 deliverable reads "HCE (piece-square tables with tapering, see D-019, D-020)" and the M3b deliverable gains "the small term set of D-002 (passed, isolated and doubled pawns, king shelter, mobility, bishop pair)", the edits D-020 left pending.

Claims: as D-023. The SPRT accepted H1 at the stated error rates, alpha = beta = 0.05, for the HCE against material only at fixed nodes, under the conditions in the results file. No Elo figure or interval is claimed, and nothing is claimed for a time control, for other engines, or for the NNUE. "One thread" rests on D-021 and on D-028's evidence that the engine offers no `Threads` option and fastchess sent none.

Rationale: closing against 6685a96, a commit on `main`, keeps the commit of the new compliance record an ancestor of `main`; "Rebase and merge" (D-025) gives a pull request's commits new SHAs, so a record made at a branch commit would name a commit outside `main`. The commits of the closing pull request change no build input of the engine.

Not changed: every stored file under `sprt/results/` stays as written.

Revisit when: a later gate reuses any M2 result, or the validity rule is applied again.

## D-030 Datagen openings: random plies with a balance check, no book (2026-12-24)

Decision: supersedes the opening rule of D-006. A selfplay game for training data starts from the start position with R uniformly random legal plies. The position reached is searched at the label budget; if the absolute score exceeds a bound B, the search completed no iteration (its score of 0 then says nothing about the balance), or a random ply ended the game, the opening is drawn again from the same game's random stream, up to a fixed number of attempts, after which the game is skipped and logged. No opening book is read, by the engine or by any driver. Every random ply is dropped from the data by the early-ply rule, whose bound must be at least R. The other parameters of D-006 stand.

R, B and the number of attempts have no chosen value yet. They are set from the datagen pilot, which reports the score distribution after the random plies, and are fixed in the pilot's decisions entry. Values in tests are test values only.

What the random plies rest on, so that a run replays exactly on every platform:

- The generator and the range mapping are written in the repository (`src/datagen/rng.hpp`): splitmix64, and Lemire's multiply-shift with rejection for a uniform integer below n. `std::uniform_int_distribution` and `std::shuffle` are not used, because the standard leaves their algorithms open and libc++ and libstdc++ differ. Known outputs, computed by a separate implementation, are pinned in `tests/unit/datagen_rng_test.cpp`.
- Game g of a run takes the seed splitmix64(run seed + g * 0x9E3779B97F4A7C15), the (g + 1)-th output of splitmix64 from the run seed. A game then depends on the run seed, its index, the parameters and the binary, and not on thread count or on other games.
- The transposition table is cleared before every search of a game, the balance search included. A label is then a function of the game's moves and the search limits, and the balance search of an accepted opening is exactly the search its position would get, so it is used as that position's label.
- Before every move the game ends, in this order, on checkmate, stalemate, halfmove clock 100, threefold repetition, insufficient material, win adjudication (D-006, only when enforced), and the hard move cap, which drops the game whole. The cap is below 255 full moves, so at most 254, and every stored fullmove number fits the record's byte. With adjudication not enforced, the game records where the rule would first have ended it and plays on, so that the rule's error rate can be measured.
- A fast test pins a hash of four games at 200 nodes per move (`tests/unit/datagen_game_test.cpp`) and runs in all three CI builds. Like the bench signature, it changes with any change to search or evaluation, and the pull request making that change updates it.

Rationale: a book would have to be chosen and pinned. The only pinned book is the SPRT book (D-023), the opening set of the SPRT tests, those at M8 included, so games started from its lines would put the evaluation's own test positions inside the training distribution. Random plies with a balance check need no external file. Spec Section 1.2 excludes opening books inside the engine, and spec Section 2 asks only for randomized openings, which this is. The balance check discards openings in which one side is already clearly ahead, whose games would mostly teach the consequences of a random blunder.

Rejected: a second book chosen only for data generation (it would still have to be chosen, pinned and checked for overlap with the SPRT book); random plies without a balance check (lopsided games from blundered openings); reading a book in the Python driver (an external file with the same pinning problem).

Revisit when: the pilot reports the opening score distribution and the duplicate rate within a shard, or the SPRT book changes.

## D-031 Datagen writer: stop flag, reorder buffer, journal order (2026-12-24)

Decision: a data generation run (`engine datagen`, `src/datagen/run.{hpp,cpp}` and `src/datagen/writer.{hpp,cpp}`) is built on three rules, so that its output bytes depend only on the run file (D-030) and not on threads, signals or crashes.

- Stop flag. One `std::atomic<bool>`, written only by the SIGINT and SIGTERM handler, which does nothing but an atomic exchange, and `_exit(130)` on a second signal. Workers read it before they take the next game index and never inside a game; the writer does not read it. It is never passed as `SearchLimits::stop`, and the run functions take it by const reference. After a stop the games already started finish and are written, the journal is written, and the process exits 0. Stops that come from inside the run (free space below the floor, a failing worker) use a separate halt state under the run's mutex, so the flag keeps a single writer.
- Reorder buffer. Worker threads, each with its own transposition table, take game indices in increasing order and put finished games in a buffer keyed by index; one writer thread takes only the next index. A worker takes a new game only while it is fewer than `window_per_thread` times the thread count games ahead of the writer, which bounds the buffer behind one long game. The default is 16 games per thread, a chosen value, not a measured one. Neither the thread count nor the window is written to `run.json`, since neither changes the output, so a run can be resumed with another thread count.
- Journal order. A checkpoint writes the buffered records to the shard, syncs the shard (`F_FULLFSYNC` where available, since `fsync` on macOS does not flush the drive's cache), and only then replaces the journal atomically (temporary file, sync, rename, directory sync). The journal therefore never names bytes that are not durable. A resume truncates the shard to the journal's length, removes shard files after the journal's shard, and refuses if the current shard is shorter than recorded or a finished shard's length differs. A new shard's directory entry is synced before a journal names it.

How the tests pin these (`tests/unit/datagen_writer_test.cpp`, `tests/unit/datagen_run_test.cpp`):

- `DatagenRun.ThreadCountDoesNotChangeTheBytes`: the shards, journal and run file are byte-identical at one, three and four threads, with the default window and with a window of one. With the reorder buffer replaced by "write the lowest finished game", the test fails.
- `DatagenRun.StopThenResumeGivesTheSameBytes` and `GracefulStopDuringRunningGamesGivesTheSameBytes`: a stop followed by a resume gives the bytes of the uninterrupted run. The second sets the flag only after the other workers have taken their games, so the stop always arrives while games run, which is the case where a stop that reached the search would act.
- `DatagenShardWriter.CheckpointWritesThenSyncsThenReplacesTheJournal`: the writer reports each step from inside the function that performs it, and the test requires data written, data synced, journal replaced, for a checkpoint and for a rollover. The order is checked directly because a crash simulated by an exception cannot show a missing or late sync: written bytes stay visible to the process. With the journal moved before the sync, the sync removed, or the journal moved before the write, the test fails.
- `DatagenShardWriter.CrashBetweenDataAndJournal` and `DatagenRun.CrashThenResumeGivesTheSameBytes`: an exception between the data sync and the journal, then a resume, gives the uninterrupted bytes.
- ThreadSanitizer is not configured in CI. The thread-count test was run once locally in a ThreadSanitizer build, with no report.

Not done by the engine: it does not hash its own binary (no SHA-256 code enters C++ before the net loader needs it, INV-T2). `run.json` records the build as the `BUILD_INFO` file states it, and a resume with different build fields is refused; the driver that starts the engine must check the binary against `BUILD_INFO`.

Rationale: an interrupted search keeps the result of its last completed iteration (D-015), so a stop that reached the search would make a label depend on when the signal came. Writing games in index order makes the output a function of the run file alone. Data before journal makes every crash point safe: the games written after the last journal are played again, and each depends only on its index (D-030).

Rejected: passing the stop flag to the search (labels would depend on signal timing); one flag per worker (more state with nothing gained, since workers only read it); writing games in the order they finish (output would depend on scheduling); one process per worker with merged outputs (a merge step and more files, for the same determinism); syncing the journal before the data (a power loss could leave a journal naming bytes that never reached the disk).

Revisit when: the pilot measures throughput at several thread counts, or the search gains a stop condition of its own.

## D-032 Datagen: depth-1 fallback when a search completes no iteration (2026-12-24)

Decision: when the search of a game position at the run's limits (D-030) completes no iteration, the move played comes from a second search of the same position on a cleared table at depth 1 with no node limit (`search_label`, `src/datagen/game.cpp`). Only the move changes. The ply's label stays the search at the run's limits: its score, depth 0, node count and filter verdict, so the record is still dropped (a label without depth is never kept, INV-D3 and D-030), every stored label remains a search at the run's limits, and the engine sample check stays exact. The win adjudicator still receives the label's score, so adjudication depends only on searches at the run's limits. The balance search of the opening is unchanged: an opening whose search completes no iteration is drawn again (D-030).

Evidence: selfplay games at 5,000 nodes per move contained searches that completed no iteration; the UCI output of those searches is quoted in the pull request that adds this entry, and the pilot reports how often the fallback runs. Quiescence searches every capture, and every evasion in check, with no pruning, so depth 1 with a full window can exceed the budget where many pieces are attacked. A search with no completed iteration returns the first legal move generated (D-015), and the game went on with it, in one game a king move where depth 1 plays a queen check. That move no search chose then decides the result written into every record of the game. `tests/unit/datagen_game_test.cpp` keeps that position (`FallbackSearchesDepthOneWhenTheBudgetCompletesNone`) and asserts that at 5,000 nodes no iteration completes, that depth 1 alone needs more than 5,000 nodes, and that the move played is the depth-1 move, not the first legal move.

No node bound on the fallback: depth 1 is a finite tree (one ply of moves, then quiescence lines that end when captures and evasions run out, or at `kMaxPly`), so the search ends, while a node cap would bring back the same case at a higher threshold and need a second rule for it. The cost is counted instead. The journal (now `datagen journal 2`) records `fallbacks`, the number of fallback searches over every game played, and `fallback_max_nodes`, the largest node count of one, merged as a maximum. The replay text gives each ply's fallback node count.

The datagen golden hash (D-030, four games at 200 nodes per move) changes, both because the ply description now includes the fallback node count and because at that budget the games contain fallbacks.

Rejected: dropping every game with a search that completed no iteration (loses games, and the rate is not known yet); a higher node budget alone (it moves the threshold without removing it); pruning in quiescence (a search change, with its own SPRT, outside data generation); a node cap on the fallback (see above).

Revisit when: the pilot reports the fallback count and the largest fallback node count, or quiescence gains pruning.

## D-033 Datagen pilot: table size, checks and tools (2026-12-25)

Decision: data generation runs with a 1 MiB table (`--hash 1`), cleared before every search as before (D-030). The pilot's tools stay: `train/enginetools/datapilot.py` rebuilds the statistics the run does not write (opening balance, completed depth, game length, depth-1 fallbacks, and offline audits of win and draw adjudication rules) from the replay texts, the journal and the checker output, and `datacheck.py --save-replays <dir>` writes one replay text per game for it. `datacheck.py` samples a run without a node limit (`--nodes` at the u64 maximum, as a fixed-depth run uses) with `go depth` alone, since UCI `go` reads `nodes` as a signed 64-bit value; the search is the same, as the default node limit is that maximum.

What the pilot measures: label depth, generation cost, reproducibility, resume, and the filter and adjudication statistics. It does not measure label quality, so it cannot show that one node budget gives better training data than another; that needs training runs.

Evidence, with commands and raw output in `bench/results/2026-12-24-datagen-pilot.txt` and `bench/results/2026-12-25-b4-datagen.txt`, every run at commit 0d37b39 with one engine binary; the second check of the fixed-depth run and the driver refusals ran at f97059c, which changes only `train/` (the binary rebuilt there has the same SHA-256):

- Table size: at 5,000 nodes (1,000 games), 10,000 nodes (1,000 games) and fixed depth 3 (1,000 games), the 16 MiB and 1 MiB tables gave byte-identical shards and journals. The size changes no record in these runs.
- Reproducibility: 200 games at 4 threads, 1 thread and 4 threads again gave identical shard, journal and run file SHA-256; so did a run whose engine was killed (SIGKILL) and one stopped with SIGINT, each resumed.
- Checks: all three 1,000-game runs pass the engine checker, the cross-language decode, the replay of every game and 1,000 engine samples each. Their manifests are in `data-manifests/pilot-*.txt`, with the run files next to them.
- B4: the 5,000-node budget at 4 threads, 10 runs of the same 1,000 games, all with the same shard SHA-256; the file gives the median and interquartile range of positions searched and records kept per hour, and a projection at several dataset sizes is in the pilot file. It holds for that budget only and is redone if the long run uses another. The projections are estimates from one machine (the Apple M5 Pro in the file headers) at 4 threads, without adjudication; another machine, thread count or rule changes them.
- Move cap: no game of the three 1,000-game runs reached full move 254, so the cap dropped none.
- Depth-1 fallback (D-032): the pilot file gives the count, the games that contain one, the node-count quantiles and the node sum per configuration. The exact share of all searched nodes is not computed: the journal records the fallback count and the largest fallback, the replay texts each fallback's nodes, and neither the label searches' node counts.
- Fixed depth: the depth chosen for the fixed-depth configuration (3) is the one most searched plies completed at 5,000 nodes in a 20-game slice, written down before the 1,000-game runs.

Not tested: the driver's refusal on battery power (the pilot ran on AC power throughout), and a resume after a SIGKILL that lands after the final checkpoint and before the run reports completion (the one SIGKILL that landed there was not resumed; the run was drawn again).

Candidate draw adjudication rule, audited offline only: from full move M on, the last N searched plies all scored within D centipawns of 0 from White, the rule match runners use. The engine has no draw rule; adopting one is a code change in `src/datagen/game.cpp` with its own tests.

Open, for later entries: the node budget of the long run, whether to enforce win adjudication and with which score and length, whether to add the draw rule, the balance bound (left open at 32,000 in the pilot so every opening score was seen), the dataset size, and the other parameters the pilot ran with: 8 random plies, records from ply 8 on, a journal every 100 games or 60 s, a disk floor of 10,240 MB, and the check sizes of a long run (the pilot replayed every game and sampled 1,000 records per run). The pilot's audit lines give each rule's fires and errors for these choices.

Rejected: keeping 16 MiB (the same records; in one run of each configuration the 16 MiB run took longer, which is a single observation, not a B4 measurement).

Revisit when: a run at another budget or depth shows records that differ with the table size, or the search gains state that outlives one search.

## D-034 Long-run datagen parameters: three shards to compare, win adjudication, balance bound, held-out set (2026-12-28)

Status: D-036 defines the record sets of the three held-out metrics named here (primary loss, score loss, full-set loss). The rest stands.

This entry settles the points D-033 left open, except the node budget and size of the long run. The pilot figures below come from 1,000 games per configuration with one seed (20261224), without adjudication and at balance bound 32,000; variation between seeds is not measured. Raw output and commands: `bench/results/2026-12-24-datagen-pilot.txt` (pilot) and `bench/results/2026-12-25-datagen-params.txt` (bound counts, checker timing, estimates, held-out set provenance).

Decision, budgets: the first shards are three of 10M records (D-006), one per configuration: 5,000 nodes (N5), 10,000 nodes (N10) and fixed depth 3 (D3). They are compared by training, first by validation loss on one common held-out set. The two nets with the lowest primary loss (defined below) play an SPRT against each other, and its result makes the final choice. The pilot cannot choose, because it measures depth and cost, not label quality (D-033). D3 stays in the comparison although its labels have no node budget, so the cost of a single label is not capped. Scaling the single 1 MiB pilot run of each configuration gives estimates of 0.36 h (N5), 0.68 h (N10) and 0.30 h (D3) per shard; these are one run each, start-up included, without the adjudication and bound chosen here, which change the cost per record.

Decision, win adjudication: enforced at 1,500 cp over 8 plies for all three shards (`--win-score 1500 --win-plies 8 --win-enforce 1`), so that the shards differ only in the search limit. In the offline audit of the 1,000 finished games of each run, this rule fired in 299 (N5), 302 (N10) and 148 (D3) games, and its verdict never differed from the played result. Zero wrong calls is an observation on these games, not a proven rate. At 1,000 cp over 8 plies the rule fired in 524, 544 and 374 games and was wrong in 0, 1 and 3 of them, and a wrong call writes a wrong result into every record of the game. The price is a smaller saving: at N5 the rule removes 839 of 70,258 kept records, against 3,756 at 1,000 cp.

Decision, draw adjudication: none. The engine has no draw rule, and every draw setting audited made wrong calls in all three runs; the one with the fewest (from full move 40, 16 plies within 10 cp) was wrong in 3 of 27 fires at N5, 2 of 28 at N10 and 2 of 20 at D3.

Decision, balance bound: 200 cp (`--balance-bound 200`) for the shards and the held-out set. Of the 1,000 openings each pilot run kept, the bound would reject 151 (N5), 147 (N10) and 151 (D3). These counts are over kept openings, not first attempts, which the runs do not record; in a run a rejected opening is drawn again, at the cost of another balance search, so the bound also changes which games are played. The bound was chosen to reject a minority of about 10 to 20 percent, which keeps the variety of the random plies, and to stay far below the win score. That range is a choice: nothing measured here shows that training gains from balanced openings.

Decision, seeds and held-out set: the three shards share the seed S = 20261226, so game i starts its random plies from the same generator state in each. The games are not fully paired: the balance search runs at each shard's own limits, so an opening can be kept in one shard and drawn again in another. The held-out set uses the seed 5367187945683233130, which is S + 2^40 * kGamma mod 2^64. Since `game_seed(run_seed, index)` depends only on `run_seed + index * kGamma` (`src/datagen/rng.hpp`), its games are games 2^40 onwards of the sequence that S starts, far beyond the last game of any shard. The set is common to the three shards: a target of 1M records, 25,000 nodes per move (the limit of the M2 gate SPRT, and none of the three candidates), bound 200 and no adjudication. It was generated before any shard, and holds 1,054,434 records; its SHA-256 and run file are in `data-manifests/heldout.txt` and `data-manifests/heldout.run.json`. Three losses are computed on it, each on the record set that D-036 defines: the primary loss (against the game result, on the common subset), the score loss (against the 25,000-node search score, on the common subset) and the full-set loss (against the game result, on the full deduplicated set). The two nets with the lowest primary loss go to the SPRT; the other two losses are reported. Limit: disjoint seeds do not exclude equal positions, since eight random plies can repeat across games; the overlap by position key is to be counted and reported when the comparison is run.

Limit of the seed test: `train/tests/test_heldout_seed.py` checks a Python copy of the formula against four known values with indices up to 1,000,000, not the engine itself; the held-out run used indices below 13,500.

Decision, check size: each shard is checked with 500 replayed games and 500 engine samples (`datacheck.py --replays 500 --samples 500`), next to the checks that always cover every record. The size follows from a target of about 10 percent of the generation time, and that target is a choice. Medians of 3 timed runs on the N5 pilot run give 0.0372 s per replayed game and 0.00053 s per sample; the pass over every record takes at most 1.0e-5 s per record, start-up included. Scaled to an N5 shard, the check takes an estimated 137 s: 100 s for the pass over every record, and the rest for the 500 replays, the 500 samples and one more replay for each sample's game. That is 0.100 of the 0.38 h projected from the B4 medians. Replaying every game would take an estimated 5,297 s on top of the pass over the records. The check cost of N10 and D3 shards is not measured.

Decision, 100M records: no run of that size before the shard comparison has a result, which sets its budget. For scale only: the N5 projection from the B4 medians is 3.82 h, and the single pilot runs of the other two scale to an estimated 6.82 h (N10) and 3.00 h (D3), all without adjudication; the records take 2.98 GiB.

The other parameters stay as in the pilot (D-033): 8 random plies, up to 10 opening attempts, records from ply 8 on, a cap at full move 254, a 1 MiB table, 4 threads, a journal every 100 games or 60 s, and a disk floor of 10,240 MB.

Rejected: choosing one budget from the pilot (it does not measure label quality); 1,000 cp over 8 plies (wrong calls at N10 and D3); a different win rule per configuration (the shards would differ in more than the search limit); a held-out set labelled by one of the three candidates.

Revisit when: the shard comparison has a result, a larger run shows wrong adjudications or a rejection rate far from the counts above, or the search or evaluation changes.

## D-035 Comparison shards generated: game counts, threads, overshoot (2026-12-28)

The three shards of D-034 were generated at main fc216c5 with the D-034 settings, except the thread count. Commands, log lines, checks and manifests: `bench/results/2026-12-28-datagen-shards.txt`; run files and shard SHA-256 in `data-manifests/shard-{n5,n10,d3}.run.json` and `.txt`.

Decision, game counts: 148,000 (N5), 140,000 (N10) and 144,000 (D3). A run is sized in games, not records, so each count is 10M divided by the records per game of a 1,000-game calibration run at the same settings (4 threads), plus a 5 percent margin, rounded up to the next 1,000. The margin is a choice: it guards against a run ending below 10M records. The runs gave 10,523,285, 10,492,108 and 10,846,661 records.

Decision, threads: 10 instead of the 4 in D-034. The output bytes do not depend on the thread count (D-031), so this changes the running time only. The 1,000 games of each 4-thread calibration run are byte-identical to the start of the matching 10-thread shard.

Decision, overshoot: `shard-0000.bin` closes at the first game boundary at or above 10M records (10,000,043, 10,000,119 and 10,000,043), and `shard-0001.bin` holds the rest. Training reads shard 0 only, so the three raw inputs have nearly the same size. Duplicates are still to be removed (INV-D5), and their number differs between the runs.

All three shards pass the check fixed in D-034 (500 replays, 500 samples). This says that the data is well formed, and reproducible in the games replayed, not which configuration trains the better net.

## D-036 Training data: dedup, split by game, equal size, common held-out subset (2026-12-28)

Measured counts, commands and the rebuild check: `bench/results/2026-12-28-data-loader.txt`.

`python -m data.build` (`train/data/`) turns shard 0 of shard-n5, shard-n10 and shard-d3 and the held-out set into the datasets that training reads. Every input is checked against its manifest first (SHA-256, record count, game count, first and last game). `shard-0001.bin` never enters a dataset.

Decision, position key: the pieces on their squares, side to move, castling rights and en passant file, taken from the record's bytes. This is the information in the engine's Zobrist key (INV-D5) without hash collisions, since datagen stores an en passant file only when a legal capture exists (D-013). `--check-duplicates` counts the duplicates of whole runs with this key, the overshoot shard included, and compares them with the engine checker's count.

Decision, duplicates: within each input, held-out set included, the first record of a position in file order stays with its own score and result, and later ones are removed. The report counts removed records whose result or score differs from the kept one. Duplicates across inputs are counted, not removed from the shards.

Decision, order: dedup runs on the whole shard before the split. Splits then share no position as well as no game, and the build checks both on the files it wrote, after checking that each games table fits the 16-bit game ids stored in its records.

Decision, split: 96 percent of games train, 2 validation, 2 test. The split is splitmix64 of split seed 20261228 and the full game index, modulo 100, so it depends on nothing else, and game i is in the same split in all three shards. The full index is rebuilt from the manifest's first game and the steps between the stored ids, because the 16 stored bits repeat every 65,536 games and each shard holds more games than that. Validation is for training decisions; test is a sanity check and the analysis pool (D-010).

Decision, equal training size: the target is the smallest of the three train sets after dedup and split. Each train set is read up to the last whole game that fits, so the sizes agree to within one game, not exactly, and the numbers of games differ. The files hold the full train sets; the cut is applied on reading.

Decision, held-out metrics: this defines the record sets of the metrics in D-034. The common subset is the deduplicated held-out records whose position occurs in shard 0 of none of the three shards, validation and test parts included.

- Primary loss: loss against the game result on the common subset. The two nets with the lowest primary loss go to the SPRT.
- Score loss: loss against the 25,000-node search score on the common subset. Reported, selects nothing.
- Full-set loss: loss against the game result on the full deduplicated held-out set. Reported, selects nothing.

The common subset is fixed by `data-manifests/heldout-common.txt` (SHA-256 and inputs) before any training, and a build that gives another subset stops. Reason: the shards need not overlap the held-out set equally, and the full-set loss could then favour the net that had seen more of it.

Limit: the positions left out are not a random sample of the held-out set. They are the ones that recur across games, so kinds of position that recur often are thinned out; the build report counts them by number of pieces. Positions that differ from a training position by one move stay in.

Rejected: averaging the labels of duplicates (the record has no field for it); splitting before dedup (a position could be in train and validation); cutting a train set inside a game (exact sizes, but part of a game); a cap on scores or a filter on the halfmove clock (the records keep both values, so either can be added in training without a new build).

Revisit when: a shard is added to the comparison (the common subset must then be fixed again before training), or the record format or the engine's key changes.

## D-037 Canary compares searches, not scores; the footer streams the engine log (2026-12-28)

Decision, canary: the canary (D-023) no longer fails a run because every pair scored 1-1. In its place, the canary compares what the two engines replied to the positions both were asked to search: every `info depth` line without its `time` and `nps` fields, and the `bestmove`. It fails when all these replies are equal, or when there is no shared position.

Rationale: the canary has to detect an option that had no effect. The score does not answer that. Two close engines can honestly score 1-1 in all 4 pairs, and because the run is deterministic a retry fails again. The replies do answer it. At fixed nodes, with the table cleared by `ucinewgame`, a search is a function of the engine and the game so far (D-023). If the options that differ have no effect, both engines are the same function, so the two games of a pair are the same game and every shared reply is equal. Given that determinism, options without effect always fail the check, and one difference shows that at least one of the options that differ acts. The check has no error rate to choose, since it is not a test on a sample of results.

Limits: a config that changes several options passes when any one of them acts, so a config should change one switch for the canary to vouch for it. Options that act, but leave no trace in the replies of the 4 pairs, also fail: they matter only in positions not reached, or only in a last iteration that the node limit cut off, which prints no `info` line. The canary cannot tell those cases from an option without effect, and it reports a failure rather than passing them. The check shows that the engines differ, not that the option does what its name says; the option texts sent are checked separately.

Decision, options: the canary takes the options each engine must be sent from the config, instead of knowing only `Evaluator` and `Hash`. It fails on an option missing from the log, sent with another value, or sent without being in the config, and on a config that gives both engines the same options. A config that gives the engine named `hce` or `material` the other evaluator, or a `Hash` other than 16, still fails.

Decision, footer: the option evidence of D-028 is collected in one pass over the engine log, line by line, keeping only the distinct option texts. The log grows with the number of games, and the footer used to load it whole.

Rejected: more canary pairs with the score rule kept (an honest run of 1-1 pairs becomes rarer, not impossible); a threshold on the number of 1-1 pairs (it needs a draw rate for each pair of engines, which is not known before the run); comparing the PGN movetext of a pair (it holds no node counts, so it can miss a change that alters the tree but not the move, score or depth).

Revisit when: a test uses a clock instead of a node limit, since equal engines then no longer give equal replies.

## D-038 Principal variation search behind a switch, off until its match (2026-12-28)

Status: match accepted H1 on 2026-12-28; PVS is on by default (see Verdict).

Decision, search: with PVS on, the first move of a node in the main search gets the full window. Every later move is first searched with the zero window (alpha, alpha + 1), and searched again with the full window if that score lies strictly between alpha and beta. Best move, best score and alpha change only after the last search of a move. Quiescence is unchanged.

Decision, switch: `SearchFeatures` in the search limits holds one boolean per selective search feature, and UCI offers `PVS` as a `check` option. The default is off, so `bench` keeps its total. It is turned on only if the match below accepts H1.

Decision, tests: with the table off, PVS must give the score of the plain negamax and a move that has it, at every depth compared. The hand-worked rows, the table comparisons, the interruption tests and the mate suite run with PVS off and on. The tests state PVS off explicitly instead of relying on the default. The cases, depths and expected results of the mate suite are unchanged; only its runner has the second pass.

Decision, match: `sprt/configs/08a1-pvs.conf` plays PVS on against PVS off, with everything else equal, at 100,000 nodes per move and bounds [-5, 0], up to 80,000 pairs. PVS usually saves nodes and changes no score by itself, so its gain may be too small for [0, 10], and later features depend on its zero-window nodes: the question is whether it does harm. The limit is four times that of the M2 gate, chosen for the later features, which act only from depth 3 or 4 on. The openings start at line 20,001 of the shuffled book, after the 20,000 lines reserved by the M2 config, so no opening is reused. Both engines are sent the switch explicitly, so the config keeps its meaning if the default changes.

Limits: with a table, scores can differ between PVS on and off, since a zero-window search leaves other entries behind (the path dependence of D-018). A table entry can also make a zero-window search fail high without the second search confirming it; the second search then decides. Matches at fixed nodes ignore speed.

Rejected: comparing two commits, which `sprt/run.sh` cannot do; a second search with a window raised to the first search's score, which relies on table and window results agreeing.

Verdict (2026-12-28): H1 accepted at bounds [-5, 0], LLR 2.95 over 988 complete pairs, footer valid (`sprt/results/2026-12-28-08a1-pvs.txt`), so PVS is now on by default. The result says that the data favour 0 over -5 Elo at equal nodes; it is not an estimate of a gain. Datagen output changes with the default, so shards generated before it can be replayed only with the binary named in their run file.

Revisit when: the match does not accept H1.

## D-039 Pull requests run on Linux only; macOS runs on `main` and locally (2026-12-30)

Decision:

- Hosted macOS jobs run on pushes to `main` and on manual dispatch, not on pull requests. They are not required checks.
- On a pull request, `bench-agreement` compares the GCC/AVX2 and clang/scalar outputs, and each is compared with `bench/signature.txt`. On `main` the macOS output joins the comparison.
- Apple clang and NEON are checked on a local Mac before each push: a Release build with `NNUE_WERROR=ON`, then `ctest -L "fast|oracle|signature"`.
- A pull request that changes only documentation, stored results, manifests, `train/` or `sprt/` skips the C++ jobs. Its head commit's `Bench:` line is compared with `bench/signature.txt` without a build. gitleaks, format and the Python job always run.
- The two Linux test builds use ccache. The `bench-signature` builds do not. The uv cache is off.

Supersedes: the three-build comparison on every event in D-021 and D-025, and "runs in all three CI builds" in D-030, for pull requests.

Measured (`bench/results/2026-12-30-ci-timing.txt`): over the last 30 pull request runs (34 attempts), 10 attempts failed because a macOS job never got a runner, and 2 failed on a real defect visible only on Linux (one attempt is in both counts). No macOS job that ran failed. In the last 13 attempts the median time to a final result was 908 s, against 138 s without the macOS jobs. The uv cache restored 2.8 GB, a median of 52 s for its step, and torch was still downloaded in all 26 logs read.

Cost: a defect that only Apple clang or NEON shows, and that the local check misses, is found after the merge. A `main` run can be red because no macOS runner was available; it is then rerun.

Rejected: keeping macOS on pull requests as optional jobs (the run still waits up to 15 minutes and ends red); a self-hosted macOS runner (the repository is public, so a pull request from a fork could run code on it); dropping macOS from CI (nothing independent of the local machine would check INV-S1 on arm64); a workflow-level `paths-ignore` (it would skip gitleaks and format as well); ccache for `bench-signature` (the signature should come from a clean build).

Revisit when: hosted macOS runners are reliably available again, the NEON kernels land (M7), or a defect reaches `main` that a macOS job on the pull request would have caught.

## D-040 Null move pruning behind a switch, off until its match (2026-12-30)

Status: match accepted H1 on 2026-12-30; null move pruning is on by default (see Verdict).

Decision, search: with the feature on, a node of the main search may pass the turn before it searches a move. The position after the pass is searched at `depth - 3` (R = 2) and `ply + 1` with the window (-beta, -beta + 1). If the negated score is at least beta, the node returns it, or beta if it is a mate score, since a mate after a pass is unproven. The cutoff is not stored in the table. A pass is tried only if all of these hold: not the root; a zero window; depth at least 3; not in check; the move before was not a pass; beta is not a mate score; the side to move has a piece besides pawns and king; the static evaluation is at least beta. R and the conditions were fixed before any match and are not tuned against its result.

Decision, switch: `SearchFeatures::null_move` and the UCI `check` option `NullMove`, as for PVS (D-038). The default is off, so `bench` keeps its total. It is turned on only if the match below accepts H1; otherwise the code is removed. Without PVS there are almost no zero windows, so the option then does next to nothing. This is documented, not enforced.

State across a pass, all of it done by `Position::make_null` and `unmake_null`:

- En passant square: cleared with its part of the key, and restored afterwards. Passing gives up the capture, as any other move does.
- Halfmove clock: not advanced, and restored. It counts real moves only. The draw test and rule B of D-018 read the same clock, so clock plus depth still bounds what a subtree can reach.
- Repetition history: the position before the pass is recorded, so a pass counts as a ply. The child is therefore searched at `ply + 1`, or the root would be misplaced in the repetition test.

Limits:

- Zugzwang: a side with a piece can be in zugzwang too, and is then misjudged. D-041 pins how much that costs in four positions; in one of them the mate is not found within four extra plies.
- A position after a pass can repeat an earlier one and scores as a draw, although no game contains a pass.
- The library looks back clock + 1 plies for a repetition. With two or more passes since the last capture or pawn move, an earlier occurrence can lie beyond that and is missed.
- The search after a pass is three plies shallower than the node, so a cutoff can overlook a draw by the 50-move rule, like anything else at that distance.
- The search stops at a mate no longer than its depth (D-015). That mate is real, but with null move pruning a shorter one may have been cut off.

A null move cutoff never returns a mate score. Beta is not one, a winning mate score is replaced by beta, and a score of being mated lies below beta. `SearchNullMove.AMateAfterAPassIsNotClaimed` fills the table so that passes lead to mates, and checks that no mate reaches the entry of the node before.

Not covered by a position whose score the rules decide:

- The explicit rule against two passes in a row. The evaluation after a pass is the exact negative today, so the evaluation condition alone already rules them out.
- A null child searched at `ply` instead of `ply + 1` is caught only by pinned node counts, which show a change, not by a position whose score the rules decide.

Decision, match: `sprt/configs/08a2-null-move.conf` plays null move on against off, with PVS on in both, at 100,000 nodes per move and bounds [0, 10], up to 20,000 pairs. The bounds ask for a gain, unlike those of PVS, because null move changes scores. The openings start at line 100,001 of the shuffled book, after the lines reserved by the earlier configs. Matches at fixed nodes ignore speed, and the extra evaluation before a pass is not charged for.

Rejected: a verification search after a cutoff (a second feature, to be tested on its own); a condition fitted to the zugzwang positions of D-041; advancing the halfmove clock on a pass (it would need a change to the vendored library, and a pass is not a move of the game).

Verdict (2026-12-30): H1 accepted at bounds [0, 10], LLR 2.98 over 174 complete pairs, footer valid (`sprt/results/2026-12-30-08a2-null-move.txt`), so null move pruning is now on by default. The result says that the data favour +10 over 0 Elo at equal nodes; it is not an estimate of a gain. Datagen output changes with the default, so shards generated before it can be replayed only with the binary named in their run file.

Revisit when: the match does not accept H1, or an evaluation gains a bonus for the side to move. The explicit rule against two passes then starts to matter and needs a test.

## D-041 Mate suite with null move pruning, and a zugzwang suite (2026-12-30)

Measured numbers, command and raw output: `bench/results/2026-12-30-null-move-suites.txt`.

Decision, existing mate suite: runs with null move pruning written out as off. Cases, depths and expected results are unchanged, so it keeps proving the full-width search.

Decision, second mate suite (`NullMove/*` in `tests/oracle/mate_suite_test.cpp`): the same cases and runs with PVS and null move pruning on. The depth a case needs beyond the full-width one was measured, with a limit of 4 plies set beforehand. It is 0 in every case that has a mate, so the second suite uses the depths of the first.

Decision, zugzwang suite (`tests/oracle/zugzwang_suite_test.cpp`): seven mates in three whose quiet key move leaves the defender in zugzwang. No oracle covered this: in the mate suite, a defender who answers a quiet move has a bare king, where null move pruning is off. The positions come from a random search filtered by the exhaustive prover, and the prover rechecks the distance, the key move and the zugzwang itself (label `mate_proof`). Without null move pruning every mate must be found at depth 5. With it:

- three defenders with king and pawns only: no extra depth, because of the piece condition;
- four defenders with a piece: 2, 3 and 4 extra plies, and in `knight_rook_knight` no mate within 4 extra plies.

The last one is over the limit. It is pinned as a known limit of the engine rather than removed, and the limit is not raised. The four were chosen to show different costs, so they say nothing about how often zugzwang matters in games; the match of D-040 covers that.

The extra depths are pinned exactly, one per evaluator with the table off and on, and "not found within 4" is an expected value like the others. A later change of the search that alters one, for better or worse, fails the test and has to state the new number.

Rejected: requiring the unguarded cases to pass at the full-width depth, which null move pruning without verification cannot do; leaving them out, which would hide the cost.

Spec edit (2026-12-30): INV-S2 now scopes the mate distance promise to the mate suite, which runs with null move pruning off, and records that with null move pruning on a mate found below a pass is not reported as a mate score, and that the zugzwang suite measured 0, 2, 3 and 4 extra plies and one mate not found within 4. Reason: null move pruning is on by default since the verdict of D-040, and the old row did not mention null move or the zugzwang positions.

Revisit when: another feature that prunes or reduces is added, or null move pruning is removed (the `NullMove/*` runs and the pinned depths then go too).

## D-042 Late move reductions behind a switch, off until their match (2026-12-30)

Status: match accepted H1 on 2026-12-30; late move reductions are on by default (see Verdict).

Decision, search: with the feature on, a quiet move that comes late in the move order is first searched less deeply, at `depth - 1 - r` with the zero window of PVS (D-038). If that score beats alpha, the move is searched again at `depth - 1` with the zero window, and the rule of PVS then decides on a search with the full window. At or below alpha the reduced score is accepted as a refutation. r is 1, or 2 if the node has a depth of at least 6 and the move's index, counted from 0, is at least 6. A move is reduced only if all of these hold: PVS is on and the move is not the first; not the root; depth at least 3; index at least 3; neither a capture nor a promotion; not one of the two killers of the ply; the side to move is not in check; the move does not give check. The numbers and conditions were fixed before any match and are not tuned against its result, nor against the suites of D-043.

Decision, switch: `SearchFeatures::lmr` and the UCI `check` option `LMR`, as for PVS (D-038) and null move pruning (D-040). The default is off, so `bench` keeps its total. It is turned on only if the match below accepts H1; otherwise the code is removed. Without PVS there is no zero-window search of a late move, so the option then does nothing. This is documented, not enforced.

Details:

- A move takes up to three searches. All of them count their nodes, and the best move, the best score and alpha see only the last one.
- With depth at least 3 the reduced search keeps a depth of at least 1, so no reduction drops into quiescence, which does not detect stalemate.
- A child stores its own, reduced depth in the table. The parent stores its nominal depth although some of its children were searched less deeply, which is the usual approximation. Rule B of D-018 still holds, because a reduction only shortens the reach of a score.
- No search with a root depth of 3 or less changes, since a reduced move needs a node of depth 3 below the root.

Limits:

- A mate that is reported is real, but a shorter one can be missed, because one of its quiet moves was reduced. If the defender's move is reduced and the mate against it is overlooked, its score beats alpha and the second search corrects it. A reduced move of the attacker has no such correction.
- The search stops at a mate no longer than its depth (D-015). If reductions let it find a longer mate first, it never finds the shorter one. The game is won either way, so the rule stays, as with null move pruning.
- Measured case of that: `mate4_rook_cut` in the mate suite, a mate in four that the search without reductions finds at depth 7 in every configuration. With PVS, null move pruning and late move reductions on it needs 2 extra plies by material with the table off, 1 by the HCE with the table off and 2 by the HCE with a table. By material with a table it is not found: a mate in five ends the search at depth 9. This is accepted as a known limit and pinned as such (D-043, `bench/results/2026-12-30-lmr-suites.txt`).
- The move order now changes scores, not only the number of nodes, because it decides which moves are late.

Decision, tests: every test that compares with a full-width search, a value worked out by hand or a pinned count states `lmr = false`. `SearchLmr.NodesOfReducedAndRepeatedSearchesAreCounted` compares the node count with a second search in the test file, written from the rules above, which counts at the caller: a node that the engine leaves out makes the totals differ. This matters because matches are played at equal node counts. Pinned counts cover faults that change only which moves are reduced; they show a change, not what is right.

Decision, match: LMR on against off, with PVS and null move pruning on in both, at 100,000 nodes per move and bounds [0, 10], up to 20,000 pairs. The bounds ask for a gain, because LMR changes scores. The openings start at line 120,001 of the shuffled book, after the lines reserved by the earlier configs. Matches at fixed nodes ignore speed.

Rejected: reductions that grow with depth and index by a formula, or that depend on history (more constants to choose, to be tested on their own); a condition fitted to the positions of D-043; stopping only at a mate that a search without reductions confirms (it changes the stop rule for every feature).

Verdict (2026-12-30): H1 accepted at bounds [0, 10], LLR 2.98 over 217 complete pairs, footer valid (`sprt/results/2026-12-30-08a3-lmr.txt`), so late move reductions become the default. The result says that the data favour +10 over 0 Elo at equal nodes; it is not an estimate of a gain, and it says nothing about late move reductions without null move pruning. Datagen output changes with the default, so shards generated before it can be replayed only with the binary named in their run file.

Revisit when: another feature that prunes or reduces is added, or the constants or conditions of the reductions are to change, which needs a match of its own.

## D-043 Mate and zugzwang suites with late move reductions, and a late quiet move suite (2026-12-30)

Measured numbers, commands and raw output: `bench/results/2026-12-30-lmr-suites.txt`. Below, "extra plies" are those beyond the depth at which the full-width search must find the mate; each case is measured by material and by the HCE, with the table off and on, and the limit is 4, set before measuring (D-041).

Decision, existing suites: `Suite/*` and `NullMove/*` of the mate suite, and both tests of the zugzwang suite, state late move reductions as off. Cases, depths, pins and expected results are unchanged.

Decision, third mate suite (`Lmr/*` in `tests/oracle/mate_suite_test.cpp`): the same cases and runs with PVS, null move pruning and late move reductions on. The extra plies are pinned exactly, one per configuration, and also for the run of the child, which starts from a filled table. 10 of the 15 cases with a mate need none in any configuration. `mate3_quiet_rook`, `mate3_black`, `mate4_promotion` and `mated3` need 1 in all or some.

Known limit, over the limit of 4: `mate4_rook_cut` needs 1 or 2 extra plies in three configurations, but by material with a table it is not found. At depth 9 the search finds a mate in five, which ends it by the stop rule of D-015, so the mate in four is never found, at any depth limit. By the HCE, which the engine plays with, it needs 2 with a table. The run of the child needs 1 extra ply by material with the filled table, and none by the HCE. The case is pinned as not found, and that run requires the score of the mate in five. Neither the limit nor the conditions of D-042 were changed.

Decision, zugzwang suite: a second pin per case with late move reductions on as well. Three cases keep their number, `knight_rook_knight` stays not found, and three get worse: `pawns_blocked` needs 1 instead of 0, `bishop_rook` 4 instead of 3 in three configurations, and `knight_queen` is not found within 4 by the HCE with the table off. With late move reductions alone the largest number is 1, so null move pruning causes most of the delay. That run is printed, not pinned. Where a mate is not found, the last search must still score the position as won by at least 500 centipawns, so that a search which misjudges it does not match the pin. This also applies to the pins of D-041.

Decision, late quiet move suite (`tests/oracle/late_quiet_suite_test.cpp`): three mates in three. In the mate suite a defender who answers a quiet move has a bare king, and in the zugzwang suite a delay mixes null move pruning and reductions, so no oracle isolated a late quiet move of the attacker among many moves, where reductions are most likely to be wrong. After a longest defence the attacker has at least 20 legal moves, every move that still mates in time is quiet and gives no check, and the defender has a piece and is not in zugzwang. The prover rechecks all of this (label `mate_proof`). The positions come from a seeded random search filtered by the prover: the first three accepted, in the order of the generator's index, with no choice by hand. Each also had to be found at depth 5 with null move pruning off and on. They were fixed before late move reductions were written, and are not replaced because of what the reductions do. The results file holds the seed, the criteria, the counts of rejected positions and the searches without reductions.

With null move pruning alone the three need no extra plies, by selection: four candidates that did were rejected. With late move reductions alone 1 in every configuration (printed, not pinned). With both, `queen_rooks_knight` needs 1, `queen_rook_knight` 1 with the table off and 4 with it on, and `three_rooks_bishop` 2. So the reductions cost one ply here, and anything above that appears only when both features are on. The match of D-042 (LMR on against LMR off, with PVS and null move pruning on in both engines) accepted H1.

Rejected: raising the limit of 4; conditions fitted to these positions; leaving out the runs that show a cost.

Spec edit (2026-12-30): INV-S2 now scopes the mate distance promise to the mate suite with null move pruning and late move reductions both off, and records what the suites measured with both on: 0 to 2 extra plies in the mate suite, 0 to 4 in the zugzwang suite and 1 to 4 in the late quiet move suite. It also names the mates that are not found within 4 extra plies: `mate4_rook_cut` by material with a table, `knight_rook_knight` in every configuration, and `knight_queen` by the HCE with the table off. These numbers replace those of null move pruning alone, which stay in D-041 and stay pinned. `tests/oracle/late_quiet_suite_test.cpp` is added to the tests that enforce the row. Reason: late move reductions are on by default since the verdict of D-042, and the old row did not mention them.

Revisit when: late move reductions are removed (the runs and pins with them on then go too, and the three positions stay and run without them), or another feature that prunes or reduces is added.

## D-044 Aspiration windows behind a switch, off until their match (2026-12-30)

Status: match accepted H1 on 2026-12-30; aspiration windows are on by default (see Verdict).

Decision, search: with the feature on, an iteration of depth 4 or more first searches the root with the window (p - 30, p + 30), in centipawns, where p is the score of the last completed iteration. If the score is not above alpha, only alpha widens, to p - 120 and then to minus infinity. If it is not below beta, only beta widens, to p + 120 and then to infinity. The root is searched again until the score lies inside the window. The window is full from the start below depth 4 and when p is a mate score, and it is full for the rest of an iteration once one of its searches returned a mate score. The numbers were fixed before the feature was written and are not tuned against a test, a suite or the match.

Decision, switch: `SearchFeatures::aspiration` and the UCI `check` option `Aspiration`, as for the other features (D-038, D-040, D-042). The default is off, so `bench` keeps its total. It is turned on only if the match below accepts H1; otherwise the code is removed.

Decision, interruption: if the node limit or `stop` ends any search of an iteration, the answer is that of the last completed iteration: its move, its score and its depth. After a fail high, the move that failed high is not returned, although it is probably better, because it would be the use of an unfinished iteration that D-018 leaves out until it is measured. After a fail low, the previous move is returned although its score is known to have dropped, because no better move is known. An iteration that starts with a window always has a completed one before it.

Details:

- A score equal to a bound is a failure. At alpha it is only an upper bound, at beta only a lower one.
- Each side widens at most twice, so an iteration takes at most five searches. Both sides can fail in one iteration, because the table, null move pruning and late move reductions let a score depend on the window. Each side therefore keeps its own step.
- After a fail low the best move of the previous iteration goes first again; after a fail high, the move that failed high does. This affects the move order only: the first root move of every search sets the best move again, and an interrupted iteration never reads it. So it can change node counts, and which of several equal moves is returned, but no score.
- All searches of an iteration count their nodes, towards the limit and in the reported total. `on_iteration`, and with it the `info` line, is called only for a score inside the window. No bounds are printed.
- Killers, history and table entries of a failed search stay. The root stores a bound then, but it is never cut off by its own entry.

Limits:

- The windows prune nothing themselves. Without a table, null move pruning and late move reductions, a score inside the window is that of the full window. With them scores can change, because the bounds in the tree decide where those features act. The mates that this delays or brings forward are measured and pinned separately.
- An iteration whose repeated search is cut off by the node limit is lost, with everything the failed search showed.

Decision, tests:

- `SearchScoreChange` holds positions whose plain full-width score leaves the window: past 30, past 120, by just 30 and just 120, on both sides, and jumps to a winning and to a losing mate. They were chosen from the plain scores by a seeded random search and committed before the feature was written. The comparisons with the plain negamax run on them with the windows alone and with PVS.
- The second search written in the test file (D-042) gained these rules. Node count, score, move and the exact node limit must agree with the engine, in positions that fail low, fail high, and fail on both sides of one iteration.
- `SearchAspiration.AnInterruptedRepeatedSearchLeavesTheLastCompletedIteration` stops repeated searches after a fail high and after a fail low, at limits taken from that second search. `SearchAspiration.FailedSearchesCountTowardsTheNodeLimit` checks that a failed search uses up the limit.
- Every test that compares with a full-width search, a value worked out by hand or a pinned count states `aspiration = false`.

Decision, match: `sprt/configs/08a4-aspiration.conf` plays aspiration on against off, with PVS, null move pruning and late move reductions on in both, at 100,000 nodes per move and bounds [0, 5], up to 80,000 pairs. The bounds ask for a gain, but a small one, since the windows only save nodes and the repeated searches cost some of them again. A small difference takes more games, hence the higher limit of pairs. The openings start at line 140,001 of the shuffled book, after the lines reserved by the earlier configs. All four switches are sent to both engines, so the config keeps its meaning when a default changes. Matches at fixed nodes ignore speed.

Rejected: windows that grow by a formula (more constants to choose, to be tested on their own); widening both sides after a failure (the side that did not fail is still a valid guess); returning the move that failed high from an interrupted iteration (a second feature, to be tested on its own); printing `lowerbound` and `upperbound` lines (nothing reads them).

Verdict (2026-12-30): H1 accepted at bounds [0, 5], LLR 2.97 over 1295 complete pairs, footer valid (`sprt/results/2026-12-30-08a4-aspiration.txt`), so aspiration windows become the default. The result says that the data favour +5 over 0 Elo at equal nodes; it is not an estimate of a gain, and it says nothing about aspiration windows without the other three features. Datagen output can change with the default, so shards generated before it can be replayed only with the binary named in their run file.

Revisit when: another feature that prunes, reduces or changes the windows is added, or the constants or the rule for interrupted iterations are to change, which needs a match of its own.

## D-045 Mate, zugzwang and late quiet move suites with aspiration windows (2026-12-30)

Measured numbers, commands and raw output: `bench/results/2026-12-30-aspiration-suites.txt`. "Extra plies", the four configurations and the limit of 4 are those of D-043. No position was added, and neither the limit nor the constants of D-044 were changed because of a result.

Decision, existing runs: every feature set in the three suites states aspiration windows as off. Cases, depths, pins and expected results are unchanged.

Decision, windows without pruning: with null move pruning and late move reductions off, and PVS off and on, every case of the three suites must be found exactly at the usual depth with aspiration windows on. All are. So the promise of INV-S2, which covers the mate suite with null move pruning and late move reductions off, also holds with the windows on.

Decision, everything on: the search that the match of D-044 tests gets pins of its own, beside those without the windows, also where the two are equal (`Aspiration/*` in `tests/oracle/mate_suite_test.cpp`, `ExtraDepthWithEverythingOn` in the other two). The windows prune nothing themselves, but they change the bounds that decide where null move pruning and late move reductions act, so the numbers can move in either direction. Compared with the search without the windows, which was the default until the verdict of D-044:

- Mate suite: `mate4_rook_cut` needs 1 instead of 2 extra plies by the HCE with a table. By material with a table it is still not found, as in D-043. Every other number is the same, those of the child runs included.
- Zugzwang suite: every number is the same.
- Late quiet move suite: `queen_rook_knight` needs 3 instead of 1 with the table off, by both evaluators, and still 4 with it on. `three_rooks_bishop` by material needs 4 instead of 2 with a table, and is not found with the table off; by the HCE it still needs 2. `queen_rooks_knight` is the same.

Known limit, new: `three_rooks_bishop` by material with the table off. At depth 7 the search finds a mate in four, which ends it by the stop rule of D-015, so the mate in three is not found with any limit up to the 9 that was run, and by the stop rule not with a higher one either. The stop rule ends `mate4_rook_cut` in the same way (D-043). The game is won either way, and by the HCE, which the engine plays with, the mate is found. It is pinned as not found, and like every such pin it also requires a score that is clearly won.

Cause, measured by a traced copy of the search (part 3 of the results file), except where a sentence says that it follows from the code. The full window for mate scores does not help here, because by the code it depends on the score of the previous iteration, which is an ordinary 1280, or on a mate already returned by a search of this one.

- Depth 7 starts with the window (1250, 1310) and fails high twice, each time by `g5h5`. That move then goes first in the third search, as D-044 decides, and scores 1430.
- The key move `f6f2` is therefore tested against 1430. The defender's null move cutoff rejects it. Only after that does `a6a2` score a mate in four, and the iteration ends.
- Without the windows `a6a2` goes first, so `f6f2` is tested against a mate score, and the mate in three is found. That null move pruning is not tried there follows from the code (D-040); the trace only shows no cutoff.
- The order of the root moves is needed for the loss: with the windows on, putting the previous best move first in the repeated searches finds the mate at depth 7. Without the windows, putting `g5h5` first at depth 7 loses the mate too, at depth 8 instead of 7. The bounds of the third search are not the cause: opening its window completely gives the same score, move and depth.
- With the windows on, the order alone is not enough. It also takes the killers that the failed searches leave. With those of the start of the iteration, `f6f2` is still rejected at depth 7, but `a6a2` does not find the mate in four there, so the search goes on and finds the mate in three at depth 8. Restoring the history instead does not help.
- Below `f6f2` it takes null move pruning and late move reductions together: with either one off there, the mate is found.

The rule of D-044 that the move that failed high goes first is kept: it was fixed before these measurements, and one position is no reason to change it.

These positions were chosen for late quiet moves, so they say nothing about how often a delay matters in games. The match of D-044 covers that.

Rejected: raising the limit of 4; other constants because of these numbers; leaving out the runs that show a cost.

Spec edit (2026-12-30): INV-S2 now gives the numbers of this entry, with null move pruning, late move reductions and aspiration windows all on: 0 to 2 extra plies in the mate suite, 0 to 4 in the zugzwang suite and 1 to 4 in the late quiet move suite. These ranges are the same as without the windows. The row names the mates that are not found within 4 extra plies: `mate4_rook_cut` by material with a table, `knight_rook_knight` in every configuration, `knight_queen` by the HCE with the table off, and, new with the windows, `three_rooks_bishop` by material with the table off, where a mate in four ends the search. The runs behind the promise are unchanged, and the promise now names aspiration windows as a third switch that is off. The numbers without the windows stay in D-043 and stay pinned. Reason: aspiration windows are on by default since the verdict of D-044, and the old row did not mention them.

Revisit when: aspiration windows are removed (the runs and pins with them on then go too), or another feature that prunes, reduces or changes the windows is added.

## D-046 UCI search switches removed (2026-12-31)

Decision: the UCI `check` options `PVS`, `NullMove`, `LMR` and `Aspiration` are removed. Their matches are decided (D-038, D-040, D-042, D-044), and all four features are on by default. The engine offers `Hash` and `Evaluator` only and plays with the defaults of `SearchFeatures`. The struct stays, and tests set it directly. The search, the defaults and the `bench` total do not change.

Supersedes: in the "Decision, switch" paragraphs of D-038, D-040, D-042 and D-044, that UCI offers the option. In the "Decision, match" paragraphs of D-038 and D-044, that the config keeps its meaning when a default changes: this needs an engine that still lists the options. The verdicts, search rules and tests of these entries stand. The option list of D-021 is accurate again.

Decision, removed names: `setoption` with one of them is an unknown option like any other. The engine writes one `info string error: setoption: unknown option <name>` and searches as before.

Decision, later features: `sprt/run.sh` plays one binary against itself, so a feature under test needs an option of its own. The change that adds the feature adds one `check` option for it, and the option is removed once its match is decided. The same holds for a match about a constant of the four features.

Decision, old configs: the configs in `sprt/configs/` stay as they were played. To repeat a match, use the engine commit in its results file. At a later commit a config can go wrong in two ways:

- The engine still lists the options, but a feature that the config does not name is now on by default. `08a1-pvs.conf` then plays both sides with the later features on, which is not the recorded match. Nothing warns about this.
- From this change on, the engine does not list the options. fastchess then does not send them, prints a warning and plays on, so both sides play the same search. By the code, run mode and `--canary` stop on this, because the canary fails when an option of the config was not sent (D-037). `--determinism` runs no canary and does not stop. That fastchess does not send the option was seen in a local run of v1.8.3-alpha; its output is not stored in the repository.

Decision, tests:

- `UciText.SearchSwitchesAreUnknownOptions` and `UciLoop.SearchSwitchesAreUnknownAndChangeNothing` pin the error for each removed name, and that the search afterwards is the one with all four features on.
- `Bench.DefaultUciPlayEqualsTheBench` searches the `bench` positions through the UCI loop with no option sent, and requires the nodes, score and move of `bench` for each. `bench` does not use that loop, so its total alone would not show a feature lost there.
- `UciLoop.GoNodesSearchesWithEveryFeature` and `UciText.PlanGoKeepsEverySearchFeatureOn` do the same for `go nodes`, the command of the matches, and for the other limits.

Rejected: options that the engine accepts but does not list, because fastchess would not send them; keeping the options, because a saved setting could switch a feature off unnoticed, and each one is another setting to keep equal in every match; deleting the old configs, which record what was played.

Revisit when: a feature needs a new match, or `sprt/run.sh` can compare two binaries.

## D-047 Texel tuner for the piece-square tables (2026-12-31)

`python -m tuner.tune` (`train/tuner/`) fits the piece-square tables of the handcrafted evaluation to the game results of the selfplay data. This entry fixes its rules before it is run on real data. It reports no result and changes neither the engine nor its `bench` total. Fitted values need an SPRT and an entry of their own before they enter the engine.

Decision, what is tuned: the 768 table entries, except the 32 of pawns on their first and last rank, which stay 0. Material values, phase weights and the phase cap stay fixed. A constant added to both tables of a piece does the same as another material value, so tuning material too would leave the two undetermined. This holds exactly before the rounding. In integers the two forms can differ by 1 centipawn, because only the table part is divided and truncated. The report therefore shows the material value plus the mean entry. The fitted tables need not be mirror images between the queenside and the kingside, unlike the present ones (D-019). Both colours still read one table, so INV-S5 is not affected.

Decision, data: the parts of shard-n10 from D-036. `train`, without the equal-size cut, fits K and the tables, `val` chooses the prior width, and `test` is the overfitting check. shard-n10 has the highest node budget of the three shards, so its results are expected to come from the best play. This is a judgement, not a measurement.

Decision, label: the game result alone. The stored score comes from a search with the present tables, so fitting to it would partly teach the tables their old values.

Decision, quiet positions: the filter is the one applied when the shard was generated (INV-D3, `src/datagen/filter.cpp`), and the tuner adds none. It left out positions in check, with a capture or promotion as best move, with a mate score, before ply 8, without a completed search depth, or seen before in the game. Limit: a quiet best move does not mean that quiescence search would return the static evaluation, so tactics can remain in some positions. How often is not measured.

Decision, loss: cross-entropy between the result and sigmoid(e / K), with e the evaluation from the side to move. The fit uses e before the rounding of the taper, which is linear in the tables. Every loss that decides something is computed from the engine's exact integers with rounded tables. Cross-entropy is convex in the tables, and with the prior below there is exactly one optimum. The data alone would leave several, since a constant added to all king entries of a phase changes no evaluation. The classic Texel loss, the squared error, is not convex here; it is reported and decides nothing.

Decision, prior: the fit minimises (summed loss) / c + sum of (w - w0)^2 / (2 s^2), with w0 the present tables. c is the mean number of records per game in `train`: the records of a game share its result, so the data gets the weight of the games and not of the records. The prior also fixes what the data cannot, such as a constant added to all king entries of a phase. The width s is 10, 30, 100 or 300 centipawns, whichever gives the lowest loss on `val`; a tie goes to the smaller one. The grid is not extended after a result.

Decision, optimizer and stop rule: Newton's method on all of `train`, with step halving, for each s from the present tables. It has converged when the Newton step at the current point promises a decrease below 1e-9 per game and moves no entry by 0.01 centipawns or more. That step is not taken, because its gain can be below the rounding error of the summed loss. 50 iterations without convergence, 20 halvings without a decrease, or a value that is not finite ends the run without any tables.

Decision, K: fitted once on `train` with the present tables, by the same method and limits, and then held fixed. The fit is refused if no finite positive K is the best one: if the results do not follow the evaluation, or if the better side won every game. Fitted together with the tables, their common scale would be undetermined. Keeping it fixed is meant to keep the evaluation near its present scale, on which the aspiration windows (D-044) and the datagen limits (D-034) are stated. It is called `K_hce`, and it is not the K of the network's training target, which relates results to search scores.

Decision, overfitting check: `test` is read once in all, after the rounded tables are written to disk, and nothing is chosen from it. Just before the read, the run creates `data/test-reads/<SHA-256 of the part>.json`, with the table hash, the commit and the time. If that file exists, a run that would do the check stops before it reads any data. The name is the hash of the part, so a copy of the same data in another directory is refused too. A crash after that point leaves the file, so another read is a deliberate decision. Limits: the file is local and not committed, so another checkout or machine does not have it, and a part with other bytes counts as another part, even if it holds the same games. With D_g the loss of game g's records with the tuned tables minus that with the present ones, n_g its number of records and G games:

- d = sum of D_g / sum of n_g
- SE = sqrt(G / (G - 1) * sum of (D_g - d * n_g)^2) / sum of n_g
- The tables pass if d + 2 * SE < 0. Equality, a value that is not finite, or fewer than 2 games fails.

This is the standard error of a ratio with the games as independent units. An error over records would be too small, because the records of a game share one result. If the check fails, no table header is written and there is no candidate.

Decision, repeated fit: `--fit-only` does the same fit, writes the weights and a report that says that the check was not run, writes no header and never opens `test`. A fit counts as repeated if the table hash and all integer entries are equal. The unrounded values can differ in the last bits, because sums over threads can.

Decision, source: a run is refused if a tracked file is modified or an untracked file is in `train/tuner/`, so that the commit in the report is the code that ran.

Decision, held-out set: the tuner accepts only the three shards of D-034 and refuses the held-out set. That set is for comparing networks, and the handcrafted evaluation may later be compared with them on it. Values chosen on it would fit the baseline to that comparison.

Decision, output: an ignored directory under `data/tuning/`, never an existing one, with the weights, the report and a C++ header in the layout of `pst_tables.hpp`. Entries are rounded to the nearest integer, ties to even. An entry above 574 in absolute value is refused, not clipped: 15 * 900 + 32 * 574 = 31,868 is the largest bound that satisfies the compile-time check in `src/eval/hce/hce.cpp`. The report and the header give a 64-bit FNV-1a hash of the 768 entries, which a C++ test can compute too.

Decision, tests:

- `tests/data/hce_fixture.txt` holds positions with scores computed from the formulas of D-019. The engine (`Hce.MatchesTheSharedFixture`) and the Python evaluation must both give them.
- `tests/tools/eval_dump.cpp` prints the engine's evaluation of every record of a file, and `--check-parity` compares it with the Python evaluation. It is a separate program, so the engine gets no new command.
- The fits are tested on synthetic positions with known tables and a known K.

Supersedes: nothing. D-002 asks for all terms to be tuned. The small term set does not exist yet, so this covers the tables only.

Rejected: the search score or a blend as label; a gradient method with a learning rate (more settings, and its result depends on when it stops); choosing s on `test`; new data; a fit that also moves K; scipy or another new dependency.

Revisit when: the small term set of D-002 is added, the training data is regenerated, or another shard is chosen for the network, since the evaluation and the network would then no longer be fitted to the same data.

## D-048 Tuned piece-square tables (2026-12-31)

Status: match accepted H1 on 2026-12-31; the tuned tables are the default (see Verdict).

The tuner of D-047 was run on the real data, and the engine now plays with its tables. Output of the runs, commands and all measured numbers: `bench/results/2026-12-31-texel-tuning.txt`.

**The tuning is a prediction result, not a strength result.** The tuned tables predict the results of selfplay games better than the former ones. Whether the engine plays better with them is a separate question, which the match below answers.

Result of the run:

- K_hce is 195.1533, fitted on `train` with the former tables and held fixed. Refitted on the tuned tables it is 193.8092. That is a check of the scale, and nothing uses it.
- The prior width, which sets how strongly the fit is pulled towards the former tables, is 300 centipawns. It has the lowest cross-entropy on `val`: 0.521539 for 10, 0.518544 for 30, 0.516230 for 100 and 0.515412 for 300. **300 is the end of the grid,** so a weaker pull might do better still. By the rule of D-047 the grid is not extended.
- Cross-entropy with the former and the tuned tables: `train` 0.526625 and 0.515302, `val` 0.527206 and 0.515412, `test` 0.525997 and 0.516127.
- Held-out check, on the one allowed read of `test`: 2,656 games, 197,166 records, d = -0.00987064, SE over games = 0.00158064, d + 2 * SE = -0.00670936. This is below 0, so the check passed. `test` is not read again.
- The hash of the tuned tables is 71f957bcb0f7d8e6, that of the former ones cdd38d9a3db27265.
- The run was done three times, twice with `--fit-only` and then in full. K, the unrounded and the rounded entries and the hash are the same in all three. Wall times: 7 min 51 s, 7 min 52 s and 8 min 5 s.
- The fits took 2 iterations for the width 10 and 3 for each other. Passes over `train`, **inferred from the timings** and the code, since the tuner does not log them: 3 for the width 10 and 4 for each other, 15 for the four fits, at about 30 s each.

What moved: 732 of the 768 entries, by 60 centipawns on average over all 768. The largest entry is 281 in absolute value, below the limit of 574. The 20 largest changes are all in the endgame table of the queen:

| Square | From | To | Square | From | To |
| :- | -: | -: | :- | -: | -: |
| e7 | 5 | 281 | d7 | 5 | 238 |
| e5 | 15 | 263 | c8 | 0 | 230 |
| d8 | 0 | 247 | f5 | 10 | 239 |
| c5 | 10 | 255 | e8 | 0 | 226 |
| f7 | 5 | 244 | h5 | 0 | 225 |
| g6 | 5 | 241 | e6 | 10 | 234 |
| c7 | 5 | 240 | g4 | 5 | 227 |
| g5 | 5 | 239 | b8 | 0 | 220 |
| d6 | 10 | 244 | e4 | 15 | 230 |
| d5 | 15 | 248 | d4 | 15 | 228 |

Average shifts of the queen and the rook, as material value plus mean entry:

| Piece | Phase | Former | Tuned | Shift |
| :- | :- | -: | -: | -: |
| Queen | Midgame | 901.8 | 894.9 | -6.9 |
| Queen | Endgame | 904.4 | 1071.7 | +167.3 |
| Rook | Midgame | 503.8 | 363.4 | -140.4 |
| Rook | Endgame | 501.2 | 619.7 | +118.5 |

Material values are fixed (D-047), so the tables hold such shifts. An entry is therefore no longer the value of a square alone.

Decision, engine: `pst_tables.hpp` is the header that the tuner wrote, byte for byte. The former tables move to `untuned_tables.hpp`.

Decision, option: a UCI `check` option `TunedHCE`, default true. With false the HCE reads the former tables and searches as the engine did before this change. `Evaluator=Material` ignores it. This applies the rule of D-046, one option for a feature under test, to a set of evaluation values, for the same reason: a match plays one binary against itself. The option and the former tables are removed once the match is decided, as a task of its own after the merge: the engine that merges must have the sources and options of the one that played.

Decision, bench: 2353560 with the tuned tables, 2401069 before. With `TunedHCE=false` the bench positions still give 2401069, which a test requires.

Decision, frozen values: `HceTables.TunedValuesAreFrozen` pins the hash of the tuned tables, and `HceTables.UntunedValuesAreFrozen` that of the former ones. Other values need an SPRT and an entry of their own.

Decision, match: `sprt/configs/11-tuned-hce.conf`, bounds [0, 10], 25,000 nodes per move, at most 20,000 pairs, openings 220,001 to 240,000, which no earlier match used. The two sides differ in `TunedHCE` only. The match runs on the unmerged commit of this change (`--unmerged`), and the M3b gate accepts that, provided that the engine that merges has the same sources, bench total, table hash and options as the one that played. Fixed before the match: if H0 is accepted or the cap is reached, the tables, the option and the new bench total are taken out again, and this entry keeps the record.

Verdict (2026-12-31): H1 accepted at bounds [0, 10], LLR 2.96 over 223 complete pairs, footer valid (`sprt/results/2026-12-31-11-tuned-hce.txt`), so the tuned tables stay the default. The result says that the data favour +10 over 0 Elo at 25,000 nodes per move; it is not an estimate of a gain, and it says nothing about play on a clock. Datagen output changes with the default, so shards generated before it can be replayed only with the binary named in their run file.

Rules of D-019 that the tuned tables do not keep. That entry's formulas, its formula test, the tests of its rules and of the symmetry between the wings go, as it foresaw. Its other decisions stand.

- Pawns: a step forward does not always gain, in 7 of 40 cases in the midgame and 12 of 40 in the endgame.
- Knights: a rim square is not always below every inner one, and in the endgame d4 is below c3 and a4 equals a1.
- Bishops: in the endgame c3 is above d4, and a1 above b2.
- Rooks: in the endgame the 7th rank is not the best one. In the midgame it still is.
- Queens: in the midgame the value does not fall evenly from the centre. In the endgame it does.
- Kings: in the midgame h1 is above g1, and e1 above c1 and f1, and from the 6th rank on the penalty shrinks. In the endgame the four centre squares are not the best ones.
- Wings: 360 of the 384 pairs of mirrored squares are unequal.

Some of these entries rest on few positions, for example a king far up the board in the midgame. How many is not measured.

Decision, tests that depended on the former tables:

- Literal scores and `tests/data/hce_fixture.txt` were worked out again from the new tables, not taken from the engine. The Python evaluation and the engine agree on all 196,582 records of `val`.
- Orientation, taper, colour symmetry and the negated score for the other side to move are tested with both sets of tables. The symmetry oracle has the untuned HCE as a third evaluator while the option exists.
- `SearchProperty.CutoffsKeepTheTreeSmall`: new node limits for the four rows under the HCE, 6,300, 580, 14,400 and 317,000, by the rule stated there. With the old ones the test still passed, but it no longer failed for two of the faults that its rows are there for. With the new ones it does.
- `SearchScoreChange`: two ordinary rows no longer change by the stated amount, or with the stated move, under the HCE. They stay for material only.
- `SearchAspiration.NodesOfFailedSearchesAreCounted`: the position that failed low and then high under the HCE no longer does. Its replacement is the first of a random search, and the test fails with it if a fail high resets the low side.
- `SearchNullMove.KeepsTheDrawRulesAndEnPassant`: in the row with clock 95 where both sides may pass, null move pruning now misses the exact score. The search without it gives the exact score, so the draw rule is not at fault: the decision has become a close one. The pawn moves from e2 to d2, where both evaluators agree with the plain search.
- `SearchLegal`: the node limits tried go up from 1,000 to 1,500, since two of the searches no longer end within 1,000.
- `DatagenGame`: a new golden hash, and a new position for the depth-1 fallback, since depth 1 of the old one now fits into the node budget.

Known change, mates: the promise of INV-S2 holds. Without pruning and reductions every mate of the suite is found at its depth. With everything on, the extra depths under the HCE change (`bench/results/2026-12-31-tuned-mate-suites.txt`):

- `bishop_queen_knight` and `bishop_rook` need no extra depth, before 2 and 3 to 4.
- `knight_queen` with the table off is found with 4 extra plies, before not at all.
- `mate3_black` needs 1 instead of 0. `mate4_promotion` with a table needs 1 instead of 0. Its child position with a filled table still needs 0. Part 5 of the tuning evidence gives 1 for the child, because there the parent had filled the table at the former pinned depth, one ply less.
- **`three_rooks_bishop` is no longer found within the limit, with and without a table, before 2.** The search ends with a mate in four, score 31993, instead of the mate in three, 31995: at depth 8 with the table off and at depth 7 with it on. The game is won either way.

Without the aspiration windows two more numbers change that are the same with them: `mate4_rook_cut` with a table needs 1 instead of 2, and `queen_rook_knight` with the table off 2 instead of 1.

Cause for `three_rooks_bishop`, measured by a traced copy of the search (part 2 of that file). It is not the one that D-045 found for material, where the key move `f6f2` is rejected by a null move cutoff right after it. Here `f6f2` is the best move for a while, but with an ordinary score:

- After `f6f2` and each of Black's replies in the trace, the moves that mate in two are quiet moves of the bishop on h2, by the exhaustive prover. They come late in the move order, so they are reduced. They are tested against an ordinary score, and a null move cutoff for Black rejects them.
- Table off: depth 7 ends inside the window (1521, 1671) with `f6f2` at 1588. At depth 8 it scores 1757 in the last search, then `a6a2` scores a mate in four and the search ends.
- Table on: `f6f2` scores 1588 in the second search of depth 7. In the third `a6a2` goes first and scores the mate in four. `f6f2` is then tested against a mate score, where no null move is tried, but the table answers with what the second search stored. Exact entries one ply and two plies after `f6f2` both hold the 1588, and either one is enough. With both ignored in that last test, the mate in three is found at depth 7.
- It takes null move pruning and late move reductions together. With either one off after `f6f2`, the mate in three is found at depth 7, with the table off and on.
- Without the windows it is found at depth 7. In the traced run with the table off, another second move scores a mate in four first, so the bishop move is tested against a mate score, where no null move is tried (D-040).
- The order of the root moves, which mattered in D-045, does not here: with the previous best move first in the repeated searches the mate is lost all the same.

One position is no reason to change the search, as in D-045.

The pins of the three suites and the numbers in INV-S2 were changed only after the verdict, and nothing under `src/` was changed with them. Until then these 15 oracle runs failed, and no others. The limit of 4 is not raised.

| Suite | Runs | Cases |
| :- | :- | :- |
| Mate | Null move and reductions (`Lmr`) | `mate3_black`, `mate4_promotion`, `mate4_rook_cut` |
| Mate | Everything on (`Aspiration`) | `mate3_black`, `mate4_promotion` |
| Zugzwang | Null move | `bishop_queen_knight`, `bishop_rook` |
| Zugzwang | Null move and reductions | `bishop_queen_knight`, `bishop_rook`, `knight_queen` |
| Zugzwang | Everything on | `bishop_queen_knight`, `bishop_rook`, `knight_queen` |
| Late quiet move | Null move and reductions | `queen_rook_knight` |
| Late quiet move | Everything on | `three_rooks_bishop` |

Spec edit (2026-12-31): INV-S2 now names the evaluations that its promise and its numbers cover: material, and the HCE with its default tables, which are the tuned ones. The suites do not run the former tables behind `TunedHCE=false`. The zugzwang numbers are now given for each evaluator: where the defender also has a piece, 2 to 4 by material as before, and 0 to 4 by the HCE. `knight_queen` is no longer named, since it is found. `three_rooks_bishop` is now also not found by the HCE. The other numbers are the same. Reason: the tuned tables are the default since the verdict above.

Consequence for the tuner: it starts from `pst_tables.hpp`, so a new run is pulled towards the tuned tables. To repeat this run, use the commit named in the header, with `--fit-only`.

Removal (2027-01-01): the match is decided, so the option `TunedHCE`, `Evaluator::kUntunedHce` and `untuned_tables.hpp` are removed, as the option decision above says. The paragraphs above describe the engine that played the match.

- The engine offers `Hash` and `Evaluator` only, as in D-046. `TunedHCE` is an unknown option like the names removed there: one `info string error`, and the engine plays the tuned tables (`UciText.TunedHceIsAnUnknownOption`, `UciLoop.TunedHceIsUnknownAndChangesNothing`).
- The tuned tables, their hash test `HceTables.TunedValuesAreFrozen` and the `bench` total 2353560 do not change.
- Removed tests: `HceTables.UntunedValuesAreFrozen`, `Hce.UntunedLiterals`, `Bench.TheUntunedTablesKeepTheFormerTotal`, and the tests of the option. The tests that ran with both sets of tables run with the tuned ones. The symmetry oracle covers material and the HCE, as before the option.
- Spec edit: INV-S2 loses the sentence that the former tables are not covered. Its promise and its numbers do not change. Since only one set of tables is left, INV-S2 now says "the HCE with the tuned tables of D-048" instead of "the HCE with its default tables, the tuned ones of D-048".
- `sprt/configs/11-tuned-hce.conf` stays as it was played, by the rule for old configs in D-046. The tag `sprt-11-tuned-hce` names the engine that played the match, commit 0f28031, which is not on `main`. Use it to repeat the match.
- In `bench/results/2026-12-31-texel-tuning.txt`, the commands that read the former tables (part 2), run the removed test (part 4) or run the mate suites with their former pins (part 5) need that commit too. The tuning runs in part 1 need 04cf986, where the tuner still starts from the former tables.

Supersedes: in D-019, the formulas, the values, the symmetry between the wings and the formula test.

Rejected: a wider prior after seeing that 300 won; a second tuning run with other settings; editing single entries that look odd; adopting the tables on the prediction result alone.

Revisit when: the small term set of D-002 is added, or the training data is regenerated.
