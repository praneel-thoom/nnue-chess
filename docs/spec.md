# NNUE Chess Engine: Specification

Author: Praneel Thoom. Status: draft v0.1, 2026-12-20.
Change control: every change to this file has a matching entry in `docs/decisions.md`.

## 1. Scope

### 1.1 In scope

1. A UCI chess engine in C++20: negamax with alpha-beta, iterative deepening, transposition table, quiescence search, and a handcrafted evaluation (HCE).
2. Self-play data generation with the engine, labeled with search scores and game results, stored in fixed-size binary records.
3. A small NNUE trained in PyTorch, quantized to integers, exported to a versioned binary file.
4. Custom C++ inference (no inference library): incrementally updated first layer, scalar reference path, NEON path (Apple Silicon) and AVX2 path (x86 CI).
5. Integration into search and measurement against the HCE with SPRT.
6. A short analysis section: largest NNUE vs HCE disagreements grouped by chess theme, plus a curated strategic test suite.

### 1.2 Out of scope (for v1)

Multithreaded search (Lazy SMP), Chess960, tablebases, opening books inside the engine, king buckets and horizontal mirroring (stretch only, see M10), any paid cloud compute.

### 1.3 Goals and use cases

1. **Public play.** Run the engine as a Lichess BOT (M8b) so anyone can play or challenge it, with adjustable strength through node limits.
2. **Chess tutoring.** Use the two evaluators together as a teaching aid: the HCE gives an itemized, human-readable breakdown (material, pawn structure, king safety, mobility), the NNUE gives the more accurate verdict, and the gap between them flags positions where simple principles mislead. Planned features: theme-tagged training positions from the strategic suite, eval-swing detection for game review, and practice opponents at fixed strength levels.
3. **Reproducible engine research.** Every strength claim is backed by stored SPRT output, so the repo doubles as a worked example of training, quantizing and validating a small NNUE end to end.

### 1.4 Results policy

No number appears in the README or any write-up until it is produced by a committed command whose raw output is stored under `bench/results/` or `sprt/results/`. Every claimed number carries: commit hash, machine, compiler and flags, command, sample size, and an uncertainty where one applies.

## 2. Components and data flow

```
 [engine: search + HCE]
         |
         | selfplay (fixed nodes, randomized openings)
         v
 [datagen shards: 32-byte records]  -> dedup, filter, split by game id
         |
         v
 [train/: PyTorch float model]  -> val loss, fitted sigmoid scale K
         |
         | export: clamp, quantize (QA, QB), write header + SHA-256
         v
 [net file .nnue]
         |
         v
 [src/nnue: loader, accumulator, scalar / NEON / AVX2 kernels]
         |
         v
 [engine: search + NNUE]  -> bench, fastchess SPRT vs HCE
         |
         v
 [analysis/: disagreement mining, theme tags, strategic suite]
         |
         '-> optional gen-2: selfplay with NNUE, retrain
```

Module boundaries:

| Module | Language | Contents |
| :- | :- | :- |
| `third_party/chess.hpp` | C++ (vendored, pinned) | board representation, legal move generation |
| `src/board/` | C++ | wrapper with make/unmake, Zobrist, feature deltas |
| `src/search/` | C++ | negamax, alpha-beta, ID, TT, qsearch, move ordering |
| `src/eval/hce/` | C++ | tapered handcrafted evaluation |
| `src/nnue/` | C++ | features, accumulator stack, scalar/NEON/AVX2 kernels, loader |
| `src/datagen/` | C++ | selfplay, filtering, record writer |
| `src/uci/`, `src/bench/` | C++ | protocol, bench signature |
| `train/` | Python | data loading, model, training, quantized export |
| `analysis/` | Python | disagreement mining, theme tags, strategic suite scoring |

## 3. Definitions

**Perspective.** Each position has two accumulators, one per color. "stm" is the side to move, "nstm" the other.

**Feature index (768 per perspective).** For perspective `p`, piece of color `c`, type `t` in {P,N,B,R,Q,K} = {0..5}, square `s` in 0..63 (a1 = 0):

```
rel   = (c == p) ? 0 : 1
sq    = (p == WHITE) ? s : s ^ 56
index = rel * 384 + t * 64 + sq
```

**Network.** `(768 -> H) x 2 -> 1`, shared feature transformer weights for both perspectives, CReLU on the accumulator, H = 256 for v1.

```
a_stm, a_nstm = FT(features_stm), FT(features_nstm)      (int16, shape H)
out = b_out + sum_h CReLU(a_stm[h]) * w[h] + sum_h CReLU(a_nstm[h]) * w[H + h]
eval_cp = out * SCALE / (QA * QB)
```

**Quantization (v1).** QA = 255 (accumulator and CReLU clamp range), QB = 64 (output weights), SCALE = 400. FT weights and biases int16, output weights int16, output accumulation int32.

**Labels.** Search score `s` in centipawns from white's perspective, result `r` in {0, 0.5, 1} from white's perspective. Training target `y = lambda * sigmoid(s / K) + (1 - lambda) * r`. K is fitted on the data (logistic fit of result on score), not assumed.

**Data record (32 bytes).** Occupancy bitboard (8 B), packed 4-bit pieces for up to 32 pieces (16 B), side to move and castling and en passant (2 B), score int16 (2 B), result int8 (1 B), fullmove or ply bucket (1 B), game id low bits (2 B). Exact layout lives in `src/datagen/format.hpp` and `train/data/format.py` and is pinned by INV-D1.

## 4. Invariants

Each invariant names the test that enforces it. Tests under `tests/oracle/` are change-controlled (Section 12).

### 4.1 Board and movegen

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-B1 | Perft matches published counts: startpos d6 = 119,060,324; Kiwipete d5 = 193,690,690; CPW pos3 d6 = 11,030,083; pos4 d5 = 15,833,292; pos5 d5 = 89,941,194; pos6 d5 = 164,075,551. CI runs shallower depths; full depths run locally before each milestone gate. | `tests/oracle/perft_test.cpp` |
| INV-B2 | Make then unmake restores the full board state and Zobrist key bit for bit, including null move. | `tests/unit/board_roundtrip_test.cpp` |
| INV-B3 | The incrementally maintained Zobrist key equals the key computed from scratch after every move of random games. | `tests/unit/zobrist_test.cpp` |

### 4.2 Search

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-S1 | Determinism: single thread, fixed nodes, cleared TT gives identical best move and node count across runs, and the `bench` signature is identical on macOS arm64 and Linux x86 for the same commit. | `bench` signature check in CI: Linux GCC and clang on every PR that can change the engine, macOS arm64 on pushes to `main`; the ctest `bench_signature` on a local Mac before each push (D-039) |
| INV-S2 | Mate-in-N suite: correct mate distance found for every position of the suite, by the material evaluation and by the HCE with its default tables, the tuned ones of D-048, with TT on and with TT off, and with null move pruning, late move reductions and aspiration windows off (the suite sets all three explicitly). The former tables behind `TunedHCE=false` are not covered. With null move pruning on, a mate found below a pass is not reported as a mate score. With null move pruning, late move reductions and aspiration windows on, as in the default search, finding a mate can need extra plies, and some mates are not found within the limit of 4 extra plies (D-045, D-048). The numbers below are for the same two evaluations. Mate suite: 0 to 2, and `mate4_rook_cut` not found by material with a table, where a mate in five ends the search. Zugzwang suite: 0 or 1 where the defender has only king and pawns, 2 to 4 by material and 0 to 4 by the HCE where it also has a piece, and `knight_rook_knight` not found in any configuration. Late quiet move suite: 1 to 4, and `three_rooks_bishop` not found by material with the table off, nor by the HCE with the table on or off, where a mate in four ends the search. | `tests/oracle/mate_suite_test.cpp`, `tests/oracle/zugzwang_suite_test.cpp`, `tests/oracle/late_quiet_suite_test.cpp`, `SearchNullMove.AMateAfterAPassIsNotClaimed` in `tests/unit/search_test.cpp` |
| INV-S3 | Search returns a legal move whenever one exists, including at `go nodes 1` and under `stop` at any time. | `tests/unit/search_legal_test.cpp` |
| INV-S4 | Mate scores are ply-adjusted on TT store and probe (covered by INV-S2 with TT on vs off). | same as INV-S2 |
| INV-S5 | Eval color symmetry: `eval(pos) == eval(colorflip(pos))` from the side to move, exactly, for both HCE and NNUE. | `tests/oracle/symmetry_test.cpp` |

### 4.3 Data

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-D1 | Record round trip: `encode(decode(r)) == r`, and the decoded position's FEN equals the source FEN. Python and C++ decoders agree on a shared fixture file. | `tests/unit/format_test.cpp`, `train/tests/test_format.py` |
| INV-D2 | Stored score and result are both from white's perspective; conversion to stm happens only in the loader. | same as INV-D1 |
| INV-D3 | Kept positions are quiet: side to move not in check, best move not a capture or promotion, score below the mate bound. | `tests/unit/datagen_filter_test.cpp` |
| INV-D4 | Train, validation and test splits are by game id. No game contributes to more than one split. | `train/tests/test_split.py` |
| INV-D5 | Duplicate positions (same Zobrist key) are removed within each shard; the count removed is logged. | `train/tests/test_dedup.py` |

### 4.4 Training and export

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-T1 | Float reference agreement: the PyTorch forward pass and the C++ float forward pass differ by at most 0.01 cp on 100k validation positions. | `tests/oracle/float_ref_test.cpp` with `train/reference/` fixtures |
| INV-T2 | Net file has magic, format version, architecture hash and SHA-256 of the payload. The loader rejects any mismatch. | `tests/unit/net_loader_test.cpp` |
| INV-T3 | Overflow guards checked at load: `abs(b_ft) + 32 * max abs(w_ft) < 32767` per hidden unit, and `2H * QA * max abs(w_out) + abs(b_out) < 2^31`. Nets that fail are rejected. | `tests/unit/net_loader_test.cpp` |
| INV-T4 | Quantization tolerance on 1M validation positions with float eval in [-2000, 2000] cp: max abs error at most 10 cp, mean abs error at most 2 cp. Constants frozen in `tests/oracle/tolerances.hpp`. Loosening them requires a decisions.md entry with the measured distribution. | `tests/oracle/quant_tolerance_test.cpp` |

### 4.5 Inference

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-N1 | Incremental equals refresh: along random legal games including captures, promotions, castling, en passant, null moves and unmake, both perspective accumulators equal a full refresh exactly (int16 equality). CI: 100k positions. Local gate: 10M positions. | `tests/oracle/accumulator_test.cpp` |
| INV-N2 | SIMD equals scalar bit for bit: accumulator add/sub and output layer give identical integers on NEON, AVX2 and scalar. | `tests/oracle/simd_parity_test.cpp` |
| INV-N3 | Engine path equals standalone path: after any search (TT cutoffs, null moves, qsearch), `evaluate()` on the current position equals `evaluate_from_fen(fen)`. | `tests/oracle/search_eval_consistency_test.cpp` |

### 4.6 Integration

| ID | Invariant | Enforced by |
| :- | :- | :- |
| INV-I1 | UCI compliance passes the fastchess compliance checker. | local gate script `sprt/compliance.sh` |
| INV-I2 | `engine bench` node count equals `bench/signature.txt`. A change to it is allowed only in a commit whose message states the new value. | CI job `bench-signature` |

## 5. Test plan

| Layer | What | Where | When |
| :- | :- | :- | :- |
| Unit | Board, search pieces, format, loader, HCE terms | `tests/unit/` | every build, label `fast` |
| Oracle | Perft, mate suite, symmetry, float ref, quant tolerance, accumulator, SIMD parity | `tests/oracle/` (protected) | CI at reduced sizes (label `oracle`), full sizes before each gate |
| Property | Random-walk generators for INV-B2, B3, N1, N3 with seeded RNG; seed printed on failure | `tests/support/random_games.hpp` | CI and local |
| Sanitizers | ASan + UBSan build runs `fast` and `oracle` labels | CI job `asan-ubsan` | every PR that can change the engine |
| Python | Format, split, dedup, export round trip, K fit sanity | `train/tests/` | every PR |
| Determinism | `bench` signature on macOS arm64 and Linux x86 | CI, and local on macOS arm64 | Linux x86: every PR that can change the engine; macOS arm64: before each push (local) and on pushes to `main` (CI) |
| Strength | SPRT (Section 9) | local | at gates M2, M8, M9 |

Fixtures: small committed FEN and EPD files under `tests/data/`. Large datasets and nets never enter git; they live under `data/` and `nets/` (gitignored), with SHA-256 manifests committed.

## 6. Mutation checks

Applied on a throwaway branch before closing each milestone. Each mutation must make at least one named test fail. A surviving mutant is a test gap and gets a new test before the milestone closes.

| ID | Mutation | File | Must be killed by |
| :- | :- | :- | :- |
| MUT-01 | Use `s` instead of `s ^ 56` for the black perspective | `src/nnue/features.hpp` | INV-S5, INV-T1 |
| MUT-02 | Swap `rel` (own vs enemy piece) | `src/nnue/features.hpp` | INV-S5, INV-T1 |
| MUT-03 | Skip removing the captured pawn on en passant in the delta | `src/nnue/accumulator.cpp` | INV-N1 |
| MUT-04 | Skip the rook delta on castling | `src/nnue/accumulator.cpp` | INV-N1 |
| MUT-05 | Add the pawn instead of the promoted piece on promotion | `src/nnue/accumulator.cpp` | INV-N1 |
| MUT-06 | Forget to restore the accumulator stack on unmake | `src/nnue/accumulator.cpp` | INV-N1, INV-N3 |
| MUT-07 | CReLU clamp at 127 instead of QA | `src/nnue/output.cpp` | INV-T4, INV-N2 |
| MUT-08 | NEON kernel processes one fewer chunk (tail bug) | `src/nnue/simd_neon.hpp` | INV-N2 |
| MUT-09 | Divide by QA only, not QA * QB, when scaling output | `src/nnue/output.cpp` | INV-T4 |
| MUT-10 | Do not ply-adjust mate scores in TT store | `src/search/tt.cpp` | INV-S2 |
| MUT-11 | Treat stalemate as a loss | `src/search/search.cpp` | mate suite stalemate cases (INV-S2) |
| MUT-12 | Store score from stm perspective in datagen | `src/datagen/writer.cpp` | INV-D2 |
| MUT-13 | Split train/val by position instead of game | `train/data/split.py` | INV-D4 |
| MUT-14 | Drop the overflow check in the loader | `src/nnue/loader.cpp` | INV-T3 (fixture net built to overflow) |
| MUT-15 | Skip the bias when refreshing the accumulator | `src/nnue/accumulator.cpp` | INV-N1 |

## 7. Milestones with gates

A milestone closes only when its gate passes, results are stored, and mutation check results for its files are recorded in the pull request that closes it.

| M | Deliverable | Gate |
| :- | :- | :- |
| M0 | Repo skeleton, CMake, CI (format, release, ASan/UBSan, Python on PRs; macOS arm64 on pushes to main, see D-039), pre-commit hooks | CI green on a PR |
| M1 | Vendored movegen, board wrapper with make/unmake, Zobrist, perft command | INV-B1 full depths locally, INV-B2, INV-B3 |
| M2 | Search (negamax, alpha-beta, ID, TT, qsearch, move ordering), HCE (piece-square tables with tapering, see D-019, D-020), UCI, `bench` | INV-S1 to S5 for HCE, INV-I1, INV-I2; SPRT: HCE engine vs material-only eval accepts H1 |
| M3 | Selfplay datagen, record format, filter, dedup, shard manifest | INV-D1 to D5; throughput measured and stored |
| M3b | Texel tuning of HCE on the same data (see D-002); the small term set of D-002 (passed, isolated and doubled pawns, king shelter, mobility, bishop pair); additional hand-designed terms, each tested on its own (see D-011) | Tuned HCE vs untuned HCE SPRT accepts H1 or result recorded honestly; one SPRT per custom term, every result (pass or fail) recorded |
| M4 | PyTorch training, K fit, float export, Python reference fixtures | Val loss below a baseline that predicts from material only; INV-D4 |
| M5 | Quantized export, C++ loader, scalar inference with full refresh | INV-T1 to T4, INV-S5 for NNUE |
| M6 | Incrementally updated accumulator stack | INV-N1 at 10M positions, INV-N3 |
| M7 | NEON and AVX2 kernels | INV-N2, with the NEON half passing on a local Mac and in the macOS job on main; microbenchmarks stored (Section 8) |
| M8 | NNUE in search, UCI options `EvalFile` and `UseHCE` | SPRT Test A and Test B (Section 9) |
| M8b | Lichess deployment: clock management, hardening, lichess-bot bridge (see D-012) | 200 casual games with zero crashes, illegal moves or time forfeits before any rated game; Lichess rating reported only as a demo with game count and time control, never as the Elo claim |
| M9 | Analysis section and strategic suite | Write-up in `docs/analysis.md` with every claim backed by a stored query output |
| M10 | Stretch: gen-2 data from NNUE selfplay, output buckets, SCReLU, king buckets | Each change needs its own SPRT |

## 8. Benchmark plan

Rules: claims come only from the local machine, never CI. Each run records commit, machine, OS, compiler and version, flags, and command. Report the median and interquartile range over at least 10 runs on an idle machine on wall power. Raw output goes to `bench/results/YYYY-MM-DD-<name>.txt` (protected).

| ID | Measures | Method |
| :- | :- | :- |
| B1 | Movegen speed | perft d6 startpos, nodes per second |
| B2 | Search speed | `bench` positions at fixed depth, nps for HCE and NNUE builds |
| B3 | Inference kernels | Google Benchmark: full refresh, incremental add/sub per move, output layer; scalar vs NEON (local) and scalar vs AVX2 (labeled as CI hardware, informational only) |
| B4 | Datagen throughput | positions per hour at the chosen node budget |
| B5 | Training throughput | positions per second, epoch time, device (CPU or MPS) |

CI runs B2 only as the bench signature check (node count, not speed).

## 9. SPRT and Elo plan

Tool: fastchess, pinned version, configs in `sprt/configs/` (protected). Opening book: an unbalanced EPD book pinned by SHA-256. Games in color-reversed pairs, pentanomial statistics. One thread per engine, Hash 16 MB, concurrency at most the number of performance cores minus one. Adjudication settings fixed in config and stated with any result.

| Test | Purpose | Conditions | Hypotheses |
| :- | :- | :- | :- |
| Test A | Eval quality, isolated from speed | Same binary, `UseHCE=true` vs `EvalFile=<net>`, fixed nodes per move (initial 25,000) | H0: 0 Elo, H1: 10 Elo, logistic, alpha = beta = 0.05 |
| Test B | Practical strength, includes NNUE's per-node cost | Same pair, 10+0.1 time control | same bounds |
| Magnitude | Size of the gain | After acceptance, fixed 2,000 game pairs at Test A and Test B conditions | report Elo with 95% CI |
| Gen-2 | Retraining gain | gen-2 net vs gen-1 net, Test A conditions | H0: 0, H1: 5 |

Why both A and B: fixed nodes flatters the slower evaluator, since NNUE costs more per node than HCE. Test A answers "is the eval better", Test B answers "is the engine stronger". Both are reported.

Claim format: `+X ± Y Elo (95% CI), N games, fixed 25k nodes, book <name> <sha>, SPRT [0, 10] accepted H1 at LLR = Z, commit <hash>`.

## 10. Analysis plan

1. Disagreement metric: `d = abs(sigmoid(nn / K) - sigmoid(hce / K))` on quiet held-out test positions.
2. Automatic theme tags computed per position: king shelter pawns and open files near each king; pawn islands, passed, isolated, doubled pawns; material imbalance signature (for example R vs B+N, Q vs R+R, exchange up); opposite-colored bishops; fortress candidates (large eval for one side, drawn game result, low mobility for the stronger side).
3. Take the top 500 by `d`, report counts and mean `d` per tag, and compare which evaluator's sign agrees with the game result per tag.
4. Manual review by the author: 30 positions annotated in `docs/analysis.md`, each with FEN, both evals, game result, and a one-paragraph judgment.
5. Strategic suite: a public strategic test suite (STS) scored for HCE and NNUE at fixed nodes, plus a curated set of about 50 author-selected positions grouped by the same themes, with expected best moves or eval sign.

## 11. Risks

| Risk | Mitigation |
| :- | :- |
| HCE search labels cap net quality | Gen-2 data from NNUE selfplay (M10); report gen-1 and gen-2 separately |
| Datagen too slow on a single workstation | Measure at M3 first; lower the node budget |
| Python loader bottleneck | numpy memmap of fixed records, vectorized decode, sparse indices into `EmbeddingBag` |
| Stale accumulator bugs hidden by search | INV-N1 random walks plus INV-N3 after real searches |
| Unfair baseline criticism | Texel-tune HCE on the same data (M3b) |
| Benchmark noise | Medians, IQR, idle machine, raw logs stored |

## 12. Change control

Correctness-defining paths: `docs/spec.md`, `tests/oracle/`, `bench/`, `sprt/`, `train/reference/`. A change to any of them needs an entry in `docs/decisions.md` with the reason and, for tolerances or bounds, the measured evidence. One exception: a routine update of the value in `bench/signature.txt`, with the bench definition (positions, depth, table size, evaluator) unchanged, is recorded by its commit message stating the new value (INV-I2) and checked by the CI job `bench-signature`, with no decisions entry; a change to the bench definition still needs one. Tolerances are never loosened to make a failing test pass.
