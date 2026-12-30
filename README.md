# nnue-chess

A UCI chess engine in C++20 with a self-trained, quantized NNUE evaluation. The project covers the full pipeline: selfplay data generation, PyTorch training, integer quantization, incrementally updated inference with NEON and AVX2 kernels, and SPRT-measured strength against the engine's own handcrafted evaluation.

**Status:** early development. Milestone M2 is closed ([docs/decisions.md](docs/decisions.md) D-029); its gate SPRT result is stored, see Measuring strength. The data generation pilot for M3 is stored in `bench/results/` (D-033). Every number that appears in this README will link to the command and raw output that produced it.

## Goals

- **A strong, verifiable NNUE engine.** Every component has a correctness oracle, and every strength claim comes from a sequential probability ratio test with stated bounds.
- **Public play on Lichess.** The engine will run as a Lichess BOT, open to challenges, with adjustable strength through node limits.
- **Chess tutoring.** Pairing an interpretable handcrafted evaluation with a more accurate neural one makes a useful teaching tool: the handcrafted side explains a position term by term, the network gives the better verdict, and large disagreements between them mark positions where simple principles mislead. Planned features include theme-tagged training positions, eval-swing detection for game review, and practice opponents at fixed strength levels.

## How it works

```
selfplay (engine + HCE, fixed nodes)
  -> 32-byte position records (score, result), deduplicated, split by game
  -> PyTorch training of a (768 -> 256) x 2 -> 1 network
  -> quantized export (int16, QA = 255, QB = 64)
  -> C++ inference: incremental accumulator, scalar / NEON / AVX2
  -> search integration and SPRT against the handcrafted evaluation
```

**Search.** Negamax with alpha-beta pruning, iterative deepening, a transposition table and quiescence search.

**Network.** 768 sparse inputs per perspective (piece type, color and square, mirrored for black), a shared 256-unit feature transformer, clipped ReLU, and a single output from both perspectives concatenated. Only the features that change are updated after each move, so evaluation is a few vector additions and one dot product.

**Quantization.** Feature transformer weights and accumulators are int16; the output layer accumulates in int32. Overflow bounds are checked when a network is loaded. Integer arithmetic makes the scalar, NEON and AVX2 paths agree bit for bit.

**Baseline.** A tapered handcrafted evaluation (piece-square tables plus pawn structure, king safety and mobility terms), Texel-tuned on the same data the network trains on, so the comparison measures representation rather than tuning.

## Correctness

Key invariants, each enforced by a test (full list in [docs/spec.md](docs/spec.md)):

- Perft matches published node counts on six standard positions.
- The incrementally updated accumulator equals a full recomputation after every move, along millions of random game paths including castling, en passant, promotions, null moves and unmake.
- Quantized output matches the float reference within a fixed tolerance.
- SIMD kernels match the scalar reference exactly.
- Evaluation is exactly symmetric under color flip.
- The `bench` node count is identical on macOS arm64 and Linux x86.

Mutation checks (deliberately injected bugs) confirm that the tests catch each targeted bug class.

## Measuring strength

Strength is measured with fastchess, using color-reversed game pairs from a pinned opening book and pentanomial statistics. Two tests are run: fixed nodes per move (evaluation quality) and a 10+0.1 time control (practical strength, including the network's per-node cost). Results will be reported with game counts and SPRT bounds; the M2 gate claims no Elo figure (D-023). The match tooling, pins and test protocols are described in [sprt/README.md](sprt/README.md).

M2 gate, handcrafted evaluation against material only: SPRT [0, 10] logistic, alpha = beta = 0.05, pentanomial, accepted H1 at LLR = 2.95 after 208 games (104 pairs; pentanomial counts LL, LD, WL, DD, WD, WW 0, 0, 10, 0, 8, 86); same binary, fixed 25,000 nodes per move, book `UHO_Lichess_4852_v1.epd` 7a7f6470615a69c6cf23d565417701d38732876f480af90d67b42abade35644a, 1 thread ([recheck](sprt/results/2026-12-23-m2-hce-vs-material-recheck.txt)), Hash 16 MiB, concurrency 4, no adjudication, 300-move cap; fastchess v1.8.3-alpha d7b47e8dec6b564aaf4cbb2922ab37e6c6761e75; engine commit f9db903; machine Apple M5 Pro, macOS 27.0; compiler Apple clang 21.0.0; flags `-DCMAKE_BUILD_TYPE=Release -DNNUE_WERROR=ON -DNNUE_BUILD_TESTS=OFF`; raw output [sprt/results/2026-12-23-m2-hce-vs-material.txt](sprt/results/2026-12-23-m2-hce-vs-material.txt).

## Build

Requirements: CMake 3.24 or later, Ninja, a C++20 compiler (Apple clang or GCC), and Python 3.11 or later with uv for training.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
cd build && ctest -L fast
```

The SIMD path is chosen automatically (NEON on arm64, AVX2 on x86_64) and can be forced with `-DNNUE_SIMD=SCALAR|NEON|AVX2`. A sanitizer build (ASan and UBSan) is available with `-DNNUE_SANITIZE=ON`; with `-DCMAKE_BUILD_TYPE=Debug` it compiles at `-O1` (D-024).

Training:

```
cd train
uv sync
uv run pytest -q
```

## Usage

`build/engine` speaks UCI on standard input and output, for use with a chess GUI or a match runner. Supported commands: `uci`, `isready`, `ucinewgame`, `position startpos|fen <fen> [moves ...]`, `go` (`depth`, `nodes`, `movetime`, `infinite`, `wtime`, `btime`, `winc`, `binc`, `movestogo`), `stop`, `quit` and `setoption`. Two debugging commands are added: `perft <depth> [fen]` and `bench [depth]`.

Options:

| Option | Values | Default |
| :- | :- | :- |
| `Hash` | 1 to 1024 (MiB) | 16 |
| `Evaluator` | `HCE`, `Material` | `HCE` |
| `PVS` | `true`, `false` (principal variation search) | `true` |
| `NullMove` | `true`, `false` (null move pruning; does next to nothing without `PVS`) | `true` |
| `LMR` | `true`, `false` (late move reductions; does nothing without `PVS`) | `true` |
| `Aspiration` | `true`, `false` (aspiration windows) | `false` |

The clock rule for `wtime` and `btime` is temporary until clock management is added.

`build/engine bench [depth]` searches a fixed set of positions at a fixed depth and prints one line per position and a node total, `Nodes searched: <total>`. The total must depend only on the code, not on the machine or compiler: CI builds it on Linux (GCC, clang) on every pull request that can change the engine, and also on macOS (clang) on every push to `main`, and fails unless the outputs are identical. Every commit that changes the total, and the head commit of every pull request, states it on a line `Bench: <total>` in the commit message; on pull requests, CI checks that line against the real output of each build; a pull request that skips the C++ jobs has that line compared with `bench/signature.txt` instead. CI also fails unless every build's total equals `bench/signature.txt`, and unless every commit that changes that file states its new value, so a pull request that changes the total updates the file too. Pull requests are merged only with "Rebase and merge", and a branch is brought up to date only by rebase ("Update with rebase" in the "Update branch" dropdown): a merge at the head is a commit without the `Bench:` line, and CI fails on it. See [docs/decisions.md](docs/decisions.md) D-021 and D-025.

## Repository layout

| Path | Contents |
| :- | :- |
| `src/` | engine: board wrapper, search, HCE, NNUE inference, datagen, UCI |
| `train/` | data loading, model, training, quantized export |
| `tests/` | unit, property and oracle tests |
| `bench/` | bench signature and stored benchmark results |
| `sprt/` | fastchess configs and stored SPRT results |
| `docs/` | [specification](docs/spec.md) and [design decisions](docs/decisions.md) |
| `third_party/` | vendored chess-library (MIT) |

## License

MIT. See [LICENSE](LICENSE). Third-party code keeps its own license (see `third_party/`).

## Author

Praneel Thoom
