"""Validation of a datagen run directory, the checks that run outside the engine (D-030, D-031).

  python -m enginetools.datacheck <run dir> [--engine build/engine] [--samples K] [--replays J]
      [--records I,J,...] [--fen-stride S] [--seed N] [--write-manifest] [--save-replays DIR]

In order, collecting every failure rather than stopping at the first:

1. `engine datacheck <run dir> --fens S`: structure and every record (INV-D1, INV-D3), see
   src/datagen/check.hpp. Its statistics are printed.
2. Cross-language: the FEN that train/data/format.py decodes from each record at the stride must
   equal the engine's line for line.
3. Manifest: SHA-256, record and game counts, first and last game of each shard, computed from the
   shards. An existing manifest.txt must equal it field by field; without one, nothing is compared
   and the output says so. --write-manifest writes manifest.txt at the end, only for a complete run
   whose checks all pass, and never overwrites one.
4. Replay: the first and last game of each shard and J more games drawn with the seed are played
   again with `engine datagen --replay`; their records must equal the stored bytes. --replays all
   replays every game below the journal's next game, those that wrote no record included (move
   cap, rejected opening, every position filtered), which must replay to no record. Game length
   and the completed depth of each searched ply are reported for the replayed games, since records
   hold neither. --save-replays DIR writes each replayed game's text to DIR/game-<index>.txt (a new
   directory), the input of enginetools.datapilot.
5. Engine sample: K records drawn with the seed (or the records given by --records) are searched
   again by the engine over UCI, from the start position with the game's moves up to the record (the
   search reads game history at every node, so a search from the FEN alone could differ), with the
   run's table size, a cleared table and the run's limits. The replayed record must equal the stored
   one, so the position searched is the stored position. The score converted to White must equal
   the stored score exactly, and the best move must be the move the game played, neither a capture
   nor a promotion.

Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from data import format as fmt
from enginetools.common import REPO, sha256_file

UCI_EVALUATOR = {"hce": "HCE", "material": "Material"}  # run.json name to UCI combo value


class ShardSummary(NamedTuple):
    shard: int
    bytes: int
    first_game: int
    last_game: int


@dataclass
class Journal:
    shard: int
    shard_bytes: int
    next_game: int
    first_game: int | None
    last_game: int | None
    finished: list[ShardSummary]
    records: int


def parse_journal(text: str) -> Journal:
    """The fields of the journal that the checks need (src/datagen/writer.cpp writes it)."""
    if text.startswith("datagen journal 1\n"):
        raise ValueError("journal: version 1, written before the fallback counts (D-032)")
    if not text.endswith("end\n") or not text.startswith("datagen journal 2\n"):
        raise ValueError("journal: not a complete journal")
    values: dict[str, str] = {}
    finished = []
    for line in text.splitlines():
        key, _, rest = line.partition(" ")
        if key == "finished":
            shard, size, first, last = (int(v) for v in rest.split())
            finished.append(ShardSummary(shard, size, first, last))
        elif key in ("shard", "shard_bytes", "next_game", "first_game", "last_game", "records"):
            values[key] = rest
    missing = {"shard", "shard_bytes", "next_game", "first_game", "last_game", "records"} - set(
        values
    )
    if missing:
        raise ValueError(f"journal: missing {sorted(missing)}")

    def optional(value: str) -> int | None:
        return None if value == "-" else int(value)

    return Journal(
        shard=int(values["shard"]),
        shard_bytes=int(values["shard_bytes"]),
        next_game=int(values["next_game"]),
        first_game=optional(values["first_game"]),
        last_game=optional(values["last_game"]),
        finished=finished,
        records=int(values["records"]),
    )


def shard_name(shard: int) -> str:
    return f"shard-{shard:04d}.bin"


def shard_first_games(journal: Journal) -> list[int | None]:
    """The first game of each shard the journal names, finished shards then the current one."""
    return [s.first_game for s in journal.finished] + [journal.first_game]


def read_shards(run: Path, journal: Journal) -> list[bytes]:
    return [(run / shard_name(n)).read_bytes() for n in range(journal.shard + 1)]


class GameSpan(NamedTuple):
    game: int
    shard: int
    first_record: int  # within the shard
    count: int


def game_spans(first_games: list[int | None], shards: list[bytes]) -> list[GameSpan]:
    """Each game's records: ids increase modulo 2^16 within a shard, from the shard's first game.

    The engine's datacheck checks that this rebuild ends at the journal's last game of each shard.
    """
    spans: list[GameSpan] = []
    for shard, (first, data) in enumerate(zip(first_games, shards)):
        game, previous, start = first, None, 0
        count = len(data) // fmt.RECORD_BYTES
        if count and game is None:
            raise ValueError(f"{shard_name(shard)} holds records but the journal names no game")
        for k in range(count):
            game_id = int.from_bytes(data[k * 32 + 30 : k * 32 + 32], "little")
            if previous is not None and game_id != previous:
                spans.append(GameSpan(game, shard, start, k - start))
                game += (game_id - previous) % 65536
                start = k
            previous = game_id
        if count:
            spans.append(GameSpan(game, shard, start, count - start))
    return spans


class Ply(NamedTuple):
    index: int
    move: str
    random: bool
    score: int  # from the side to move
    depth: int
    verdict: str
    record: bytes | None
    # Nodes of the depth-1 search that chose the move when the label completed no iteration, else 0
    # (D-032).
    fallback_nodes: int = 0


@dataclass
class Replay:
    index: int
    status: str
    result: int | None
    plies: list[Ply]
    # Termination as the header names it ("-" for a rejected opening).
    end: str = "-"

    def records(self) -> list[bytes]:
        return [p.record for p in self.plies if p.record is not None]

    def kept_plies(self) -> list[int]:
        """Indices of the plies that wrote a record, in order."""
        return [p.index for p in self.plies if p.record is not None]


def parse_replay(text: str) -> Replay:
    """The output of `engine datagen --replay` (format in src/datagen/run.hpp)."""
    lines = text.splitlines()
    head = lines[0].split()
    fields = dict(zip(head[::2], head[1::2]))
    plies: list[Ply] = []
    for line in lines[1:]:
        words = line.split()
        if words[0] == "ply":
            _, i, move, kind, _, score, _, depth, _, verdict, _, fallback = words
            plies.append(
                Ply(
                    int(i), move, kind == "random", int(score), int(depth), verdict, None,
                    int(fallback),
                )
            )  # fmt: skip
        elif words[0] == "record":
            if not plies or plies[-1].verdict != "kept" or plies[-1].record is not None:
                raise ValueError(f"replay: a record line not after a kept ply: {line}")
            plies[-1] = plies[-1]._replace(record=bytes.fromhex(words[1]))
        else:
            raise ValueError(f"replay: unexpected line {line!r}")
    result = None if fields["result"] == "-" else int(fields["result"])
    return Replay(int(fields["game"]), fields["status"], result, plies, fields["end"])


def manifest_text(run: Path, journal: Journal, spans: list[GameSpan]) -> str:
    lines = []
    for shard in range(journal.shard + 1):
        path = run / shard_name(shard)
        games = [s for s in spans if s.shard == shard]
        records = sum(s.count for s in games)
        first = games[0].game if games else "-"
        last = games[-1].game if games else "-"
        lines.append(
            f"{path.name} sha256 {sha256_file(path)} records {records} games {len(games)} "
            f"first {first} last {last}"
        )
    return "\n".join(lines) + "\n"


def manifest_problems(computed: str, recorded: str) -> list[str]:
    """Differences between the manifest computed from the shards and the recorded one, by field."""
    want = {line.split(" ", 1)[0]: line.split() for line in computed.splitlines()}
    have: dict[str, list[str]] = {}
    problems = []
    for line in recorded.splitlines():
        words = line.split()
        if len(words) != 11 or words[1::2] != ["sha256", "records", "games", "first", "last"]:
            problems.append(f"malformed line {line!r}")
            continue
        have[words[0]] = words
    for name in sorted(set(want) | set(have)):
        if name not in have:
            problems.append(f"{name} is missing from the manifest")
        elif name not in want:
            problems.append(f"{name} is in the manifest but not in the run")
        else:
            for i in range(1, 11, 2):
                if want[name][i + 1] != have[name][i + 1]:
                    problems.append(
                        f"{name} {want[name][i]} {want[name][i + 1]}, "
                        f"the manifest records {have[name][i + 1]}"
                    )
    return problems


def board_of(fen: str) -> dict[str, str]:
    """Square name to piece letter."""
    board = {}
    for rank_index, row in enumerate(fen.split()[0].split("/")):
        file = 0
        for c in row:
            if c.isdigit():
                file += int(c)
            else:
                board["abcdefgh"[file] + str(8 - rank_index)] = c
                file += 1
    return board


def is_quiet_move(fen: str, move: str) -> bool:
    """Neither a capture (en passant included) nor a promotion, as the filter requires (INV-D3).

    Castling is written as the king's own move (e1g1) and lands on an empty square.
    """
    if len(move) == 5:
        return False
    board = board_of(fen)
    origin, target = move[0:2], move[2:4]
    if target in board:
        return False
    is_pawn = board.get(origin, "").lower() == "p"
    return not (is_pawn and origin[0] != target[0])


def last_score(lines: list[str]) -> tuple[str, int] | None:
    """("cp" or "mate", value) of the last info line with a score."""
    found = None
    for line in lines:
        words = line.split()
        if words and words[0] == "info" and "score" in words:
            i = words.index("score")
            found = (words[i + 1], int(words[i + 2]))
    return found


def white_score(fen: str, score: int) -> int:
    return score if fen.split()[1] == "w" else -score


class UciEngine:
    def __init__(self, path: Path):
        self.proc = subprocess.Popen(
            [str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def until(self, prefix: str) -> list[str]:
        assert self.proc.stdout is not None
        lines = []
        for raw in self.proc.stdout:
            line = raw.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"engine exited before {prefix!r}")

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=10)
        finally:
            for pipe in (self.proc.stdin, self.proc.stdout):
                if pipe is not None:
                    pipe.close()


def run_engine(engine: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(engine), *args], capture_output=True, text=True, check=False)


def replay_text(engine: Path, run: Path, game: int) -> str:
    done = run_engine(engine, "datagen", "--replay", str(run), "--game", str(game))
    if done.returncode != 0:
        raise RuntimeError(f"replay of game {game} failed: {done.stderr.strip()}")
    return done.stdout


def replay(engine: Path, run: Path, game: int) -> Replay:
    return parse_replay(replay_text(engine, run, game))


def saved_replay_name(game: int) -> str:
    return f"game-{game:08d}.txt"


def records_of(shards: list[bytes], span: GameSpan) -> list[bytes]:
    data = shards[span.shard]
    return [
        data[(span.first_record + k) * 32 : (span.first_record + k + 1) * 32]
        for k in range(span.count)
    ]


def replay_statistics(replays: list[Replay]) -> list[str]:
    """Game length and completed depth of the searched plies, over the replayed games."""
    if not replays:
        return []
    lengths = sorted(len(r.plies) for r in replays)
    depths: dict[int, int] = {}
    for r in replays:
        for p in r.plies:
            if not p.random:
                depths[p.depth] = depths.get(p.depth, 0) + 1
    lines = [
        f"replayed_games {len(replays)}",
        f"replayed_plies_min {lengths[0]}",
        f"replayed_plies_median {lengths[len(lengths) // 2]}",
        f"replayed_plies_max {lengths[-1]}",
    ]
    lines += [f"replayed_searched_depth_{d} {n}" for d, n in sorted(depths.items())]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.datacheck")
    parser.add_argument("run", type=Path)
    parser.add_argument("--engine", type=Path, default=REPO / "build" / "engine")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--replays", default="10", help="a number of games, or all")
    parser.add_argument("--records", default="", help="comma-separated record indices to search")
    parser.add_argument("--fen-stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--save-replays", type=Path, help="a new directory for the replay texts")
    args = parser.parse_args(argv)
    if args.replays != "all" and not args.replays.isdigit():
        parser.error("--replays takes a number or all")
    if args.records and not all(v.isdigit() for v in args.records.split(",")):
        parser.error("--records takes record indices separated by commas")
    if args.save_replays is not None and args.save_replays.exists():
        parser.error(f"--save-replays: {args.save_replays} exists; give a new directory")
    run: Path = args.run
    failures: list[str] = []

    def section(name: str, problems: list[str], detail: str = "") -> None:
        for p in problems:
            failures.append(f"{name}: {p}")
            print(f"FAIL {name}: {p}")
        suffix = f" ({detail})" if detail else ""
        print(f"{name}: {'pass' if not problems else 'fail'}{suffix}")

    def finish() -> int:
        if failures:
            print(f"datacheck.py: fail {len(failures)}")
            return 1
        print("datacheck.py: pass")
        return 0

    if not args.engine.is_file():
        section("engine", [f"no engine binary at {args.engine}"])
        return finish()

    # 1. The engine's own checks, and its FEN lines for 2.
    done = run_engine(args.engine, "datacheck", str(run), "--fens", str(args.fen_stride))
    engine_fens: dict[int, str] = {}
    engine_problems = []
    for line in done.stdout.splitlines():
        if line.startswith("fen "):
            _, index, fen = line.split(" ", 2)
            engine_fens[int(index)] = fen
        elif line.startswith("FAIL "):
            engine_problems.append(line[5:])
        elif not line.startswith("datacheck: "):
            print(line)
    if done.returncode not in (0, 1):
        engine_problems.append(f"exit status {done.returncode}: {done.stderr.strip()}")
    section("engine datacheck", engine_problems)

    try:
        options = json.loads((run / "run.json").read_text())
        journal = parse_journal((run / "journal").read_text())
        shards = read_shards(run, journal)
        spans = game_spans(shard_first_games(journal), shards)
    except (OSError, ValueError, KeyError) as error:
        section("run files", [str(error)])
        return finish()
    records = [s[k : k + 32] for s in shards for k in range(0, len(s) - len(s) % 32, 32)]

    # 2. Cross-language decode.
    fen_problems = []
    expected = range(0, len(records), args.fen_stride)
    for index in expected:
        try:
            python_fen = fmt.decode(records[index]).fen
        except ValueError as error:
            fen_problems.append(f"record {index}: format.py refuses it: {error}")
            continue
        if engine_fens.get(index) != python_fen:
            fen_problems.append(
                f"record {index}: format.py {python_fen!r}, engine {engine_fens.get(index)!r}"
            )
    if set(engine_fens) != set(expected) and not engine_problems:
        fen_problems.append("the engine's FEN lines do not cover the same records")
    section("cross-language", fen_problems, f"{len(expected)} records")

    # 3. Manifest: compared in full with one computed from the shards. Written only at the end.
    manifest = run / "manifest.txt"
    computed = manifest_text(run, journal, spans)
    if manifest.exists():
        section("manifest", manifest_problems(computed, manifest.read_text()))
    elif args.write_manifest:
        print("manifest: written at the end if every check passes")
    else:
        print("manifest: not checked (no manifest.txt)")

    # 4. Replay.
    rng = random.Random(args.seed)
    games = sorted({s.game for s in spans})
    chosen = set()
    for shard in range(journal.shard + 1):
        in_shard = [s.game for s in spans if s.shard == shard]
        chosen.update(in_shard[:1] + in_shard[-1:])
    if args.replays == "all":
        # Every game played, also those without records: a game that wrote nothing must replay to
        # nothing, and the pilot statistics need the capped and rejected games as well.
        chosen.update(range(journal.next_game))
    else:
        rest = [g for g in games if g not in chosen]
        chosen.update(rng.sample(rest, min(int(args.replays), len(rest))))
    by_game = {s.game: s for s in spans}
    replays: dict[int, Replay] = {}
    replay_problems = []
    if args.save_replays is not None:
        args.save_replays.mkdir(parents=True)
    for game in sorted(chosen):
        try:
            text = replay_text(args.engine, run, game)
            replays[game] = parse_replay(text)
        except (RuntimeError, ValueError) as error:
            replay_problems.append(str(error))
            continue
        if args.save_replays is not None:
            (args.save_replays / saved_replay_name(game)).write_text(text)
        stored = records_of(shards, by_game[game]) if game in by_game else []
        if replays[game].records() != stored:
            replay_problems.append(f"game {game} replays to other records than those stored")
    # Over games with records, so the lines mean the same with --replays all as with a number.
    for line in replay_statistics([r for r in replays.values() if r.records()]):
        print(line)
    section("replay", replay_problems, f"{len(chosen)} games")

    # 5. Engine sample.
    if args.records:
        sample = [int(v) for v in args.records.split(",")]
    else:
        sample = sorted(rng.sample(range(len(records)), min(args.samples, len(records))))
    sample_problems = []
    if sample:

        def get_replay(game: int) -> Replay:
            if game not in replays:
                replays[game] = replay(args.engine, run, game)
            return replays[game]

        engine = UciEngine(args.engine)
        try:
            sample_problems = engine_sample(engine, options, shards, spans, sample, get_replay)
        finally:
            engine.close()
    section("engine sample", sample_problems, f"{len(sample)} records")

    if args.write_manifest and not manifest.exists():
        if journal.next_game != options["games"]:
            section("manifest", ["not written: the run is not complete; resume it first"])
        elif failures:
            print("manifest: not written, a check failed")
        else:
            manifest.write_text(computed)
            print(f"wrote {manifest}")
    return finish()


def without_score(record: bytes) -> bytes:
    return record[:26] + record[28:]


def engine_sample(
    engine,
    options: dict,
    shards: list[bytes],
    spans: list[GameSpan],
    sample: list[int],
    get_replay,
) -> list[str]:
    """Check 5 on `engine` (send and until, as UciEngine); `get_replay(game)` gives a Replay."""
    problems = []
    # Global record index to (game span, position within the game).
    starts, total = [], 0
    for data in shards:
        starts.append(total)
        total += len(data) // 32
    locate = {}
    for span in spans:
        for k in range(span.count):
            locate[starts[span.shard] + span.first_record + k] = (span, k)

    def errors(lines: list[str]) -> list[str]:
        return [line for line in lines if line.startswith("info string error")]

    if options.get("evaluator") not in UCI_EVALUATOR:
        return [f"run.json names an unknown evaluator {options.get('evaluator')!r}"]
    engine.send("uci")
    engine.until("uciok")
    # The run file records the requested table size (and tt_buckets, the size it allocated): the
    # same request allocates the same table (D-021). The engine refuses a size outside its range
    # with an error line.
    engine.send(f"setoption name Hash value {options['hash_mb']}")
    engine.send(f"setoption name Evaluator value {UCI_EVALUATOR[options['evaluator']]}")
    engine.send("isready")
    refused = errors(engine.until("readyok"))
    if refused:
        return [f"engine refused an option: {refused[0]}"]
    for index in sample:
        if index not in locate:
            problems.append(f"record {index} does not exist")
            continue
        span, k = locate[index]
        try:
            game = get_replay(span.game)
        except (RuntimeError, ValueError) as error:
            problems.append(f"record {index}: {error}")
            continue
        stored_bytes = records_of(shards, span)[k]
        replayed = game.records()
        # Every byte but the score (bytes 26 and 27), which the search below checks: the position
        # searched is then the stored position, and a wrong score is reported as a wrong score.
        if k >= len(replayed) or without_score(replayed[k]) != without_score(stored_bytes):
            problems.append(f"record {index}: game {span.game} does not replay to this position")
            continue
        ply = game.kept_plies()[k]
        moves = [p.move for p in game.plies[:ply]]
        stored = fmt.decode(stored_bytes)
        where = f"record {index} (game {span.game}, ply {ply})"
        # From the start position with the game's moves, not from the FEN: the search reads the
        # game history at every node (repetitions), so only the same history gives the same search.
        # The table is cleared before every search of a run (D-030): ucinewgame clears it.
        engine.send("ucinewgame")
        engine.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        engine.send("isready")
        refused = errors(engine.until("readyok"))
        if refused:
            problems.append(f"{where}: engine refused the position: {refused[0]}")
            continue
        engine.send(go_command(options))
        lines = engine.until("bestmove")
        refused = errors(lines)
        if refused:
            problems.append(f"{where}: engine refused the search: {refused[0]}")
            continue
        best = lines[-1].split()[1]
        score = last_score(lines)
        if score is None or score[0] != "cp":
            problems.append(f"{where}: no centipawn score from the engine ({score})")
            continue
        engine_white = white_score(stored.fen, score[1])
        if engine_white != stored.score:
            problems.append(
                f"{where}: stored score {stored.score}, the engine searched {engine_white}"
            )
        if best != game.plies[ply].move:
            problems.append(f"{where}: best move {best}, the game played {game.plies[ply].move}")
        if not is_quiet_move(stored.fen, best):
            problems.append(f"{where}: best move {best} is a capture or a promotion")
    return problems


# The largest value UCI go accepts for nodes: it reads a signed 64-bit number.
UCI_MAX_NODES = 2**63 - 1


def go_command(options: dict) -> str:
    """The UCI go command for the run's label limits.

    datagen takes --nodes up to the largest u64, which is also the default of SearchLimits.nodes
    and means no node limit. UCI go refuses nodes above the signed 64-bit maximum, so such a run sends
    the depth alone and keeps the default limit. The search is the same: no search reaches 2^63
    nodes, so a limit at or above it never stops one.
    """
    if options["nodes"] > UCI_MAX_NODES:
        return f"go depth {options['depth']}"
    return f"go depth {options['depth']} nodes {options['nodes']}"


if __name__ == "__main__":
    sys.exit(main())
