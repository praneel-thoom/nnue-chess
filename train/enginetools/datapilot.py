"""Statistics of a datagen pilot run, from its replay texts (D-030, D-032, D-033).

  python -m enginetools.datapilot <run dir> --replays DIR [--datacheck FILE]

DIR holds one replay text per game (`enginetools.datacheck --replays all --save-replays DIR`), for
every game the run played, capped and rejected games included. FILE is the saved output of that
datacheck call, for the duplicate count of the engine checker. Prints one "name value" line per
statistic. Exit status 0, or 1 when the inputs do not agree (a game missing, kept plies of
finished games that differ from the journal's record count, fallback counts that differ from the
journal's, or a fallback where none can run).

Rebuilt from the replays, since the run writes none of these: the opening balance (the score of
ply R, which is the balance search, D-030), completed depth of every searched ply, game length,
the depth-1 fallbacks (D-032: how many, in how many games, their node counts), and two offline
adjudication audits over a grid of settings. Each rule is audited alone, checked before each move
where `game_end` (src/datagen/game.cpp) checks win adjudication: after a natural ending at the
final position, before the move cap.

- Win rule, as WinAdjudicator: the last N searched plies all scored at least A from White, or all
  at most -A (mate scores count as large).
- Draw rule, the low-score rule of match runners: from full move M on, the last N searched plies
  all scored within D of 0 from White. The engine has no draw rule; this is an audit only.

For each setting: the games where the rule fires, how many of the finished ones it gets wrong
(verdict differs from the result), how many capped games it would have ended, the plies it saves,
and the kept plies it removes from finished games or adds from capped games (a capped game writes
nothing; ended by the rule, its kept plies before the firing point would be written).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from enginetools.datacheck import Replay, parse_replay

# Audit grids: settings to compare, not measured values.
WIN_SCORES = (400, 600, 800, 1000, 1500)
WIN_PLIES = (4, 8, 12, 16)
DRAW_MOVES = (30, 40)
DRAW_PLIES = (8, 12, 16)
DRAW_SCORES = (10, 20)
OPENING_BOUNDS = (50, 100, 150, 200, 300, 400, 600)
OPENING_BUCKET = 50
OPENING_LIMIT = 500
# Mate scores: within MAX_PLY plies of MATE (src/search/score.hpp, is_mate_score).
MATE, MAX_PLY = 32000, 128

WHITE_WINS, DRAW, BLACK_WINS = 2, 1, 0  # result byte (format.py)


def white_score(ply: int, score: int) -> int:
    """Side-to-move score of ply `ply` from the start position, converted to White."""
    return score if ply % 2 == 0 else -score


def fullmove(ply: int) -> int:
    """Full move number of the position before ply `ply` from the start position."""
    return 1 + ply // 2


# A rule sees the White scores of the searched plies so far and the index of the next ply, and
# returns its verdict (a result byte) or None.
Rule = Callable[[list[int], int], "int | None"]


def win_rule(score: int, plies: int) -> Rule:
    def rule(scores: list[int], _ply: int) -> int | None:
        if len(scores) < plies:
            return None
        last = scores[-plies:]
        if all(s >= score for s in last):
            return WHITE_WINS
        if all(s <= -score for s in last):
            return BLACK_WINS
        return None

    return rule


def draw_rule(move: int, plies: int, score: int) -> Rule:
    def rule(scores: list[int], ply: int) -> int | None:
        if fullmove(ply) < move or len(scores) < plies:
            return None
        return DRAW if all(abs(s) <= score for s in scores[-plies:]) else None

    return rule


def first_fire(replay: Replay, rule: Rule) -> tuple[int, int] | None:
    """(ply, verdict) where `rule` would first end the game, checked before each searched move."""
    plies = replay.plies
    scores: list[int] = []
    for ply in range(len(plies) + 1):
        if ply < len(plies) and plies[ply].random:
            continue
        verdict = rule(scores, ply)
        if verdict is not None:
            # At the final position a finished game ended naturally, which game_end checks first.
            if ply == len(plies) and replay.status == "finished":
                return None
            return ply, verdict
        if ply < len(plies):
            scores.append(white_score(ply, plies[ply].score))
    return None


@dataclass
class Audit:
    fires_finished: int = 0
    wrong_finished: int = 0
    fires_capped: int = 0
    plies_saved: int = 0
    kept_removed: int = 0
    kept_added: int = 0


def audit(replays: list[Replay], rule: Rule) -> Audit:
    a = Audit()
    for r in replays:
        fire = first_fire(r, rule)
        if fire is None:
            continue
        ply, verdict = fire
        a.plies_saved += len(r.plies) - ply
        kept = [p.index for p in r.plies if p.verdict == "kept" and not p.random]
        if r.status == "finished":
            a.fires_finished += 1
            a.wrong_finished += verdict != r.result
            a.kept_removed += sum(1 for k in kept if k >= ply)
        elif r.status == "move-cap":
            a.fires_capped += 1
            a.kept_added += sum(1 for k in kept if k < ply)
    return a


def quantiles(values: list[int]) -> dict[str, int]:
    """Nearest-rank quantiles (index floor(q * (n - 1)) of the sorted values), no interpolation."""
    s = sorted(values)
    pick = {"min": 0.0, "p25": 0.25, "median": 0.5, "p75": 0.75, "max": 1.0}
    return {name: s[int(q * (len(s) - 1))] for name, q in pick.items()}


def opening_bucket(score: int) -> str:
    if score < -OPENING_LIMIT:
        return f"below_{-OPENING_LIMIT}"
    if score >= OPENING_LIMIT:
        return f"from_{OPENING_LIMIT}"
    low = (score // OPENING_BUCKET) * OPENING_BUCKET
    return f"{low}_to_{low + OPENING_BUCKET - 1}"


def parse_counts(text: str) -> dict[str, int]:
    """The count lines of a journal ("games finished 7" becomes games_finished 7).

    Only format version 2 has the fallback counts (D-032); another version is refused.
    """
    if text.startswith("datagen journal 1\n"):
        raise ValueError("journal: version 1, written before the fallback counts (D-032)")
    if not text.startswith("datagen journal 2\n"):
        raise ValueError("journal: no 'datagen journal 2' header")
    counts = {}
    for line in text.splitlines():
        words = line.split()
        if len(words) == 3 and words[0] in ("games", "termination", "verdict"):
            counts[f"{words[0]}_{words[1]}"] = int(words[2])
        elif len(words) == 2 and words[0] in (
            "positions",
            "records",
            "next_game",
            "fallbacks",
            "fallback_max_nodes",
        ):
            counts[words[0]] = int(words[1])
    return counts


def parse_datacheck(text: str) -> dict[str, int]:
    """The "name value" statistic lines of a saved datacheck output."""
    values = {}
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[1].lstrip("-").isdigit():
            values[words[0]] = int(words[1])
    return values


def fraction(part: int, whole: int) -> str:
    return f"{part / whole:.4f}" if whole else "-"


def bound_counts(opening: list[int], bounds: tuple[int, ...]) -> list[str]:
    """For each balance bound, the openings it would reject among `opening` (White scores).

    The engine keeps an opening when |score| <= bound (src/datagen/game.cpp), so these count
    |score| > bound. They are counts over the openings the run kept: in a run a rejected opening is
    drawn again from the same game's stream, so a bound changes which games are played, not only
    how many. A bound at or above the run's own bound counts 0 by construction.
    """
    out = [f"bound_openings {len(opening)}"]
    out.append(f"bound_mate_scores {sum(1 for s in opening if abs(s) >= MATE - MAX_PLY)}")
    for b in bounds:
        n = sum(1 for s in opening if abs(s) > b)
        out.append(f"bound_{b}_rejected {n} fraction {fraction(n, len(opening))}")
    return out


def statistics(
    options: dict,
    journal: dict[str, int],
    replays: list[Replay],
    datacheck: dict[str, int],
    bounds: tuple[int, ...] = (),
) -> tuple[list[str], list[str]]:
    """(statistic lines, problems)."""
    out: list[str] = []
    problems: list[str] = []
    games = journal["next_game"]
    found = [r.index for r in replays]
    if found != list(range(games)):
        missing = sorted(set(range(games)) - set(found))
        problems.append(f"replays do not cover games 0 to {games - 1}: missing {missing[:10]}")

    for key in ("nodes", "depth", "hash_mb", "random_plies", "min_ply", "balance_bound"):
        out.append(f"run_{key} {options[key]}")
    out.append(f"games {games}")
    status = Counter(r.status for r in replays)
    for name in ("finished", "move-cap", "opening-rejected"):
        out.append(f"games_{name} {status[name]} fraction {fraction(status[name], games)}")
        if journal.get(f"games_{name}", status[name]) != status[name]:
            problems.append(
                f"{status[name]} {name} games in the replays, the journal counts "
                f"{journal[f'games_{name}']}"
            )
    ends = Counter(r.end for r in replays if r.status != "opening-rejected")
    for name, n in sorted(ends.items()):
        out.append(f"termination_{name} {n}")
    results = Counter(r.result for r in replays if r.status == "finished")
    finished = status["finished"]
    for name, value in (("white_wins", WHITE_WINS), ("draws", DRAW), ("black_wins", BLACK_WINS)):
        out.append(
            f"finished_{name} {results[value]} fraction {fraction(results[value], finished)}"
        )

    played = [r for r in replays if r.status in ("finished", "move-cap")]
    for label, group in (
        ("all", played),
        ("finished", [r for r in played if r.status == "finished"]),
    ):
        if group:
            q = quantiles([len(r.plies) for r in group])
            out += [f"game_plies_{label}_{k} {v}" for k, v in q.items()]

    # Opening balance: ply R is the first searched ply, its search the balance check (D-030).
    bound = options["random_plies"]
    opening = [
        white_score(bound, r.plies[bound].score)
        for r in played
        if len(r.plies) > bound and not r.plies[bound].random
    ]
    out.append(f"opening_scores {len(opening)}")
    for b in OPENING_BOUNDS:
        n = sum(1 for s in opening if abs(s) > b)
        out.append(f"opening_abs_above_{b} {n} fraction {fraction(n, len(opening))}")
    if bounds:
        out.append(f"bound_run_bound {options['balance_bound']}")
        out.extend(bound_counts(opening, bounds))
    buckets = Counter(opening_bucket(s) for s in opening)
    for name, n in sorted(buckets.items(), key=lambda kv: _bucket_key(kv[0])):
        out.append(f"opening_white_{name} {n}")

    searched = Counter(p.depth for r in played for p in r.plies if not p.random)
    # Kept plies of finished games only: those are the records written.
    kept = Counter(
        p.depth
        for r in played
        if r.status == "finished"
        for p in r.plies
        if not p.random and p.verdict == "kept"
    )
    total_searched = sum(searched.values())
    out.append(f"searched_plies {total_searched}")
    for d in sorted(searched):
        out.append(
            f"searched_depth_{d} {searched[d]} fraction {fraction(searched[d], total_searched)}"
        )
    for d in sorted(kept):
        out.append(f"kept_depth_{d} {kept[d]}")

    finished_kept = sum(
        1 for r in played if r.status == "finished" for p in r.plies if p.verdict == "kept"
    )
    capped_kept = sum(
        1 for r in played if r.status == "move-cap" for p in r.plies if p.verdict == "kept"
    )
    out.append(f"kept_plies_finished {finished_kept}")
    out.append(f"kept_plies_capped_not_written {capped_kept}")
    if finished_kept != journal["records"]:
        problems.append(
            f"kept plies of finished games {finished_kept}, the journal records {journal['records']}"
        )
    # The journal counts verdicts for finished games only (capped games write nothing), while its
    # positions count every searched ply, capped games included: fractions are over the verdicts.
    verdicts = {k: v for k, v in journal.items() if k.startswith("verdict_")}
    judged = sum(verdicts.values())
    finished_searched = sum(
        1 for r in played if r.status == "finished" for p in r.plies if not p.random
    )
    if verdicts and judged != finished_searched:
        problems.append(
            f"searched plies of finished games {finished_searched}, the journal's verdicts {judged}"
        )
    for key in sorted(verdicts):
        out.append(f"journal_{key} {verdicts[key]} fraction {fraction(verdicts[key], judged)}")
    out.append(f"journal_positions {journal['positions']}")
    out.append(f"journal_records {journal['records']}")

    # Depth-1 fallbacks (D-032). The journal counts them over the searched plies of finished and
    # capped games, as it counts positions. A rejected opening keeps no plies, and ply R reuses the
    # balance search, which completed an iteration, so neither can hold a fallback. A searched ply
    # falls back exactly when its label completed no iteration (depth 0).
    fallback_nodes = [p.fallback_nodes for r in played for p in r.plies if p.fallback_nodes > 0]
    fallback_games = sum(1 for r in played if any(p.fallback_nodes > 0 for p in r.plies))
    most = max(fallback_nodes, default=0)
    all_searched = sum(1 for r in played for p in r.plies if not p.random)
    if all_searched != journal["positions"]:
        problems.append(
            f"searched plies {all_searched}, the journal's positions {journal['positions']}"
        )
    for r in replays:
        for p in r.plies:
            if p.random or p.index == bound or r.status == "opening-rejected":
                ok = p.fallback_nodes == 0
            else:
                ok = (p.fallback_nodes > 0) == (p.depth == 0)
            if not ok:
                problems.append(
                    f"game {r.index} ply {p.index}: depth {p.depth} with fallback "
                    f"{p.fallback_nodes} nodes, which no run writes"
                )
    out.append(f"journal_fallbacks {journal['fallbacks']}")
    out.append(f"journal_fallback_max_nodes {journal['fallback_max_nodes']}")
    out.append(
        f"fallbacks {len(fallback_nodes)} fraction {fraction(len(fallback_nodes), all_searched)}"
    )
    out.append(f"fallback_games {fallback_games} fraction {fraction(fallback_games, len(played))}")
    if fallback_nodes:
        out += [f"fallback_nodes_{k} {v}" for k, v in quantiles(fallback_nodes).items()]
    if journal["fallbacks"] != len(fallback_nodes):
        problems.append(
            f"{len(fallback_nodes)} fallbacks in the replays, the journal counts "
            f"{journal['fallbacks']}"
        )
    if journal["fallback_max_nodes"] != most:
        problems.append(
            f"largest fallback {most} nodes in the replays, the journal records "
            f"{journal['fallback_max_nodes']}"
        )
    if "duplicate_keys_within_shards" in datacheck and "records" in datacheck:
        dup = datacheck["duplicate_keys_within_shards"]
        out.append(
            f"duplicate_keys_within_shards {dup} fraction {fraction(dup, datacheck['records'])}"
        )

    for score in WIN_SCORES:
        for plies in WIN_PLIES:
            out.append(_audit_line(f"win_A{score}_N{plies}", audit(played, win_rule(score, plies))))
    for move in DRAW_MOVES:
        for plies in DRAW_PLIES:
            for score in DRAW_SCORES:
                name = f"draw_M{move}_N{plies}_D{score}"
                out.append(_audit_line(name, audit(played, draw_rule(move, plies, score))))
    return out, problems


def _bucket_key(name: str) -> int:
    if name.startswith("below_"):
        return -(10**9)
    if name.startswith("from_"):
        return 10**9
    return int(name.split("_to_")[0])


def _audit_line(name: str, a: Audit) -> str:
    return (
        f"{name} fires_finished {a.fires_finished} wrong_finished {a.wrong_finished} "
        f"fires_capped {a.fires_capped} plies_saved {a.plies_saved} "
        f"kept_removed {a.kept_removed} kept_added {a.kept_added}"
    )


def load_replays(directory: Path) -> list[Replay]:
    return sorted(
        (parse_replay(p.read_text()) for p in directory.glob("game-*.txt")), key=lambda r: r.index
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.datapilot")
    parser.add_argument("run", type=Path)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--datacheck", type=Path)
    parser.add_argument("--bounds", help="comma-separated balance bounds to count")
    args = parser.parse_args(argv)
    bounds: tuple[int, ...] = ()
    if args.bounds is not None:
        parts = args.bounds.split(",")
        # isascii: str.isdigit also accepts digits that int() refuses or reads differently.
        values = [int(p) for p in parts if p.isascii() and p.isdigit()]
        if len(values) != len(parts) or values != sorted(set(values)):
            parser.error("--bounds takes increasing non-negative integers, comma-separated")
        bounds = tuple(values)
    options = json.loads((args.run / "run.json").read_text())
    journal = parse_counts((args.run / "journal").read_text())
    datacheck = parse_datacheck(args.datacheck.read_text()) if args.datacheck else {}
    lines, problems = statistics(
        options, journal, load_replays(args.replays), datacheck, bounds=bounds
    )
    for line in lines:
        print(line)
    for p in problems:
        print(f"FAIL {p}")
    print(f"datapilot: {'fail ' + str(len(problems)) if problems else 'pass'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
