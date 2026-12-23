"""PGN reading for fastchess output: games, pairs by opening, pentanomial recount.

fastchess appends each game to the PGN when it finishes, so file order is completion order. Both
games of a pair share the opening and the Round tag (the scheduled pair number, not completion
order); colours are swapped between them.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from enginetools.llr import Penta

TAG = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
COMMENT = re.compile(r"\{[^}]*\}")
MOVE_NUMBER = re.compile(r"^\d+\.(\.\.)?$")
RESULTS = {"1-0", "0-1", "1/2-1/2"}
TIME_TOKEN = re.compile(r"^\d+(\.\d+)?s$")


@dataclass
class Game:
    tags: dict[str, str]
    moves: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)

    @property
    def result(self) -> str:
        return self.tags.get("Result", "*")

    @property
    def termination(self) -> str:
        return self.tags.get("Termination", "")

    @property
    def opening(self) -> str:
        """The first four FEN fields of the start position (the book check's key)."""
        fen = self.tags.get("FEN", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -")
        return " ".join(fen.split()[:4])

    @property
    def round(self) -> int:
        return int(self.tags.get("Round", "0"))

    def finished(self) -> bool:
        return self.result in RESULTS and self.termination != "unterminated"

    def score_for(self, engine: str) -> float:
        """Points for `engine` in this game: 1, 0.5 or 0."""
        if self.result == "1/2-1/2":
            return 0.5
        white_won = self.result == "1-0"
        return 1.0 if (self.tags.get("White") == engine) == white_won else 0.0

    def normalized_movetext(self) -> str:
        """Moves with each move's score/depth comment, without the time token.

        Times vary from run to run; moves, scores and depths are a function of binary, opening and
        colours at fixed nodes, so they are what the determinism comparison looks at.
        """
        parts = []
        for move, comment in zip(self.moves, self.comments):
            kept = " ".join(t for t in comment.split() if not TIME_TOKEN.match(t))
            parts.append(f"{move} {{{kept}}}" if kept else move)
        parts.append(self.result)
        return " ".join(parts)


def _parse_movetext(text: str) -> tuple[list[str], list[str]]:
    moves: list[str] = []
    comments: list[str] = []
    pos = 0
    tokens: list[tuple[str, str]] = []
    for m in COMMENT.finditer(text):
        tokens.extend(("tok", t) for t in text[pos : m.start()].split())
        tokens.append(("comment", m.group(0)[1:-1].strip()))
        pos = m.end()
    tokens.extend(("tok", t) for t in text[pos:].split())
    for kind, value in tokens:
        if kind == "comment":
            if moves and len(comments) == len(moves) - 1:
                comments.append(value)
            continue
        if MOVE_NUMBER.match(value) or value in RESULTS or value == "*":
            continue
        # A move number glued to its move, "1.e4" or "1...Nc6".
        value = re.sub(r"^\d+\.(\.\.)?", "", value)
        if not value:
            continue
        if len(comments) < len(moves):
            comments.append("")
        moves.append(value)
    while len(comments) < len(moves):
        comments.append("")
    return moves, comments


def read_games(path: Path) -> list[Game]:
    games: list[Game] = []
    tags: dict[str, str] | None = None
    body: list[str] = []

    def flush() -> None:
        if tags is not None:
            moves, comments = _parse_movetext("\n".join(body))
            games.append(Game(tags, moves, comments))

    for line in path.read_text().splitlines():
        m = TAG.match(line)
        if m:
            if tags is not None and body:
                flush()
                tags, body = None, []
            if tags is None:
                tags = {}
            tags[m.group(1)] = m.group(2)
        elif tags is not None:
            body.append(line)
    flush()
    return games


@dataclass
class PairReport:
    pairs: list[tuple[Game, Game]]
    incomplete: list[Game]
    duplicate_openings: int
    round_conflicts: list[str]


def pair_games(games: list[Game], engine1: str) -> PairReport:
    """Pairs in completion order; a pair completes when its second finished game is written.

    A duplicate opening is an opening seen under more than one Round, or a Round with more than two
    games; either breaks the pairing and aborts a run.
    """
    by_round: dict[int, list[Game]] = {}
    rounds_by_opening: dict[str, set[int]] = {}
    for game in games:
        by_round.setdefault(game.round, []).append(game)
        rounds_by_opening.setdefault(game.opening, set()).add(game.round)
    duplicates = sum(1 for rounds in rounds_by_opening.values() if len(rounds) > 1)
    conflicts = []
    for rnd, members in by_round.items():
        if len(members) > 2:
            conflicts.append(f"round {rnd} has {len(members)} games")
        elif len({g.opening for g in members}) > 1:
            conflicts.append(f"round {rnd} has two openings")
    pairs: list[tuple[Game, Game]] = []
    waiting: dict[int, Game] = {}
    incomplete: list[Game] = []
    for game in games:
        if not game.finished():
            incomplete.append(game)
            continue
        first = waiting.pop(game.round, None)
        if first is None:
            waiting[game.round] = game
            continue
        whites = {first.tags.get("White"), game.tags.get("White")}
        if engine1 not in whites or len(whites) != 2:
            conflicts.append(f"round {game.round}: colours not swapped")
        pairs.append((first, game))
    incomplete.extend(waiting.values())
    return PairReport(pairs, incomplete, duplicates, conflicts)


def penta(pairs: list[tuple[Game, Game]], engine1: str) -> Penta:
    counts: Counter[str] = Counter()
    for a, b in pairs:
        sa, sb = a.score_for(engine1), b.score_for(engine1)
        key = {
            (1.0, 1.0): "ww",
            (0.5, 1.0): "wd",
            (0.0, 1.0): "wl",
            (0.5, 0.5): "dd",
            (0.0, 0.5): "ld",
            (0.0, 0.0): "ll",
        }[tuple(sorted((sa, sb)))]
        counts[key] += 1
    return Penta(**counts)
