"""Hand-written fastchess-style PGN, log and output samples for the enginetools tests."""

import re

FEN_A = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
FEN_B = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
FEN_C = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1"


def game(rnd, white, black, result, fen, moves, termination="normal"):
    return (
        f'[Event "Fastchess Tournament"]\n[Round "{rnd}"]\n[White "{white}"]\n'
        f'[Black "{black}"]\n[Result "{result}"]\n[SetUp "1"]\n[FEN "{fen}"]\n'
        f'[Termination "{termination}"]\n\n{moves} {result}\n\n'
    )


# Pair 1 (FEN_A): hce wins both. Pair 2 (FEN_B): hce wins one, draws one.
PAIR1 = [
    game(1, "hce", "material", "1-0", FEN_A, "1... Nc6 {+0.10/5 0.002s} 2. Nf3 {+0.45/5 0.001s}"),
    game(1, "material", "hce", "0-1", FEN_A, "1... d5 {0.00/5 0.003s} 2. exd5 {-0.30/4 0.001s}"),
]
PAIR2 = [
    game(2, "hce", "material", "1/2-1/2", FEN_B, "2. Nf3 {+0.20/5 0.002s} Nc6 {0.00/5 0.001s}"),
    game(2, "material", "hce", "0-1", FEN_B, "2. Nc3 {0.00/5 0.002s} Nf6 {+0.31/5 0.001s}"),
]
UNFINISHED = game(3, "hce", "material", "*", FEN_C, "1... e5 {+0.10/5 0.002s}", "unterminated")


def output(ptnml, llr=None, first="hce"):
    lines = [
        "--------------------------------------------------",
        f"Results of {first} vs material (25000 nodes, NULL, 16MB, book.epd):",
        "Elo: 338.04 +/- nan, nElo: 737.02 +/- 340.48",
        f"Ptnml(0-2): [{', '.join(map(str, ptnml))}], WL/DD Ratio: nan",
    ]
    if llr is not None:
        lines.append(f"LLR: {llr} (1.9%) (-2.94, 2.94) [0.00, 10.00]")
    lines.append("SPRT (0.00 - 10.00) completed - H1 was accepted")
    return "\n".join(lines) + "\n"


def log_line(thread, name, direction, text):
    return f"[Engine] [23:50:59.676523] <  0x{thread}>  {name} {direction} {text}"


def game_traffic(
    thread, name, evaluator, fen, plies, go="go nodes 25000", newgame=True, nodes=900, time=1
):
    """One game's traffic. `nodes` stands for the engine's search: engines that search alike report
    the same count. `time` varies between runs of the same search."""
    lines = [
        log_line(thread, name, "<---", f"setoption name Evaluator value {evaluator}"),
        log_line(thread, name, "<---", "setoption name Hash value 16"),
    ]
    if newgame:
        lines.append(log_line(thread, name, "<---", "ucinewgame"))
    lines.append(log_line(thread, name, "<---", "isready"))
    lines.append(log_line(thread, name, "--->", "readyok"))
    moves = []
    for i in range(plies):
        text = f"position fen {fen}" + (f" moves {' '.join(moves)}" if moves else "")
        lines.append(log_line(thread, name, "<---", text))
        lines.append(log_line(thread, name, "<---", go))
        info = f"info depth 5 score cp 10 nodes {nodes + i} time {time} nps {nodes // time} pv e2e4"
        lines.append(log_line(thread, name, "--->", info))
        lines.append(log_line(thread, name, "--->", "bestmove e2e4"))
        moves += ["e2e4", "e7e5"]
    return lines


TAGS = re.compile(r'\[(Round|White|Black|Result) "([^"]*)"\]')


def runner_lines(games, engine1="hce", started_only=(), reason="White mates"):
    """fastchess's Started/Finished lines for the PGN texts in `games`, in order.

    Game ids follow fastchess: game 2R - 1 of round R has engine 1 as White, game 2R the other
    colour. Ids in `started_only` get a Started line and no Finished line (running at the stop).
    """
    lines = []
    for text in games:
        tags = dict(TAGS.findall(text))
        rnd = int(tags["Round"])
        gid = 2 * rnd - 1 if tags["White"] == engine1 else 2 * rnd
        pair = f"({tags['White']} vs {tags['Black']})"
        lines.append(f"Started game {gid} of 40 {pair}")
        lines.append(f"Finished game {gid} {pair}: {tags['Result']} {{{reason}}}")
    for gid, white, black in started_only:
        lines.append(f"Started game {gid} of 40 ({white} vs {black})")
    return "\n".join(lines) + "\n"


UCI_OPTIONS = [
    "option name Hash type spin default 16 min 1 max 1024",
    "option name Evaluator type combo default HCE var HCE var Material",
]


def option_log(
    games=2, extra_sent=(), names=("hce", "material"), with_setoption=True, without_options=()
):
    """An engine log with each engine's uci replies and the options sent before each game.

    Engines named in `without_options` answer uci with uciok only."""
    lines = []
    for thread, name in zip(("b1", "b2"), names):
        lines.append(log_line(thread, name, "<---", "uci"))
        if name not in without_options:
            lines += [log_line(thread, name, "--->", o) for o in UCI_OPTIONS]
        lines.append(log_line(thread, name, "--->", "uciok"))
        evaluator = {"hce": "HCE", "material": "Material"}.get(name, "HCE")
        for _ in range(games if with_setoption else 0):
            lines.append(
                log_line(thread, name, "<---", f"setoption name Evaluator value {evaluator}")
            )
            lines.append(log_line(thread, name, "<---", "setoption name Hash value 16"))
    for name, text in extra_sent:
        lines.append(log_line("b9", name, "<---", text))
    return "\n".join(lines) + "\n"
