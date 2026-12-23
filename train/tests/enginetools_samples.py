"""Hand-written fastchess-style PGN, log and output samples for the enginetools tests."""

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
        "Started game 1 of 4 (hce vs material)",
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


def game_traffic(thread, name, evaluator, fen, plies, go="go nodes 25000", newgame=True):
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
        lines.append(log_line(thread, name, "--->", "bestmove e2e4"))
        moves += ["e2e4", "e7e5"]
    return lines
