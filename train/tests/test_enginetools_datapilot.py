"""Tests for enginetools.datapilot: the offline audits and statistics of a pilot run."""

from __future__ import annotations

import json

import pytest

from enginetools import datapilot as dp
from enginetools.datacheck import Ply, Replay

WHITE, DRAW, BLACK = dp.WHITE_WINS, dp.DRAW, dp.BLACK_WINS


def game(
    scores_white: list[int],
    *,
    random_plies: int = 2,
    status: str = "finished",
    result: int | None = WHITE,
    end: str = "checkmate",
    index: int = 0,
    kept: set[int] | None = None,
    fallback: dict[int, int] | None = None,
) -> Replay:
    """A game of `random_plies` random plies then one searched ply per White score.

    Scores are stored from the side to move, as the replay text holds them. Plies in `kept` (by
    index from the start position) have the verdict kept; the others are filtered. `fallback` maps
    a ply index to the node count of its depth-1 fallback search; such a ply's label has depth 0,
    as in a run, where the fallback runs only when the label completed no iteration.
    """
    kept = kept or set()
    fallback = fallback or {}
    plies = [Ply(i, "a2a3", True, 0, 0, "early-ply", None) for i in range(random_plies)]
    for k, s in enumerate(scores_white):
        i = random_plies + k
        stm = s if i % 2 == 0 else -s
        verdict = "kept" if i in kept else "in-check"
        depth = 0 if i in fallback else 3
        plies.append(Ply(i, "a2a3", False, stm, depth, verdict, None, fallback.get(i, 0)))
    if status != "finished":
        result = None
    return Replay(index, status, result, plies, end)


def test_white_score_and_fullmove():
    assert dp.white_score(0, 30) == 30
    assert dp.white_score(3, 30) == -30
    assert [dp.fullmove(p) for p in (0, 1, 2, 57, 58)] == [1, 1, 2, 29, 30]


def test_win_rule_fires_before_the_move_after_n_large_scores():
    # Searched plies 2 to 7; after plies 3 to 6 score at least 600, the rule holds before ply 7.
    r = game([0, 700, 800, 900, 650, 700])
    assert dp.first_fire(r, dp.win_rule(600, 4)) == (7, WHITE)
    assert dp.first_fire(r, dp.win_rule(600, 5)) is None
    assert dp.first_fire(r, dp.win_rule(1000, 2)) is None


def test_win_rule_streak_resets_on_a_change_of_direction():
    r = game([-700, -800, 700, -900, -900], result=BLACK)
    assert dp.first_fire(r, dp.win_rule(600, 3)) is None
    assert dp.first_fire(r, dp.win_rule(600, 2)) == (4, BLACK)


def test_mate_scores_count_as_large():
    r = game([-31990, -31990, -31990, 0], result=BLACK)
    assert dp.first_fire(r, dp.win_rule(1500, 3)) == (5, BLACK)


def test_a_natural_ending_at_the_final_position_comes_first():
    # The rule would hold only at the final position: the finished game ended there anyway.
    finished = game([0, 700, 800, 900, 650])
    assert dp.first_fire(finished, dp.win_rule(600, 4)) is None
    # A capped game is ended by the rule there, before the move cap (game_end order).
    capped = game([0, 700, 800, 900, 650], status="move-cap", end="move-cap")
    assert dp.first_fire(capped, dp.win_rule(600, 4)) == (7, WHITE)


def test_random_plies_are_not_scores_and_an_odd_r_is_converted():
    # R = 3: ply 3 is Black's move; a Black score of -50 is +50 for White.
    r = game([50, 50, 50], random_plies=3)
    assert r.plies[3].score == -50
    assert dp.first_fire(r, dp.win_rule(50, 2)) == (5, WHITE)


def test_draw_rule_waits_for_the_move_number():
    r = game([5] * 70, result=DRAW, end="fifty-moves")
    # Full move 30 is ply 58; 56 scores are in by then.
    assert dp.first_fire(r, dp.draw_rule(30, 8, 10)) == (58, DRAW)
    assert dp.first_fire(r, dp.draw_rule(30, 8, 4)) is None
    assert dp.first_fire(r, dp.draw_rule(40, 8, 10)) is None  # ply 78 is past the end


def test_draw_rule_needs_every_recent_score_within_the_bound():
    scores = [5] * 55 + [40] + [5] * 14
    r = game(scores, result=DRAW)
    # Ply 57 scored 40, inside the window at ply 58; eight low scores follow from ply 58 on, so the
    # rule holds first before ply 66.
    assert r.plies[57].score == -40
    assert dp.first_fire(r, dp.draw_rule(30, 8, 10)) == (66, DRAW)
    assert dp.first_fire(r, dp.draw_rule(30, 8, 40)) == (58, DRAW)


def test_audit_counts_wrong_verdicts_capped_games_and_kept_plies():
    right = game([0, 700, 800, 900, 650, 700, 700], kept={3, 8}, index=0)
    wrong = game([0, 700, 800, 900, 650, 700], result=BLACK, kept={7}, index=1)
    capped = game([0, 700, 800, 900, 650, 700], status="move-cap", end="move-cap", kept={3, 6, 7})
    never = game([0, 0, 0, 0, 0, 0], index=3, kept={4})
    a = dp.audit([right, wrong, capped, never], dp.win_rule(600, 4))
    assert a.fires_finished == 2
    assert a.wrong_finished == 1
    assert a.fires_capped == 1
    # Fires before ply 7 in each: right has 9 plies, wrong and capped 8.
    assert a.plies_saved == 2 + 1 + 1
    # Kept plies at or after the firing point: ply 8 of right, ply 7 of wrong.
    assert a.kept_removed == 2
    # Kept plies of the capped game before the firing point: 3 and 6.
    assert a.kept_added == 2


def test_quantiles_are_nearest_rank():
    assert dp.quantiles([5, 1, 3, 2, 4]) == {"min": 1, "p25": 2, "median": 3, "p75": 4, "max": 5}
    assert dp.quantiles([7]) == {"min": 7, "p25": 7, "median": 7, "p75": 7, "max": 7}


@pytest.mark.parametrize(
    ("score", "bucket"),
    [(0, "0_to_49"), (-1, "-50_to_-1"), (49, "0_to_49"), (499, "450_to_499"), (500, "from_500"),
     (-500, "-500_to_-451"), (-501, "below_-500")],
)  # fmt: skip
def test_opening_bucket(score, bucket):
    assert dp.opening_bucket(score) == bucket


OPTIONS = {
    "nodes": 5000, "depth": 127, "hash_mb": 16, "random_plies": 2, "min_ply": 2,
    "balance_bound": 32000,
}  # fmt: skip


def journal(records: int, next_game: int, positions: int, **counts: int) -> dict[str, int]:
    base = {"next_game": next_game, "records": records, "positions": positions}
    return {**base, "fallbacks": 0, "fallback_max_nodes": 0, **counts}


def test_statistics_report_opening_depth_cap_and_results():
    games = [
        game([30, 0, 0], kept={3}, index=0),
        game([-120, 0, 0], kept={2, 4}, result=DRAW, end="repetition", index=1),
        game([0, 0, 0, 0], status="move-cap", end="move-cap", kept={3}, index=2),
        Replay(3, "opening-rejected", None, [], "-"),
    ]
    # Finished games searched 6 plies: 3 kept, 3 in check. Positions count the capped game too.
    counts = {"verdict_kept": 3, "verdict_in-check": 3, "games_move-cap": 1}
    lines, problems = dp.statistics(OPTIONS, journal(3, 4, 10, **counts), games, {})
    assert problems == []
    assert "journal_verdict_kept 3 fraction 0.5000" in lines
    assert "journal_verdict_in-check 3 fraction 0.5000" in lines
    assert "kept_depth_3 3" in lines
    assert "games 4" in lines
    assert "games_move-cap 1 fraction 0.2500" in lines
    assert "games_opening-rejected 1 fraction 0.2500" in lines
    assert "finished_white_wins 1 fraction 0.5000" in lines
    assert "finished_draws 1 fraction 0.5000" in lines
    assert "termination_checkmate 1" in lines
    assert "termination_move-cap 1" in lines
    # Ply 2 is White's: 30 and -120 from White, and 0 for the capped game.
    assert "opening_scores 3" in lines
    assert "opening_abs_above_100 1 fraction 0.3333" in lines
    assert "opening_white_-150_to_-101 1" in lines
    assert "searched_depth_3 10 fraction 1.0000" in lines
    assert "kept_plies_finished 3" in lines
    assert "kept_plies_capped_not_written 1" in lines


def test_statistics_report_a_missing_game_and_a_record_count_that_differs():
    games = [game([0, 0], kept={2}, index=0), game([0, 0], index=2)]
    _, problems = dp.statistics(OPTIONS, journal(2, 3, 4), games, {})
    assert len(problems) == 2
    assert "missing [1]" in problems[0]
    assert "journal records 2" in problems[1]


def test_statistics_report_counts_that_differ_from_the_journal():
    games = [game([0, 0], kept={2}, index=0)]
    counts = {"verdict_kept": 1, "verdict_in-check": 2, "games_finished": 2}
    _, problems = dp.statistics(OPTIONS, journal(1, 1, 2, **counts), games, {})
    assert len(problems) == 2
    assert "journal counts 2" in problems[0]
    assert "the journal's verdicts 3" in problems[1]


def test_fallbacks_count_finished_and_capped_games_and_agree_with_the_journal():
    games = [
        game([0, 0, 0], kept={2}, fallback={3: 5151}, index=0),
        game([0, 0, 0], status="move-cap", end="move-cap", fallback={3: 15404, 4: 7707}, index=1),
        Replay(2, "opening-rejected", None, [], "-"),
        game([0, 0], kept={2}, index=3),
    ]
    counts = {"verdict_kept": 2, "verdict_in-check": 3, "fallbacks": 3}
    lines, problems = dp.statistics(
        OPTIONS, journal(2, 4, 8, fallback_max_nodes=15404, **counts), games, {}
    )
    assert problems == []
    assert "journal_fallbacks 3" in lines
    assert "journal_fallback_max_nodes 15404" in lines
    # 8 searched plies (3 + 3 + 2); 3 played games, the rejected one cannot fall back.
    assert "fallbacks 3 fraction 0.3750" in lines
    assert "fallback_games 2 fraction 0.6667" in lines
    assert "fallback_nodes_min 5151" in lines
    assert "fallback_nodes_median 7707" in lines
    assert "fallback_nodes_max 15404" in lines
    assert "searched_depth_0 3 fraction 0.3750" in lines


def test_fallback_counts_that_differ_from_the_journal():
    games = [game([0, 0], kept={2}, fallback={3: 6000})]
    counts = {"verdict_kept": 1, "verdict_in-check": 1, "fallbacks": 2, "fallback_max_nodes": 9}
    _, problems = dp.statistics(OPTIONS, journal(1, 1, 3, **counts), games, {})
    assert problems == [
        "searched plies 2, the journal's positions 3",
        "1 fallbacks in the replays, the journal counts 2",
        "largest fallback 6000 nodes in the replays, the journal records 9",
    ]


def ply_with(r: Replay, index: int, **fields) -> Replay:
    plies = [p._replace(**fields) if p.index == index else p for p in r.plies]
    return Replay(r.index, r.status, r.result, plies, r.end)


@pytest.mark.parametrize(
    ("index", "fields"),
    [
        (3, {"depth": 0}),  # a depth-0 label that did not fall back
        (3, {"fallback_nodes": 5151}),  # a fallback after a label that completed depth 3
        (2, {"depth": 0, "fallback_nodes": 5151}),  # ply R reuses the balance search
        (1, {"fallback_nodes": 5151}),  # a random ply
    ],
)
def test_a_fallback_where_none_can_run_is_a_problem(index, fields):
    r = ply_with(game([0, 0, 0], kept={2}), index, **fields)
    fallbacks = 1 if fields.get("fallback_nodes") else 0
    counts = {"verdict_kept": 1, "verdict_in-check": 2, "fallbacks": fallbacks}
    counts["fallback_max_nodes"] = fields.get("fallback_nodes", 0)
    _, problems = dp.statistics(OPTIONS, journal(1, 1, 3, **counts), [r], {})
    assert len(problems) == 1
    assert problems[0].startswith(f"game 0 ply {index}: depth ")


def test_no_fallback_prints_no_node_quantiles():
    lines, problems = dp.statistics(OPTIONS, journal(1, 1, 1), [game([0], kept={2})], {})
    assert problems == []
    assert "fallbacks 0 fraction 0.0000" in lines
    assert "fallback_games 0 fraction 0.0000" in lines
    assert not any(line.startswith("fallback_nodes_") for line in lines)


def test_parse_counts_refuses_a_journal_without_the_fallback_counts():
    with pytest.raises(ValueError, match="version 1"):
        dp.parse_counts("datagen journal 1\nnext_game 1\nend\n")
    with pytest.raises(ValueError, match="no 'datagen journal 2' header"):
        dp.parse_counts("")
    counts = dp.parse_counts("datagen journal 2\nfallbacks 3\nfallback_max_nodes 15404\nend\n")
    assert counts == {"fallbacks": 3, "fallback_max_nodes": 15404}


def test_opening_score_at_an_odd_r_is_converted_to_white():
    # R = 3: ply 3 is Black's; +80 for White is stored as -80 for Black.
    options = dict(OPTIONS, random_plies=3, min_ply=3)
    r = game([80, 0], random_plies=3, kept={4})
    assert r.plies[3].score == -80
    lines, problems = dp.statistics(options, journal(1, 1, 2), [r], {})
    assert problems == []
    assert "opening_white_50_to_99 1" in lines


def test_random_plies_are_skipped_by_the_rules():
    # Counted as scores of 0, the two random plies would satisfy this draw rule before ply 2.
    r = game([500, 5, 5])
    assert dp.first_fire(r, dp.draw_rule(1, 2, 10)) is None


def test_duplicate_fraction_comes_from_the_datacheck_output():
    text = "records 200\nduplicate_keys_within_shards 3\nengine datacheck: pass\n"
    values = dp.parse_datacheck(text)
    lines, _ = dp.statistics(OPTIONS, journal(1, 1, 1), [game([0], kept={2})], values)
    assert "duplicate_keys_within_shards 3 fraction 0.0150" in lines


def test_main_reads_the_run_and_the_saved_replays(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps(OPTIONS))
    (run / "journal").write_text(
        "datagen journal 2\nnext_game 1\npositions 2\nfallbacks 1\nfallback_max_nodes 5151\n"
        "verdict kept 1\nverdict no-depth 1\nrecords 1\nend\n"
    )
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "game-00000000.txt").write_text(
        "game 0 status finished end checkmate result 2 plies 4 records 1\n"
        "ply 0 e2e4 random score 0 depth 0 verdict early-ply fallback 0\n"
        "ply 1 e7e5 random score 0 depth 0 verdict early-ply fallback 0\n"
        "ply 2 g1f3 searched score 31 depth 3 verdict kept fallback 0\n"
        f"record {'00' * 32}\n"
        "ply 3 b8c6 searched score 0 depth 0 verdict no-depth fallback 5151\n"
    )
    assert dp.main([str(run), "--replays", str(replays)]) == 0
    out = capsys.readouterr().out
    assert "opening_white_0_to_49 1" in out
    assert "journal_verdict_kept 1 fraction 0.5000" in out
    assert "fallbacks 1 fraction 0.5000" in out
    assert "fallback_nodes_max 5151" in out
    assert out.endswith("datapilot: pass\n")


def test_bound_counts_reject_above_the_bound_and_keep_at_it():
    # The engine keeps an opening when |score| <= bound (src/datagen/game.cpp), so a score equal
    # to the bound is kept and one above it rejected. Mate scores are counted on their own line.
    # 31871 is not a mate score and -31872 is (is_mate_score: |s| >= 32000 - 128).
    opening = [100, -100, 101, -150, 0, 31871, -31872]
    lines = dp.bound_counts(opening, (100, 150, 32000))
    assert lines == [
        "bound_openings 7",
        "bound_mate_scores 1",
        "bound_100_rejected 4 fraction 0.5714",
        "bound_150_rejected 2 fraction 0.2857",
        "bound_32000_rejected 0 fraction 0.0000",
    ]


def test_statistics_prints_bound_counts_only_when_asked():
    games = [game([30, 0], index=0), game([-120, 0], index=1)]
    counts = {"verdict_in-check": 4}
    plain, _ = dp.statistics(OPTIONS, journal(0, 2, 4, **counts), games, {})
    assert not any(line.startswith("bound_") for line in plain)
    asked, problems = dp.statistics(OPTIONS, journal(0, 2, 4, **counts), games, {}, bounds=(100,))
    assert problems == []
    assert f"bound_run_bound {OPTIONS['balance_bound']}" in asked
    assert "bound_openings 2" in asked
    assert "bound_100_rejected 1 fraction 0.5000" in asked


@pytest.mark.parametrize("text", ["", "100,x", "100,-5", "200,100", "100,100", "\u00b2", "1\u0663"])
def test_bounds_argument_must_be_increasing_non_negative_integers(text, capsys):
    with pytest.raises(SystemExit):
        dp.main(["run", "--replays", "r", "--bounds", text])
    assert "--bounds takes increasing non-negative integers" in capsys.readouterr().err
