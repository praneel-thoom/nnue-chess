import pytest

from enginetools.b2 import parse_bench, parse_info, power_source, refuse_on_battery, summary

AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t19%; charging; (no estimate) present: true"
BATTERY = (
    "Now drawing from 'Battery Power'\n"
    " -InternalBattery-0 (id=1)\t19%; discharging; 3:55 remaining present: true"
)


def test_power_source():
    assert power_source(AC) == "AC Power"
    assert power_source(BATTERY) == "Battery Power"
    assert power_source("") == "unknown"


def test_refuses_on_battery_only():
    refuse_on_battery(AC, "before the runs")
    refuse_on_battery("", "before the runs")
    with pytest.raises(SystemExit, match="Battery Power before the runs"):
        refuse_on_battery(BATTERY, "before the runs")


def test_parse_info():
    assert parse_info("info depth 7 score cp 20 nodes 1234 nps 5 time 56 pv e2e4") == (1234, 56)
    assert parse_info("info string hello") is None
    assert parse_info("bestmove e2e4") is None


def test_parse_bench():
    text = (
        "bench 1/16 depth 7 nodes 250168 score cp 22 bestmove b1c3 fen "
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n"
        "total nodes 250168\n"
    )
    (pos,) = parse_bench(text)
    assert (pos.depth, pos.nodes) == (7, 250168)
    assert pos.fen.startswith("rnbqkbnr/")


def test_summary_median_and_iqr():
    med, q1, q3, iqr = summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (med, q1, q3, iqr) == (3.0, 2.0, 4.0, 2.0)
