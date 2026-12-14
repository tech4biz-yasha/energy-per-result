"""The figures the README quotes for the first shot-drawing rows are the ones the analysis script rebuilds."""
import pytest

from epr import analyse_shots as an

ROWS = an.load("results/results_shots.csv")


def test_the_summary_matches_the_quoted_table():
    five, chem, half = an.summary(ROWS)
    assert [s["tolerance_ha"] for s in (five, chem, half)] == [0.005, 0.0016, 0.0005]
    assert [(s["runs"], s["correct"], s["accepted"]) for s in (five, chem, half)] == [(30, 30, 27), (30, 30, 28), (30, 30, 27)]
    assert [round(s["joules_per_correct"], 2) for s in (five, chem, half)] == [124.65, 327.99, 793.20]
    assert [round(s["joules_net_per_correct"], 2) for s in (five, chem, half)] == [2.73, 11.12, 41.22]
    assert [round(s["joules_per_accepted"], 2) for s in (five, chem, half)] == [138.50, 351.42, 881.33]
    assert [round(s["joules_net_per_accepted"], 2) for s in (five, chem, half)] == [3.04, 11.92, 45.80]
    assert sum(s["optimiser_below_ground"] for s in (five, chem, half)) == 87
    assert [s["second_attempts"] for s in (five, chem, half)] == [0, 1, 0]


def test_evaluations_are_worked_back_from_the_shot_total_only_when_it_settles_them():
    known = [an.evaluations(r) for r in ROWS]
    assert sum(k is None for k in known) == 1
    odd = ROWS[known.index(None)]
    assert odd["restarts"] == "2" and odd["tolerance_ha"] == "0.0016"
    for r, k in zip(ROWS, known):
        if k:
            assert 2 * (1024 * k[0] + int(r["shots_fine"]) * k[1]) == int(r["shots_total"])
    totals = [sum(k) for k in known if k]
    assert (min(totals), max(totals)) == (28, 44)
    recorded = dict(ROWS[0], evals_coarse="7", evals_fine="9")       # a row that records them is read as written
    assert an.evaluations(recorded) == (7, 9)


def test_the_time_fit_matches_the_quoted_split():
    fit = an.time_fit(ROWS)
    assert (fit["runs_used"], fit["runs_left_out"]) == (89, 1)
    assert fit["seconds_per_evaluation"] == pytest.approx(0.0890, abs=0.0005)
    assert fit["seconds_per_evaluation_se"] == pytest.approx(0.0052, abs=0.0005)
    assert fit["seconds_per_shot"] * 1e6 == pytest.approx(0.438, abs=0.005)
    assert fit["seconds_per_shot_se"] * 1e6 == pytest.approx(0.014, abs=0.002)
    assert fit["r_squared"] == pytest.approx(0.913, abs=0.002)
    m = fit["medians"]
    assert [round(m[t]["predicted"], 2) for t in (0.005, 0.0016, 0.0005)] == [3.45, 4.11, 12.84]
    assert [round(m[t]["measured"], 2) for t in (0.005, 0.0016, 0.0005)] == [2.10, 5.19, 12.70]
    assert [round(m[t]["shot_share"] * 100) for t in (0.005, 0.0016, 0.0005)] == [4, 24, 75]


def test_stage_times_need_the_columns_that_record_them(capsys):
    assert an.stage_times(ROWS) is None
    rows = [dict(tolerance_ha="0.005", shots_fine="6711", seconds="2.0", evals_coarse="10", evals_fine="5",
                 seconds_coarse="0.5", seconds_fine="1.0")]
    st = an.stage_times(rows)[0.005]
    assert st["coarse"] == 0.05 and st["fine"] == 0.2 and st["inside_evaluations"] == 0.75
    an.main(["results/results_shots.csv"])
    out = capsys.readouterr().out
    assert "J per accepted result 138.5035" in out and "89.0 ms per evaluation" in out
