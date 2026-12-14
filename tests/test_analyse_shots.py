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


# ---- the second session: the rows of 14 December 2026, its meter log and the bare card readings ----

V2 = an.load("results/results_shots_v2.csv")
LOG = "results/meter_logs/h2_shots_20261214T054701Z.csv"
BARE = "docs/evidence/2026-12-14-rtx4090/bare_idle_check.csv"


def test_the_second_session_rows_are_complete_and_consistent():
    from epr import run_h2_shots as rs
    assert list(V2[0]) == rs.COLUMNS and len(V2) == 90
    wins = an.windows(V2)
    assert len(wins) == 18 and all(sum(r["window_id"] == w for r in V2) == 5 for w in {r["window_id"] for r in V2})
    order = [(w["round"], round(w["tolerance_ha"] * 1000, 3)) for w in wins]
    assert order == [(n, t) for n in range(1, 7) for t in rs.round_order([5.0, 1.6, 0.5], n)]
    assert len({tuple(t for n, t in order if n == k) for k in range(1, 7)}) == 6      # six rounds, six orders
    for r in V2:
        assert int(r["shots_total"]) == 2 * (1024 * int(r["evals_coarse"]) + int(r["shots_fine"]) * int(r["evals_fine"]))
        assert float(r["joules"]) == pytest.approx(float(r["window_watts"]) * float(r["seconds"]), abs=0.06)
        assert r["power_field"] == "instant" and r["meter"] == "nvml_gpu_board_own_process"
        assert (r["qiskit"], r["qiskit_aer"], r["machine"]) == ("1.4.6", "0.18.4", "NVIDIA GeForce RTX 4090")
        assert float(r["energy_exact_ha"]) >= an.EXACT - 1e-9


def test_the_second_session_summary_matches_the_quoted_table():
    s = an.summary(V2)
    assert [(x["runs"], x["correct"], x["accepted"]) for x in s] == [(30, 30, 25), (30, 30, 28), (30, 30, 25)]
    assert [round(x["median_shots"]) for x in s] == [267086, 2333696, 24192996]
    assert [round(x["median_seconds"], 3) for x in s] == [0.291, 1.011, 2.727]
    assert [round(x["joules_per_correct"], 2) for x in s] == [16.68, 57.32, 149.90]
    assert [round(x["joules_net_per_correct"], 2) for x in s] == [0.15, 0.39, 4.14]
    assert [round(x["joules_per_accepted"], 2) for x in s] == [20.02, 61.42, 179.88]
    assert [round(x["joules_net_per_accepted"], 2) for x in s] == [0.18, 0.42, 4.97]
    assert [round(x["run_watts"], 1) for x in s] == [51.9, 51.8, 52.8]
    assert sum(x["optimiser_below_ground"] for x in s) == 84 and [x["second_attempts"] for x in s] == [2, 3, 1]
    first = an.summary(ROWS)
    assert [round(a["joules_per_correct"] / b["joules_per_correct"], 1) for a, b in zip(first, s)] == [7.5, 5.7, 5.3]
    assert [round(a["median_seconds"] / b["median_seconds"], 1) for a, b in zip(first, s)] == [7.2, 5.2, 4.7]
    assert [round(x["joules_per_accepted"] / x["joules_per_correct"], 2) for x in s] == [1.2, 1.07, 1.2]


def test_the_second_session_windows_match_what_is_said_of_them():
    wins = an.windows(V2)
    idle = [w["idle_watts"] for w in wins]
    assert (round(min(idle), 2), round(max(idle), 2)) == (51.09, 51.69)
    assert round(float(an.np.std(idle)), 2) == 0.18 and round(float(an.np.mean(idle)), 2) == 51.42
    span = lambda tol, key: (round(min(w[key] for w in wins if w["tolerance_ha"] == tol), 2),
                             round(max(w[key] for w in wins if w["tolerance_ha"] == tol), 2))
    assert span(0.005, "added_watts") == (-0.11, 0.96) and span(0.0016, "added_watts") == (0.0, 0.68)
    assert span(0.0005, "added_watts") == (1.06, 1.78)
    assert span(0.005, "window_seconds") == (1.17, 2.24)
    watts = [w["window_watts"] for w in wins]
    assert (round(min(watts), 1), round(max(watts), 1)) == (51.4, 53.1)
    gap = lambda tol: round(max(abs(w["usage_gap_watts"]) for w in wins if w["tolerance_ha"] == tol), 2)
    assert (gap(0.005), gap(0.0016), gap(0.0005)) == (0.5, 0.22, 0.16)
    temps = [w["idle_temp_c"] for w in wins] + [w["window_temp_c"] for w in wins]
    assert (round(min(temps)), round(max(temps))) == (34, 39)
    assert an.windows(ROWS) is None


def test_the_second_session_time_split_and_error_bars_match_what_is_said():
    st = an.stage_times(V2)
    assert [round(st[t]["coarse"] * 1000, 1) for t in (0.005, 0.0016, 0.0005)] == [6.3, 11.3, 7.5]
    fine = [st[t]["fine"] for t in (0.005, 0.0016, 0.0005)]
    assert [round(f * 1000, 1) for f in fine] == [9.3, 45.4, 147.4]
    assert [round(st[t]["inside_evaluations"] * 100) for t in (0.005, 0.0016, 0.0005)] == [94, 98, 99]
    assert round((fine[1] - fine[0]) / (2 * (65536 - 6711)) * 1e6, 2) == 0.31
    assert round((fine[2] - fine[1]) / (2 * (671089 - 65536)) * 1e6, 3) == 0.084
    fit = an.time_fit(V2)
    assert (fit["runs_used"], fit["runs_left_out"]) == (90, 0)
    assert round(fit["seconds_per_evaluation"] * 1000, 1) == 14.3 and round(fit["seconds_per_shot"] * 1e6, 3) == 0.096
    assert round(fit["r_squared"], 2) == 0.92
    assert (round(fit["medians"][0.005]["predicted"], 2), round(fit["medians"][0.005]["measured"], 2)) == (0.57, 0.29)
    assert an.error_bar_coverage(V2) == dict(runs=90, within_one=62, within_two=85)
    assert an.error_bar_coverage(ROWS) is None
    assert an.round_seconds(V2) == 30 and an.round_seconds(ROWS) == 82
    assert sum(r["sampled_correct"] == "False" and r["correct"] == "True" for r in V2) == 12


def test_the_meter_logs_match_what_is_said_of_them(capsys):
    m = an.meter_log(LOG)
    assert m["readings"] == 14811 and round(m["seconds"], 1) == 312.5 and round(m["per_second"], 1) == 47.4
    assert round(m["longest_gap"] * 1000) == 80 and m["blank_instant"] == 0 and m["blank_usage"] == 0
    assert m["usage_equals_average"] == 14810
    assert round(m["instant_change_gap"] * 1000) == 508 and round(m["usage_change_gap"] * 1000) == 508
    assert round(m["per_second"] * m["instant_change_gap"]) == 24
    instant = [float(line.split(",")[2]) for line in open(LOG) if line[:1].isdigit()]
    assert (min(instant[:23]), max(instant[:23])) == (14.279, 14.981)        # the bare card, before the first run
    assert (min(instant[23:]), max(instant[23:])) == (49.792, 54.266)        # the card held open by the runner
    b = an.meter_log(BARE)
    assert b["readings"] == 248 and round(b["seconds"]) == 5 and round(b["instant_mean"], 1) == 14.6
    assert round(b["usage_mean"], 1) == 14.6 and b["usage_equals_average"] == 248
    assert round(b["instant_change_gap"]) == 1
    assert round(an.np.mean([w["idle_watts"] for w in an.windows(V2)]) - b["instant_mean"], 1) == 36.8
    an.main([ "results/results_shots_v2.csv", "--meter-log", LOG])
    out = capsys.readouterr().out
    assert "14811 readings over 312.5 s" in out and "62 of 90; within two: 85" in out and "18 windows" in out
