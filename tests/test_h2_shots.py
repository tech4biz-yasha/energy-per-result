"""The shot-drawing runner: the energy really comes from counts, the shots it reports were drawn, the tolerance rule,
the row format, and the fact about the first runner's estimator that the README states."""
import csv

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qiskit_aer.primitives import EstimatorV2

from epr import run_h2_shots as rs
from epr.run_h2 import H2, EXACT, h2_ansatz, SHOTS_COARSE


def exact_counts(theta, x_basis, scale=10 ** 12):
    """Counts in exact proportion to the outcome probabilities, so the formula is tested with no shot noise."""
    qc = h2_ansatz().assign_parameters([theta])
    if x_basis:
        qc.h([0, 1])
    return {b: p * scale for b, p in Statevector(qc).probabilities_dict().items()}


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.7, 3.1, 4.4, 6.0597])
def test_energy_from_counts_matches_the_exact_energy(theta):
    task = rs.ShotH2(seed=1)
    got = rs.energy_from_counts(exact_counts(theta, False), exact_counts(theta, True))
    assert abs(got - task.exact(theta)) < 1e-9


def test_energy_from_counts_reads_each_qubit_from_the_right_bit():
    # |q1 q0> = |01>: Z on qubit 0 is -1, Z on qubit 1 is +1, ZZ is -1. With XX at zero the energy is fixed by those.
    c = rs.COEFF
    got = rs.energy_from_counts({"01": 100}, {"00": 50, "01": 50})
    assert got == pytest.approx(c["II"] - c["IZ"] + c["ZI"] - c["ZZ"])


def test_a_sampled_energy_is_within_its_shot_noise_of_the_exact_one():
    task = rs.ShotH2(seed=3)
    for theta in (1.0, 6.0597):
        assert abs(task.sampled(theta, 400_000) - task.exact(theta)) < 0.004      # several standard errors


def test_every_reported_shot_was_drawn():
    task = rs.ShotH2(seed=5)
    task.sampled(0.4, 1234)
    assert task.shots == 2 * 1234
    bound = [c.assign_parameters({task.theta: 0.4}) for c in (task.z, task.x)]
    result = task.sim.run(bound, shots=1234, seed_simulator=1).result()
    assert sum(result.get_counts(0).values()) == 1234 and sum(result.get_counts(1).values()) == 1234


def test_fine_shots_follow_the_square_of_the_tolerance():
    assert [rs.fine_shots(t / 1000) for t in rs.TOLERANCES_MHA] == [6711, 65536, 671089]


def test_a_run_reports_three_energies_and_counts_its_shots():
    task = rs.ShotH2(seed=11)
    r = task.run(0.005)
    assert r["correct"] and r["abs_error_exact"] <= 0.005
    assert r["energy_exact"] >= EXACT - 1e-9                       # the exact energy can never be below the ground state
    assert r["abs_error_sampled"] == pytest.approx(abs(r["energy_sampled"] - EXACT))
    assert r["shots_fine"] == 6711 and r["shots_total"] == task.shots
    # every evaluation is two bases at the coarse or the fine count, so the total is a sum of those two sizes
    left = r["shots_total"] // 2
    assert any((left - 6711 * k) >= 0 and (left - 6711 * k) % SHOTS_COARSE == 0 for k in range(1, left // 6711 + 1))


def test_a_dry_window_writes_nothing_and_a_row_matches_the_header(tmp_path, capsys):
    out = tmp_path / "rows.csv"
    rs.main(["--runs", "2", "--tolerance-mha", "5", "--dry-run", "--seed", "2", "--out", str(out)])
    assert not out.exists() and "dry run" in capsys.readouterr().out
    task = rs.ShotH2(seed=2)
    results, w = rs.window(task, 2, 0.005, 0, True)
    a = type("A", (), {"runs": 2})()
    line = rs.row(results[0], w, a, "abc", "aer_shots_cpu", 0.005)
    assert len(line) == len(rs.COLUMNS)
    record = dict(zip(rs.COLUMNS, line))
    assert record["task"] == "h2_vqe_shots" and record["joules"] == "" and record["meter"] is None
    assert record["window_runs"] == 2 and record["shots_fine"] == 6711
    s = rs.summarise(results, 0.005)
    assert s["runs"] == 2 and "joules_per_correct" not in s


def test_summary_divides_all_the_energy_by_the_correct_results():
    runs = [dict(correct=True, sampled_correct=True, shots_total=10, seconds=1.0, joules=2.0, joules_net=1.0),
            dict(correct=False, sampled_correct=False, shots_total=30, seconds=3.0, joules=6.0, joules_net=3.0)]
    s = rs.summarise(runs, 0.0016)
    assert s["correct"] == 1 and s["joules_per_correct"] == 8.0 and s["joules_net_per_correct"] == 4.0


def test_total_energy_adds_the_nuclear_repulsion():
    assert rs.NUCLEAR_REPULSION == pytest.approx(1 / (0.735 / 0.529177210903), abs=1e-9)
    assert rs.TOTAL_EXACT == pytest.approx(-1.137306, abs=1e-6)


def test_the_first_runners_estimator_draws_no_shots():
    """Aer's EstimatorV2 returns the exact expectation value plus Gaussian noise of the requested precision. At a
    precision of 1e-9, which would need about 1e18 shots, it returns at once and agrees with the exact energy."""
    task = rs.ShotH2(seed=1)
    value = float(EstimatorV2().run([(h2_ansatz(), H2, [1.3])], precision=1e-9).result()[0].data.evs)
    assert abs(value - task.exact(1.3)) < 1e-6


class SteadyMeter(rs.make_meter.__globals__["MeterBase"]):
    """A stand-in meter that reports a fixed power every 5 ms, to test the window arithmetic without hardware."""
    name = "steady_test_meter"
    watts = 50.0
    def _loop(self):
        import time
        while not self._stop.is_set():
            self._add(self.watts); time.sleep(0.005)


def test_a_metered_window_writes_one_row_per_run_with_window_power(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rs, "make_meter", SteadyMeter)
    out = tmp_path / "rows.csv"
    rs.main(["--runs", "3", "--tolerance-mha", "5", "--idle-seconds", "0.3", "--seed", "4", "--meter", "in-process", "--out", str(out)])
    rs.main(["--runs", "2", "--tolerance-mha", "5", "--idle-seconds", "0.3", "--seed", "4", "--meter", "in-process", "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 5 and list(rows[0]) == rs.COLUMNS                 # one header, appended across invocations
    assert len({r["window_id"] for r in rows}) == 2 and [r["window_runs"] for r in rows] == ["3"] * 3 + ["2"] * 2
    for r in rows:
        assert r["meter"] == "steady_test_meter" and r["task"] == "h2_vqe_shots" and r["backend"] == "aer_shots_cpu"
        assert float(r["window_watts"]) == pytest.approx(50.0, abs=0.01)
        assert float(r["idle_watts"]) == pytest.approx(50.0, abs=0.01)
        assert float(r["joules"]) == pytest.approx(50.0 * float(r["seconds"]), rel=0.01)
        assert abs(float(r["joules_net"])) < 0.01 * float(r["joules"]) + 1e-3
        assert int(r["window_samples"]) > 5 and r["correct"] in ("True", "False")
    assert "J per correct result" in capsys.readouterr().out


def test_the_window_reading_stops_when_the_runs_stop(monkeypatch):
    """The meter keeps sampling for a moment while it closes. Power in that moment must not enter the window."""
    class TailMeter(SteadyMeter):
        def __exit__(self, *a):
            self.watts = 5000.0                                   # anything read after the runs end would show up
            return super().__exit__(*a)
    monkeypatch.setattr(rs, "make_meter", TailMeter)
    results, w = rs.window(rs.ShotH2(seed=6), 2, 0.005, 0.2, False)
    assert w["window_watts"] == pytest.approx(50.0, abs=0.01) and w["idle_watts"] == pytest.approx(50.0, abs=0.01)


def test_the_worked_out_shot_noise_matches_drawn_shots():
    task = rs.ShotH2(seed=9)
    for theta in (1.0, 6.0597):
        drawn = np.std([task.sampled(theta, 4096) for _ in range(400)])
        assert drawn == pytest.approx(rs.shot_standard_error(theta, 4096), rel=0.15)
    # near the ground state the real shot noise is well under the 1 / sqrt(shots) the first runner's estimator adds
    assert rs.shot_standard_error(6.0597, 65536) < 0.3 / np.sqrt(65536)


# ---- the error bar, the evaluation counts, accepted results, interleaving and the meter in its own process ----

import os, sys, time

FAKES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakes")


def test_the_error_bar_from_counts_matches_the_worked_out_shot_noise():
    for theta in (1.0, 6.0597):
        bar = rs.standard_error_from_counts(exact_counts(theta, False, 4096), exact_counts(theta, True, 4096))
        assert bar == pytest.approx(rs.shot_standard_error(theta, 4096), rel=1e-9)
    task = rs.ShotH2(seed=13)
    energy, bar = task.sampled(6.0597, 65536, with_error=True)
    assert bar == pytest.approx(rs.shot_standard_error(6.0597, 65536), rel=0.05)
    assert abs(energy - task.exact(6.0597)) < 5 * bar


def test_asking_for_the_error_bar_does_not_change_the_draws():
    a, b = rs.ShotH2(seed=21), rs.ShotH2(seed=21)
    assert a.sampled(0.7, 2000) == b.sampled(0.7, 2000, with_error=True)[0]
    assert a.sampled(0.9, 2000) == b.sampled(0.9, 2000)


def test_a_run_counts_its_evaluations_and_their_time():
    task = rs.ShotH2(seed=11)
    t = time.perf_counter()
    r = task.run(0.005)
    seconds = time.perf_counter() - t
    assert r["evals_coarse"] >= 2 and r["evals_fine"] >= 2 + r["restarts"] - 1
    assert r["shots_total"] == 2 * (SHOTS_COARSE * r["evals_coarse"] + 6711 * r["evals_fine"])
    assert 0 < r["seconds_coarse"] and 0 < r["seconds_fine"] and r["seconds_coarse"] + r["seconds_fine"] <= seconds
    assert 0 < r["energy_sampled_se"] < 0.005
    again = task.run(0.005)                                        # the counts are per run, not running totals
    assert again["shots_total"] == 2 * (SHOTS_COARSE * again["evals_coarse"] + 6711 * again["evals_fine"])


def test_summary_counts_accepted_results_by_the_runs_own_estimate():
    runs = [dict(correct=True, sampled_correct=True, shots_total=10, seconds=1.0, joules=2.0, joules_net=1.0),
            dict(correct=True, sampled_correct=False, shots_total=30, seconds=3.0, joules=6.0, joules_net=3.0)]
    s = rs.summarise(runs, 0.0016)
    assert s["joules_per_correct"] == 4.0 and s["joules_per_accepted"] == 8.0 and s["joules_net_per_accepted"] == 4.0
    none = rs.summarise([dict(runs[1])], 0.0016)
    assert "joules_per_accepted" not in none and none["joules_per_correct"] == 6.0


def test_integration_weights_each_reading_by_the_time_it_held():
    samples = [(0.0, 10.0), (1.0, 10.0), (2.0, 30.0), (2.5, 30.0), (4.0, 30.0), (9.0, 500.0)]
    joules, span, n = rs.integrate(samples, 0.0, 4.0)
    assert (joules, span, n) == (10.0 + 10.0 + 15.0 + 45.0, 4.0, 5)
    assert rs.integrate(samples, 1.5, 3.0) == (15.0, 0.5, 2)       # only the readings inside the window count
    assert rs.integrate(samples, 5.0, 6.0) == (0, 0.0, 0)
    assert rs.integrate([(0.0, None), (1.0, 20.0), (2.0, 20.0)], 0.0, 2.0) == (20.0, 1.0, 2)


def with_fake_gpu(monkeypatch, **env):
    monkeypatch.setenv("PYTHONPATH", FAKES + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_the_meter_process_writes_timestamped_readings(tmp_path, monkeypatch):
    with_fake_gpu(monkeypatch, FAKE_NVML_USAGE_W="61.5", FAKE_NVML_INSTANT_W="83.25", FAKE_NVML_TEMP_C="44")
    log = tmp_path / "meter.csv"
    m = rs.OwnProcessMeter(str(log), interval=0.005)
    try:
        r = m.read(lambda: time.sleep(0.4))
    finally:
        m.close()
    assert m.proc.poll() is not None                               # the meter process has stopped
    assert r["meter"] == "nvml_gpu_board_own_process" and r["machine"] == "Stand-in GPU" and r["power_field"] == "instant"
    assert r["watts"] == pytest.approx(83.25) and r["watts_usage"] == pytest.approx(61.5) and r["temp_c"] == 44
    assert 0.3 < r["seconds"] < 5 and r["samples"] > 10
    lines = log.read_text().splitlines()
    assert lines[0] == "# gpu=Stand-in GPU" and lines[1] == "time_s,usage_w,instant_w,average_w,temp_c,field_us"
    first = lines[2].split(",")
    assert abs(float(first[0]) - time.time()) < 60 and first[1:] == ["61.5", "83.25", "70.0", "44.0", "1234567"]


def test_the_meter_process_falls_back_to_the_usage_reading(tmp_path, monkeypatch):
    with_fake_gpu(monkeypatch, FAKE_NVML_NO_FIELDS="1", FAKE_NVML_USAGE_W="55")
    m = rs.OwnProcessMeter(str(tmp_path / "meter.csv"), interval=0.005)
    try:
        r = m.read(lambda: time.sleep(0.2))
    finally:
        m.close()
    assert r["power_field"] == "usage" and r["watts"] == pytest.approx(55.0)
    assert (tmp_path / "meter.csv").read_text().splitlines()[2].split(",")[2:4] == ["", ""]


def test_a_reading_holds_only_what_the_meter_saw_between_its_two_times(tmp_path, monkeypatch):
    level = tmp_path / "watts.txt"
    level.write_text("50")
    with_fake_gpu(monkeypatch, FAKE_NVML_INSTANT_FILE=str(level))
    m = rs.OwnProcessMeter(str(tmp_path / "meter.csv"), interval=0.005)
    try:
        idle = m.read(lambda: time.sleep(0.4))
        level.write_text("150"); time.sleep(0.2)                    # the power steps up between the two readings
        busy = m.read(lambda: time.sleep(0.4))
        level.write_text("20"); time.sleep(0.2)
        after = m.read(lambda: time.sleep(0.4))
    finally:
        m.close()
    assert idle["watts"] == pytest.approx(50.0) and busy["watts"] == pytest.approx(150.0)
    assert after["watts"] == pytest.approx(20.0)


def test_a_slow_driver_gives_fewer_readings_and_the_same_power(tmp_path, monkeypatch):
    with_fake_gpu(monkeypatch, FAKE_NVML_DELAY_S="0.15", FAKE_NVML_INSTANT_W="90")
    m = rs.OwnProcessMeter(str(tmp_path / "meter.csv"), interval=0.02)
    try:
        r = m.read(lambda: time.sleep(1.2))
    finally:
        m.close()
    assert 2 <= r["samples"] <= 9 and r["watts"] == pytest.approx(90.0) and 0.5 < r["seconds"] <= 1.3


def test_a_meter_that_dies_stops_the_run_with_its_reason(tmp_path, monkeypatch):
    with_fake_gpu(monkeypatch)
    m = rs.OwnProcessMeter(str(tmp_path / "meter.csv"), interval=0.005)
    m.proc.kill(); m.proc.wait()
    with pytest.raises(SystemExit) as stop:
        m.read(lambda: time.sleep(0.2))
    assert "the meter process stopped writing" in str(stop.value)


def test_readings_of_an_earlier_session_are_never_used(tmp_path, monkeypatch):
    with_fake_gpu(monkeypatch, FAKE_NVML_INSTANT_W="80")
    log = tmp_path / "meter.csv"
    old = "# gpu=Old GPU\ntime_s,usage_w,instant_w,average_w,temp_c,field_us\n" + "".join(
        f"{time.time() + i:.4f},999.0,999.0,999.0,99.0,1\n" for i in range(2000))
    log.write_text(old)
    m = rs.OwnProcessMeter(str(log), interval=0.005)
    try:
        r = m.read(lambda: time.sleep(0.3))
    finally:
        m.close()
    assert r["machine"] == "Stand-in GPU" and r["watts"] == pytest.approx(80.0) and r["temp_c"] == 41
    assert "999.0" not in log.read_text()


def test_the_field_reader_reads_a_real_nvml_value_structure():
    """The meter script against the structure the real NVML bindings return, when they are installed."""
    real = pytest.importorskip("pynvml")
    if not hasattr(real, "c_nvmlFieldValue_t"):
        pytest.skip("the stand-in bindings are loaded, not the real ones")
    from epr import gpu_meter
    v = real.c_nvmlFieldValue_t()
    v.nvmlReturn, v.valueType, v.timestamp = real.NVML_SUCCESS, real.NVML_VALUE_TYPE_UNSIGNED_INT, 42
    v.value.uiVal = 61234
    assert gpu_meter.field_number(real, v) == 61234
    class Bindings:
        NVML_SUCCESS, NVML_VALUE_TYPE_UNSIGNED_INT = real.NVML_SUCCESS, real.NVML_VALUE_TYPE_UNSIGNED_INT
        @staticmethod
        def nvmlDeviceGetFieldValues(handle, ids):
            odd = real.c_nvmlFieldValue_t(); odd.nvmlReturn, odd.valueType = real.NVML_SUCCESS, 77
            return [v, odd]
    assert gpu_meter.read_fields(Bindings, None, [186, 185]) == ([61234, None], 42)
    assert gpu_meter.read_fields(Bindings, None, [None, None]) == ([None, None], None)


def test_a_missing_meter_stops_the_run_with_its_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))                # no NVML bindings to be found here
    monkeypatch.setattr(rs, "METER_SCRIPT", str(tmp_path / "absent.py"))
    with pytest.raises(SystemExit) as stop:
        rs.OwnProcessMeter(str(tmp_path / "meter.csv"))
    assert "the meter process produced no readings" in str(stop.value)


def test_interleaved_rounds_with_the_meter_in_its_own_process(tmp_path, monkeypatch, capsys):
    with_fake_gpu(monkeypatch, FAKE_NVML_USAGE_W="60", FAKE_NVML_INSTANT_W="80", FAKE_NVML_TEMP_C="41")
    out, log = tmp_path / "rows.csv", tmp_path / "logs" / "meter.csv"
    calls = []
    run = rs.ShotH2.run
    monkeypatch.setattr(rs.ShotH2, "run", lambda self, tol: calls.append(tol) or run(self, tol))
    rs.main(["--runs", "2", "--rounds", "3", "--tolerance-mha", "5", "1.6", "--idle-seconds", "0.2", "--seed", "8",
             "--meter", "own-process", "--meter-interval", "0.005", "--meter-log", str(log), "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == rs.COLUMNS and len(rows) == 3 * 2 * 2
    assert [(r["round"], r["tolerance_ha"]) for r in rows[::2]] == [
        ("1", "0.005"), ("1", "0.0016"), ("2", "0.0016"), ("2", "0.005"), ("3", "0.005"), ("3", "0.0016")]
    assert len({r["window_id"] for r in rows}) == 6
    assert len(calls) == 12 + 2 and calls[0] == 0.005 and calls[3] == 0.0016      # one warm up per tolerance, no more
    for r in rows:
        assert r["meter"] == "nvml_gpu_board_own_process" and r["machine"] == "Stand-in GPU"
        assert r["power_field"] == "instant" and float(r["window_watts"]) == pytest.approx(80.0, abs=0.01)
        assert float(r["window_watts_usage"]) == pytest.approx(60.0, abs=0.01)
        assert float(r["idle_watts"]) == pytest.approx(80.0, abs=0.01)
        assert float(r["window_temp_c"]) == 41 and float(r["idle_temp_c"]) == 41
        assert float(r["joules"]) == pytest.approx(80.0 * float(r["seconds"]), rel=0.01)
        assert int(r["shots_total"]) == 2 * (1024 * int(r["evals_coarse"]) + int(r["shots_fine"]) * int(r["evals_fine"]))
        assert 0 < float(r["seconds_coarse"]) + float(r["seconds_fine"]) <= float(r["seconds"])
        assert 0 < float(r["energy_sampled_se_ha"]) < float(r["tolerance_ha"])
    printed = capsys.readouterr().out
    assert printed.count("round ") == 6 and printed.count("all rounds") == 2 and "J per accepted result" in printed
    assert "meter: own process, reading 'instant' power" in printed
    assert len(log.read_text().splitlines()) > 50


def test_each_round_takes_the_tolerances_in_a_different_order():
    three = [5.0, 1.6, 0.5]
    six = [tuple(rs.round_order(three, n)) for n in range(1, 7)]
    assert six[0] == (5.0, 1.6, 0.5) and len(set(six)) == 6 and all(sorted(o) == sorted(three) for o in six)
    assert rs.round_order(three, 7) == [5.0, 1.6, 0.5]              # the orders start again after the last one
    assert [rs.round_order([5.0, 1.6], n) for n in (1, 2, 3)] == [[5.0, 1.6], [1.6, 5.0], [5.0, 1.6]]
    assert rs.round_order([1.6], 4) == [1.6]
    follows = {}
    for order in six + [tuple(rs.round_order(three, 1))]:
        for a, b in zip(order, order[1:]):
            follows.setdefault(b, set()).add(a)
    assert all(len(v) == 2 for v in follows.values())              # every tolerance runs after each of the others


@pytest.mark.parametrize("extra", [["--tolerance-mha", "5", "5"], ["--tolerance-mha", "0"], ["--meter-interval", "0"],
                                   ["--idle-seconds", "-1"], ["--rounds", "0"], ["--runs", "0"]])
def test_options_that_make_no_sense_are_refused_before_anything_runs(tmp_path, extra):
    out = tmp_path / "rows.csv"
    with pytest.raises(SystemExit):
        rs.main(["--dry-run", "--out", str(out)] + extra)
    assert not out.exists()


def test_the_runner_will_not_append_to_a_file_with_other_columns(tmp_path):
    out = tmp_path / "old.csv"
    out.write_text(",".join(rs.COLUMNS[:30]) + "\n")               # the header of the first rows
    with pytest.raises(SystemExit):
        rs.main(["--runs", "1", "--tolerance-mha", "5", "--meter", "in-process", "--out", str(out)])
    assert out.read_text() == ",".join(rs.COLUMNS[:30]) + "\n"


@pytest.mark.skipif(sys.platform != "linux", reason="the NVML meter is the Linux meter")
def test_the_meter_inside_the_process_still_works_as_before(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(FAKES)
    monkeypatch.delitem(sys.modules, "pynvml", raising=False)      # so the stand-in is the one that gets imported
    monkeypatch.setenv("FAKE_NVML_USAGE_W", "60")
    out = tmp_path / "rows.csv"
    rs.main(["--runs", "2", "--tolerance-mha", "5", "--idle-seconds", "0.3", "--seed", "4", "--meter", "in-process",
             "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 2 and all(r["meter"] == "nvml_gpu_board" and r["power_field"] == "usage" for r in rows)
    assert all(float(r["window_watts"]) == pytest.approx(60.0, abs=0.01) and r["window_temp_c"] == "" for r in rows)


def test_the_first_rows_keep_their_thirty_columns():
    with open("results/results_shots.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == rs.COLUMNS[:30] and len(rows) == 91 and all(len(r) == 30 for r in rows)


class TwoLevelMeter:
    """A stand-in session meter: the first reading (idle) is at 50 W, the second (the window) at 80 W."""
    def __init__(self):
        self.readings = iter([(50.0, 30.5), (80.0, 44.25)])
    def read(self, body):
        t = time.perf_counter(); body(); span = time.perf_counter() - t
        watts, temp = next(self.readings)
        return dict(watts=watts, seconds=span, samples=7, meter="two_level", machine="Bench", temp_c=temp,
                    watts_usage=watts - 1.5, power_field="instant")
    def close(self):
        pass


def test_energy_above_idle_and_every_new_column_land_in_the_right_place():
    task = rs.ShotH2(seed=17)
    results, w = rs.window(task, 2, 0.005, 0.01, False, TwoLevelMeter(), warm_up=False)
    assert (w["idle_watts"], w["window_watts"], w["idle_temp_c"], w["window_temp_c"]) == (50.0, 80.0, 30.5, 44.25)
    a = type("A", (), {"runs": 2})()
    for r in results:
        assert r["joules"] == pytest.approx(80.0 * r["seconds"]) and r["joules_net"] == pytest.approx(30.0 * r["seconds"])
        rec = dict(zip(rs.COLUMNS, rs.row(r, w, a, "wid", "aer_shots_cpu", 0.005, 4)))
        assert len(rec) == 40 and rec["round"] == 4 and rec["machine"] == "Bench" and rec["meter"] == "two_level"
        assert (rec["evals_coarse"], rec["evals_fine"]) == (r["evals_coarse"], r["evals_fine"])
        assert rec["seconds_coarse"] == round(r["seconds_coarse"], 4) and rec["seconds_fine"] == round(r["seconds_fine"], 4)
        assert rec["seconds_coarse"] != rec["seconds_fine"]
        assert rec["energy_sampled_se_ha"] == round(r["energy_sampled_se"], 7)
        assert (rec["window_temp_c"], rec["idle_temp_c"], rec["power_field"]) == (44.25, 30.5, "instant")
        assert (rec["window_watts"], rec["idle_watts"], rec["window_watts_usage"]) == (80.0, 50.0, 78.5)
        assert rec["joules_net"] == round(30.0 * r["seconds"], 4) and rec["window_samples"] == 7
    s = rs.summarise(results, 0.005)
    assert s["joules_net_per_correct"] == pytest.approx(30.0 * sum(r["seconds"] for r in results) / s["correct"])
