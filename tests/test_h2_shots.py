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
    rs.main(["--runs", "3", "--tolerance-mha", "5", "--idle-seconds", "0.3", "--seed", "4", "--out", str(out)])
    rs.main(["--runs", "2", "--tolerance-mha", "5", "--idle-seconds", "0.3", "--seed", "4", "--out", str(out)])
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
