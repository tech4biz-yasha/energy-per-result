"""Energy per result, task 1 with real shots: H2 ground state via VQE, every energy read from drawn shots.

The first runner, run_h2.py, reads each energy from Aer's EstimatorV2, which computes the exact expectation value
and adds Gaussian noise of the requested precision. No shot is drawn there, so its shot count is an accounting figure.
This runner measures the ansatz in the Z basis and in the X basis with a stated number of shots and computes the
energy from the counts, so every shot it reports was drawn by the simulator and is inside the metered window.

One invocation is one metered window:
  1. one warm up run, discarded;
  2. an idle reading with the process asleep;
  3. N runs back to back inside one metered window.

Linux:  python epr/run_h2_shots.py --runs 30 --tolerance-mha 1.6 --device GPU     (NVML, GPU board power)
macOS:  sudo .venv/bin/python epr/run_h2_shots.py --runs 30 --tolerance-mha 1.6    (powermetrics, Apple silicon)
No meter (check the task only, nothing is written):  python epr/run_h2_shots.py --runs 3 --dry-run
"""
import argparse, csv, os, platform, sys, time, uuid
from datetime import datetime, timezone

import numpy as np
import qiskit
import qiskit_aer
from scipy.optimize import minimize
from qiskit.primitives import StatevectorEstimator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator

try:                                    # run as a script (python epr/run_h2_shots.py) or imported as epr.run_h2_shots
    from epr.run_h2 import H2, EXACT, h2_ansatz, make_meter, SHOTS_COARSE, N_BASES, MAX_RESTARTS
except ImportError:
    from run_h2 import H2, EXACT, h2_ansatz, make_meter, SHOTS_COARSE, N_BASES, MAX_RESTARTS

TASK = "h2_vqe_shots"
OUT = "results/results_shots.csv"
TOLERANCES_MHA = (5.0, 1.6, 0.5)        # the sweep; 1.6 mHa is chemical accuracy
REFERENCE_TOL = 0.0016                  # Ha, the tolerance the 65,536-shot fine stage was set for
REFERENCE_FINE_SHOTS = 65536
NUCLEAR_REPULSION = 0.7199689944489797  # Ha, two protons 0.735 angstrom apart (1 / 1.388948606 bohr)
TOTAL_EXACT = EXACT + NUCLEAR_REPULSION # Ha, total energy in the STO-3G basis, about -1.137306

COEFF = {p.to_label(): float(c.real) for p, c in zip(H2.paulis, H2.coeffs)}

COLUMNS = ["timestamp_utc", "task", "machine", "backend", "meter", "window_id", "window_runs", "tolerance_ha",
           "shots_coarse", "shots_fine", "shots_total", "restarts", "seconds", "joules", "joules_net",
           "window_watts", "idle_watts", "window_seconds", "window_samples", "theta_start", "theta_final",
           "energy_exact_ha", "energy_sampled_ha", "energy_optimiser_ha", "abs_error_exact_ha",
           "abs_error_sampled_ha", "correct", "sampled_correct", "qiskit", "qiskit_aer"]


def fine_shots(tol):
    """Shots per basis in the fine stage. Shot noise falls as one over the square root of the shots, so the count is
    scaled from the 65,536 used at 1.6 mHa by the square of the tolerance ratio: 6,711 at 5 mHa, 671,089 at 0.5 mHa."""
    return int(round(REFERENCE_FINE_SHOTS * (REFERENCE_TOL / tol) ** 2))


def energy_from_counts(counts_z, counts_x):
    """The H2 energy from the counts of a Z-basis and an X-basis measurement of the same state.
    A bitstring reads q1 then q0. The Z basis gives IZ (Z on qubit 0), ZI (Z on qubit 1) and ZZ; the X basis gives XX."""
    def mean(counts, sign):
        return sum(sign(b) * n for b, n in counts.items()) / sum(counts.values())
    z0 = lambda b: 1 - 2 * int(b[-1])
    z1 = lambda b: 1 - 2 * int(b[-2])
    both = lambda b: z0(b) * z1(b)
    return (COEFF["II"] + COEFF["IZ"] * mean(counts_z, z0) + COEFF["ZI"] * mean(counts_z, z1)
            + COEFF["ZZ"] * mean(counts_z, both) + COEFF["XX"] * mean(counts_x, both))


def shot_standard_error(theta, n_shots):
    """The standard error of one energy evaluation at theta from n_shots per basis, worked out from the outcome
    probabilities. It depends on the angle: it is smallest near the ground state."""
    from qiskit.quantum_info import Statevector
    def variance(x_basis, value):
        qc = h2_ansatz().assign_parameters([float(theta)])
        if x_basis:
            qc.h([0, 1])
        probs = Statevector(qc).probabilities_dict()
        mean = sum(p * value(b) for b, p in probs.items())
        return sum(p * (value(b) - mean) ** 2 for b, p in probs.items())
    z0 = lambda b: 1 - 2 * int(b[-1])
    z1 = lambda b: 1 - 2 * int(b[-2])
    var_z = variance(False, lambda b: COEFF["IZ"] * z0(b) + COEFF["ZI"] * z1(b) + COEFF["ZZ"] * z0(b) * z1(b))
    var_x = variance(True, lambda b: COEFF["XX"] * z0(b) * z1(b))
    return float(np.sqrt((var_z + var_x) / n_shots))


class ShotH2:
    """The task on one simulator: the two measured circuits, a shot counter and the exact check."""

    def __init__(self, device="CPU", seed=None):
        self.sim = AerSimulator(device=device)
        base = h2_ansatz()
        self.theta = base.parameters[0]
        z = base.copy(); z.measure_all()
        x = base.copy(); x.h([0, 1]); x.measure_all()
        pm = generate_preset_pass_manager(backend=self.sim, optimization_level=1)
        self.z, self.x = pm.run(z), pm.run(x)
        self.base = base
        self.exact_estimator = StatevectorEstimator()
        self.rng = np.random.default_rng(seed)
        self.shots = 0

    def sampled(self, theta, n_shots):
        """One energy evaluation from 2 * n_shots drawn shots."""
        bound = [c.assign_parameters({self.theta: float(theta)}) for c in (self.z, self.x)]
        seed = int(self.rng.integers(1, 2 ** 31 - 1))
        result = self.sim.run(bound, shots=n_shots, seed_simulator=seed).result()
        self.shots += N_BASES * n_shots
        return energy_from_counts(result.get_counts(0), result.get_counts(1))

    def exact(self, theta):
        """The energy of the state at theta with no sampling. Used only to judge the run."""
        return float(self.exact_estimator.run([(self.base, H2, [float(theta)])]).result()[0].data.evs)

    def optimise(self, x0, n_shots, maxiter):
        cost = lambda v: self.sampled(v[0], n_shots)
        return minimize(cost, [x0], method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-3})

    def run(self, tol):
        """One run: up to MAX_RESTARTS attempts, each a coarse search, a fine search, one fresh fine-stage evaluation
        at the angle found, and the exact check. The attempt with the lowest exact energy is the run's answer."""
        n_fine = fine_shots(tol)
        start_shots = self.shots
        best = None
        for restart in range(1, MAX_RESTARTS + 1):
            theta0 = float(self.rng.uniform(0, 2 * np.pi))
            coarse = self.optimise(theta0, SHOTS_COARSE, 60)
            fine = self.optimise(float(coarse.x[0]), n_fine, 40)
            theta = float(fine.x[0])
            attempt = dict(theta_start=theta0, theta_final=theta, energy_optimiser=float(fine.fun),
                           energy_sampled=self.sampled(theta, n_fine), energy_exact=self.exact(theta))
            if best is None or attempt["energy_exact"] < best["energy_exact"]:
                best = attempt
            if abs(best["energy_exact"] - EXACT) <= tol:
                break
        err_exact = abs(best["energy_exact"] - EXACT)
        err_sampled = abs(best["energy_sampled"] - EXACT)
        return dict(best, restarts=restart, shots_total=self.shots - start_shots, shots_fine=n_fine,
                    abs_error_exact=err_exact, abs_error_sampled=err_sampled,
                    correct=err_exact <= tol, sampled_correct=err_sampled <= tol)


def track_span(meter):
    """Make a meter remember when its first sample arrived, so mean power is joules over the time it integrated."""
    add = meter._add
    meter.first = None
    def tracked(watts):
        add(watts)
        if meter.first is None:
            meter.first = meter._last
    meter._add = tracked
    return meter


def reading(meter):
    """What the meter has integrated so far: joules, the time span they cover, and the sample count."""
    return meter.joules, meter._last - meter.first, meter.samples


def mean_watts(joules, span):
    return joules / span if span > 0 else float("nan")


def window(task, runs, tol, idle_seconds, dry_run):
    """Warm up, idle reading, then `runs` runs in one metered window. Returns the rows and a summary."""
    task.run(tol)                                               # warm up, discarded
    idle = None
    if not dry_run:
        with track_span(make_meter()) as m:
            time.sleep(idle_seconds)
            joules, span, _ = reading(m)
        idle = mean_watts(joules, span)
    results = []
    def body():
        for _ in range(runs):
            t = time.perf_counter()
            r = task.run(tol)
            r["seconds"] = time.perf_counter() - t
            results.append(r)
    if dry_run:
        body(); watts = samples = span = meter_name = machine = None
    else:
        with track_span(make_meter()) as m:
            body()
            joules, span, samples = reading(m)                  # read before the meter's own closing pause
        watts, meter_name, machine = mean_watts(joules, span), m.name, getattr(m, "gpu_name", None)
    for r in results:
        r["joules"] = None if watts is None else watts * r["seconds"]
        r["joules_net"] = None if watts is None else (watts - idle) * r["seconds"]
    return results, dict(window_watts=watts, idle_watts=idle, window_seconds=span, window_samples=samples,
                         meter=meter_name, machine=machine)


def summarise(results, tol):
    """The headline for one window: joules per correct result is all the energy spent in runs, correct or not,
    divided by the number of correct results."""
    n = len(results); ok = sum(r["correct"] for r in results); sampled_ok = sum(r["sampled_correct"] for r in results)
    out = dict(runs=n, correct=ok, sampled_correct=sampled_ok, tolerance_ha=tol,
               median_shots=float(np.median([r["shots_total"] for r in results])),
               median_seconds=float(np.median([r["seconds"] for r in results])))
    if results[0]["joules"] is not None and ok:
        out["joules_per_correct"] = sum(r["joules"] for r in results) / ok
        out["joules_net_per_correct"] = sum(r["joules_net"] for r in results) / ok
    return out


def row(r, w, a, window_id, backend, tol):
    f = lambda v, d: "" if v is None else round(v, d)
    return [datetime.now(timezone.utc).isoformat(timespec="seconds"), TASK,
            w["machine"] or platform.machine() + "_" + platform.node(), backend, w["meter"], window_id, a.runs, tol,
            SHOTS_COARSE, r["shots_fine"], r["shots_total"], r["restarts"], round(r["seconds"], 4),
            f(r["joules"], 4), f(r["joules_net"], 4), f(w["window_watts"], 3), f(w["idle_watts"], 3),
            f(w["window_seconds"], 3), w["window_samples"], round(r["theta_start"], 6), round(r["theta_final"], 6),
            round(r["energy_exact"], 7), round(r["energy_sampled"], 7), round(r["energy_optimiser"], 7),
            round(r["abs_error_exact"], 7), round(r["abs_error_sampled"], 7), r["correct"], r["sampled_correct"],
            qiskit.__version__, qiskit_aer.__version__]


def main(argv=None):
    ap = argparse.ArgumentParser(description="H2 VQE with drawn shots, one metered window per tolerance.")
    ap.add_argument("--runs", type=int, default=30, help="runs inside the metered window")
    ap.add_argument("--tolerance-mha", type=float, nargs="+", default=[1.6],
                    help="one or more tolerances in mHa; each gets its own window. The sweep is 5 1.6 0.5")
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    ap.add_argument("--idle-seconds", type=float, default=10.0, help="length of the idle reading before each window")
    ap.add_argument("--seed", type=int, default=None, help="fix the random starts and the shot draws")
    ap.add_argument("--dry-run", action="store_true", help="no meter and nothing written; checks the task only")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    backend = "aer_shots_" + a.device.lower()
    task = ShotH2(a.device, a.seed)
    for mha in a.tolerance_mha:
        tol = mha / 1000.0
        results, w = window(task, a.runs, tol, a.idle_seconds, a.dry_run)
        s = summarise(results, tol)
        if not a.dry_run:
            new = not os.path.exists(a.out)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            window_id = uuid.uuid4().hex[:12]
            with open(a.out, "a", newline="") as f:
                wr = csv.writer(f)
                if new:
                    wr.writerow(COLUMNS)
                for r in results:
                    wr.writerow(row(r, w, a, window_id, backend, tol))
        line = (f"tolerance {mha:g} mHa  fine shots {fine_shots(tol):,}  runs {s['runs']}  correct by exact check "
                f"{s['correct']}  correct by own sampled estimate {s['sampled_correct']}  "
                f"median shots {s['median_shots']:,.0f}  median {s['median_seconds']:.3f} s")
        if "joules_per_correct" in s:
            line += (f"  window {w['window_watts']:.2f} W over {w['window_seconds']:.1f} s ({w['window_samples']} "
                     f"samples), idle {w['idle_watts']:.2f} W  ->  {s['joules_per_correct']:.4f} J per correct result"
                     f" ({s['joules_net_per_correct']:.4f} J above idle)")
        print(line, flush=True)
    if a.dry_run:
        print("dry run: no meter was used and nothing was written")


if __name__ == "__main__":
    main()
