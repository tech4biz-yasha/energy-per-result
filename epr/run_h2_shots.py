"""Energy per result, task 1 with real shots: H2 ground state via VQE, every energy read from drawn shots.

The first runner, run_h2.py, reads each energy from Aer's EstimatorV2, which computes the exact expectation value
and adds Gaussian noise of the requested precision. No shot is drawn there, so its shot count is an accounting figure.
This runner measures the ansatz in the Z basis and in the X basis with a stated number of shots and computes the
energy from the counts, so every shot it reports was drawn by the simulator and is inside the metered window.

One metered window is:
  1. an idle reading with the process asleep;
  2. N runs back to back inside one metered window.
Before its first window each tolerance gets one warm up run, which is discarded.

With --rounds R the tolerances are interleaved: every round visits each tolerance once, and each round takes them in
a different order, so a slow drift of the idle power during the session falls on every tolerance alike and no
tolerance always follows the same one.

On Linux the meter is a process of its own (epr/gpu_meter.py) that writes timestamped power and temperature readings
to a file; this process only notes when each window starts and ends. --meter in-process keeps the meter thread
inside this process, which is how the first rows in results/results_shots.csv were taken.

Linux:  python epr/run_h2_shots.py --runs 5 --rounds 6 --tolerance-mha 5 1.6 0.5 --device GPU    (NVML, GPU board)
macOS:  sudo .venv/bin/python epr/run_h2_shots.py --runs 30 --tolerance-mha 1.6    (powermetrics, Apple silicon)
No meter (check the task only, nothing is written):  python epr/run_h2_shots.py --runs 3 --dry-run
"""
import argparse, csv, itertools, os, platform, subprocess, sys, time, uuid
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
OUT = "results/results_shots_v2.csv"      # the first rows, in results/results_shots.csv, have 30 of these columns
METER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_meter.py")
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
           "abs_error_sampled_ha", "correct", "sampled_correct", "qiskit", "qiskit_aer",
           "round", "evals_coarse", "evals_fine", "seconds_coarse", "seconds_fine", "energy_sampled_se_ha",
           "window_temp_c", "idle_temp_c", "power_field", "window_watts_usage"]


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


def standard_error_from_counts(counts_z, counts_x):
    """The error bar of the energy computed from these counts, worked out from the counts alone: the spread of the
    per-shot value in each basis, divided by the shots in that basis. This is what a machine with no exact
    reference can report next to its estimate."""
    def variance(counts, value):
        n = sum(counts.values())
        mean = sum(value(b) * k for b, k in counts.items()) / n
        return sum((value(b) - mean) ** 2 * k for b, k in counts.items()) / n, n
    z0 = lambda b: 1 - 2 * int(b[-1])
    z1 = lambda b: 1 - 2 * int(b[-2])
    var_z, n_z = variance(counts_z, lambda b: COEFF["IZ"] * z0(b) + COEFF["ZI"] * z1(b) + COEFF["ZZ"] * z0(b) * z1(b))
    var_x, n_x = variance(counts_x, lambda b: COEFF["XX"] * z0(b) * z1(b))
    return float(np.sqrt(var_z / n_z + var_x / n_x))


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
        self.evals = {"coarse": 0, "fine": 0}                   # energy evaluations so far, by stage
        self.eval_seconds = {"coarse": 0.0, "fine": 0.0}        # wall time spent inside them

    def sampled(self, theta, n_shots, stage="fine", with_error=False):
        """One energy evaluation from 2 * n_shots drawn shots. With with_error, also its error bar from the counts."""
        t = time.perf_counter()
        bound = [c.assign_parameters({self.theta: float(theta)}) for c in (self.z, self.x)]
        seed = int(self.rng.integers(1, 2 ** 31 - 1))
        result = self.sim.run(bound, shots=n_shots, seed_simulator=seed).result()
        self.shots += N_BASES * n_shots
        counts_z, counts_x = result.get_counts(0), result.get_counts(1)
        energy = energy_from_counts(counts_z, counts_x)
        self.evals[stage] += 1
        self.eval_seconds[stage] += time.perf_counter() - t
        if with_error:
            return energy, standard_error_from_counts(counts_z, counts_x)
        return energy

    def exact(self, theta):
        """The energy of the state at theta with no sampling. Used only to judge the run."""
        return float(self.exact_estimator.run([(self.base, H2, [float(theta)])]).result()[0].data.evs)

    def optimise(self, x0, n_shots, maxiter, stage):
        cost = lambda v: self.sampled(v[0], n_shots, stage)
        return minimize(cost, [x0], method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-3})

    def run(self, tol):
        """One run: up to MAX_RESTARTS attempts, each a coarse search, a fine search, one fresh fine-stage evaluation
        at the angle found, and the exact check. The attempt with the lowest exact energy is the run's answer."""
        n_fine = fine_shots(tol)
        start_shots = self.shots
        start_evals, start_seconds = dict(self.evals), dict(self.eval_seconds)
        best = None
        for restart in range(1, MAX_RESTARTS + 1):
            theta0 = float(self.rng.uniform(0, 2 * np.pi))
            coarse = self.optimise(theta0, SHOTS_COARSE, 60, "coarse")
            fine = self.optimise(float(coarse.x[0]), n_fine, 40, "fine")
            theta = float(fine.x[0])
            estimate, error_bar = self.sampled(theta, n_fine, "fine", with_error=True)
            attempt = dict(theta_start=theta0, theta_final=theta, energy_optimiser=float(fine.fun),
                           energy_sampled=estimate, energy_sampled_se=error_bar, energy_exact=self.exact(theta))
            if best is None or attempt["energy_exact"] < best["energy_exact"]:
                best = attempt
            if abs(best["energy_exact"] - EXACT) <= tol:
                break
        err_exact = abs(best["energy_exact"] - EXACT)
        err_sampled = abs(best["energy_sampled"] - EXACT)
        return dict(best, restarts=restart, shots_total=self.shots - start_shots, shots_fine=n_fine,
                    abs_error_exact=err_exact, abs_error_sampled=err_sampled,
                    evals_coarse=self.evals["coarse"] - start_evals["coarse"],
                    evals_fine=self.evals["fine"] - start_evals["fine"],
                    seconds_coarse=self.eval_seconds["coarse"] - start_seconds["coarse"],
                    seconds_fine=self.eval_seconds["fine"] - start_seconds["fine"],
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


class InProcessMeter:
    """A meter thread inside this process, started and stopped around each reading. The first rows were taken so."""

    def read(self, body):
        with track_span(make_meter()) as m:
            body()
            joules, span, samples = reading(m)                  # read before the meter's own closing pause
        return dict(watts=mean_watts(joules, span), seconds=span, samples=samples, meter=m.name,
                    machine=getattr(m, "gpu_name", None), temp_c=None, watts_usage=None,
                    power_field="usage" if m.name == "nvml_gpu_board" else None)

    def close(self):
        pass


def integrate(samples, t0, t1):
    """Joules and time span of (time, watts) samples inside [t0, t1]. Each sample holds until the next one."""
    inside = [(t, w) for t, w in samples if t0 <= t <= t1 and w is not None]
    joules = sum(w * (t_next - t) for (t, w), (t_next, _) in zip(inside, inside[1:]))
    span = inside[-1][0] - inside[0][0] if len(inside) > 1 else 0.0
    return joules, span, len(inside)


class OwnProcessMeter:
    """The GPU meter as a process of its own (epr/gpu_meter.py). It writes timestamped readings to a file for the
    whole session; a reading here is the part of that file between two wall clock times."""
    name = "nvml_gpu_board_own_process"

    def __init__(self, log_path, interval=0.02, index=0):
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if os.path.exists(log_path):
            os.remove(log_path)                                 # never read the readings of an earlier session
        self.log_path, self.samples, self.offset, self.rest, self.machine = log_path, [], 0, "", None
        self.proc = subprocess.Popen([sys.executable, METER_SCRIPT, "--out", log_path, "--interval", str(interval),
                                      "--index", str(index)], stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 30
        while len(self.samples) < 5:
            self._load()
            if self.proc.poll() is not None or time.time() > deadline:
                self._fail("the meter process produced no readings")
            time.sleep(0.05)
        first = self.samples[0]
        self.power_field = "instant" if first["instant"] is not None else "usage"
        if first[self.power_field] is None:
            self._fail("the meter process reads no power on this device")

    def _fail(self, why):
        err = ""
        if self.proc.poll() is not None:
            err = (self.proc.stderr.read() or "").strip()
        self.close()
        sys.exit(why + (": " + err.splitlines()[-1] if err else ""))

    def _load(self):
        """Read the complete lines the meter has written since the last call."""
        if not os.path.exists(self.log_path):
            return
        with open(self.log_path) as f:
            f.seek(self.offset)
            text = self.rest + f.read()
            self.offset = f.tell()
        lines = text.split("\n")
        self.rest = lines.pop()                                 # a line still being written stays for the next call
        num = lambda v: float(v) if v != "" else None
        for line in lines:
            if line.startswith("# gpu="):
                self.machine = line[len("# gpu="):]
            parts = line.split(",")
            if len(parts) >= 5 and parts[0][:1].isdigit():
                self.samples.append(dict(t=float(parts[0]), usage=num(parts[1]), instant=num(parts[2]),
                                         average=num(parts[3]), temp=num(parts[4])))

    def between(self, t0, t1):
        """Wait until the file reaches t1, then give the reading for [t0, t1]."""
        deadline = time.time() + 10
        while True:
            self._load()
            if self.samples and self.samples[-1]["t"] >= t1:
                break
            if self.proc.poll() is not None or time.time() > deadline:
                self._fail("the meter process stopped writing")
            time.sleep(0.01)
        inside = [x for x in self.samples if t0 <= x["t"] <= t1]
        joules, span, n = integrate([(x["t"], x[self.power_field]) for x in inside], t0, t1)
        if n < 2:
            self._fail("fewer than two meter readings fell inside a window")
        usage_joules, usage_span, _ = integrate([(x["t"], x["usage"]) for x in inside], t0, t1)
        temps = [x["temp"] for x in inside if x["temp"] is not None]
        return dict(watts=mean_watts(joules, span), seconds=span, samples=n, meter=self.name, machine=self.machine,
                    temp_c=sum(temps) / len(temps) if temps else None,
                    watts_usage=mean_watts(usage_joules, usage_span) if usage_span > 0 else None,
                    power_field=self.power_field)

    def read(self, body):
        t0 = time.time()
        body()
        return self.between(t0, time.time())

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def window(task, runs, tol, idle_seconds, dry_run, meter=None, warm_up=True):
    """An idle reading, then `runs` runs in one metered window. Returns the rows and a summary of the window.
    With warm_up, one run is made and discarded first."""
    if warm_up:
        task.run(tol)                                           # warm up, discarded
    if meter is None and not dry_run:
        meter = InProcessMeter()
    idle = None
    if not dry_run:
        idle = meter.read(lambda: time.sleep(idle_seconds))
    results = []
    def body():
        for _ in range(runs):
            t = time.perf_counter()
            r = task.run(tol)
            r["seconds"] = time.perf_counter() - t
            results.append(r)
    if dry_run:
        body(); w = dict(watts=None, seconds=None, samples=None, meter=None, machine=None, temp_c=None,
                         watts_usage=None, power_field=None)
    else:
        w = meter.read(body)
    watts, idle_watts = w["watts"], None if idle is None else idle["watts"]
    for r in results:
        r["joules"] = None if watts is None else watts * r["seconds"]
        r["joules_net"] = None if watts is None else (watts - idle_watts) * r["seconds"]
    return results, dict(window_watts=watts, idle_watts=idle_watts, window_seconds=w["seconds"],
                         window_samples=w["samples"], meter=w["meter"], machine=w["machine"],
                         window_temp_c=w["temp_c"], idle_temp_c=None if idle is None else idle["temp_c"],
                         power_field=w["power_field"], window_watts_usage=w["watts_usage"])


def summarise(results, tol):
    """The headline for a set of runs: joules per correct result is all the energy spent in the runs, correct or
    not, divided by the number of correct results. Joules per accepted result divides the same energy by the number
    of runs whose own sampled estimate was inside the tolerance, the only judge a machine with no exact reference has."""
    n = len(results); ok = sum(r["correct"] for r in results); sampled_ok = sum(r["sampled_correct"] for r in results)
    out = dict(runs=n, correct=ok, sampled_correct=sampled_ok, tolerance_ha=tol,
               median_shots=float(np.median([r["shots_total"] for r in results])),
               median_seconds=float(np.median([r["seconds"] for r in results])))
    if results[0]["joules"] is not None and ok:
        out["joules_per_correct"] = sum(r["joules"] for r in results) / ok
        out["joules_net_per_correct"] = sum(r["joules_net"] for r in results) / ok
    if results[0]["joules"] is not None and sampled_ok:
        out["joules_per_accepted"] = sum(r["joules"] for r in results) / sampled_ok
        out["joules_net_per_accepted"] = sum(r["joules_net"] for r in results) / sampled_ok
    return out


def row(r, w, a, window_id, backend, tol, round_number=1):
    f = lambda v, d: "" if v is None else round(v, d)
    return [datetime.now(timezone.utc).isoformat(timespec="seconds"), TASK,
            w["machine"] or platform.machine() + "_" + platform.node(), backend, w["meter"], window_id, a.runs, tol,
            SHOTS_COARSE, r["shots_fine"], r["shots_total"], r["restarts"], round(r["seconds"], 4),
            f(r["joules"], 4), f(r["joules_net"], 4), f(w["window_watts"], 3), f(w["idle_watts"], 3),
            f(w["window_seconds"], 3), w["window_samples"], round(r["theta_start"], 6), round(r["theta_final"], 6),
            round(r["energy_exact"], 7), round(r["energy_sampled"], 7), round(r["energy_optimiser"], 7),
            round(r["abs_error_exact"], 7), round(r["abs_error_sampled"], 7), r["correct"], r["sampled_correct"],
            qiskit.__version__, qiskit_aer.__version__,
            round_number, r["evals_coarse"], r["evals_fine"], round(r["seconds_coarse"], 4),
            round(r["seconds_fine"], 4), round(r["energy_sampled_se"], 7), f(w["window_temp_c"], 2),
            f(w["idle_temp_c"], 2), w["power_field"] or "", f(w["window_watts_usage"], 3)]


def round_order(tolerances, round_number):
    """The order of the tolerances in a round. Round 1 takes them as given and each later round takes the next
    arrangement of the list, starting again after the last one. With three tolerances, six rounds use each of the
    six arrangements once."""
    orders = list(dict.fromkeys(itertools.permutations(tolerances)))
    return list(orders[(round_number - 1) % len(orders)])


def report(label, s, w=None):
    line = (f"{label}  runs {s['runs']}  correct by exact check {s['correct']}  correct by own sampled estimate "
            f"{s['sampled_correct']}  median shots {s['median_shots']:,.0f}  median {s['median_seconds']:.3f} s")
    if w is not None and w["window_watts"] is not None:
        line += (f"  window {w['window_watts']:.2f} W over {w['window_seconds']:.1f} s ({w['window_samples']} "
                 f"samples), idle {w['idle_watts']:.2f} W")
    if "joules_per_correct" in s:
        line += (f"  ->  {s['joules_per_correct']:.4f} J per correct result"
                 f" ({s['joules_net_per_correct']:.4f} J above idle)")
    if "joules_per_accepted" in s:
        line += (f", {s['joules_per_accepted']:.4f} J per accepted result"
                 f" ({s['joules_net_per_accepted']:.4f} J above idle)")
    print(line, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="H2 VQE with drawn shots, in metered windows, one tolerance per window.")
    ap.add_argument("--runs", type=int, default=30, help="runs inside each metered window")
    ap.add_argument("--rounds", type=int, default=1,
                    help="how many times the list of tolerances is gone through; more than 1 interleaves them, "
                         "each round in a different order")
    ap.add_argument("--tolerance-mha", type=float, nargs="+", default=[1.6],
                    help="one or more tolerances in mHa; each gets its own windows. The sweep is 5 1.6 0.5")
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    ap.add_argument("--idle-seconds", type=float, default=10.0, help="length of the idle reading before each window")
    ap.add_argument("--meter", default="auto", choices=["auto", "own-process", "in-process"],
                    help="own-process: the GPU meter runs as a separate process (Linux, NVIDIA). in-process: a meter "
                         "thread inside this process. auto: own-process on Linux, in-process elsewhere")
    ap.add_argument("--meter-interval", type=float, default=0.02, help="seconds between readings of the own-process meter")
    ap.add_argument("--meter-log", default=None, help="file for the own-process meter's readings; "
                                                      "default results/meter_logs/h2_shots_<start time>.csv")
    ap.add_argument("--seed", type=int, default=None, help="fix the random starts and the shot draws")
    ap.add_argument("--dry-run", action="store_true", help="no meter and nothing written; checks the task only")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.runs < 1 or a.rounds < 1:
        ap.error("--runs and --rounds must be at least 1")
    if len(set(a.tolerance_mha)) != len(a.tolerance_mha) or min(a.tolerance_mha) <= 0:
        ap.error("--tolerance-mha takes positive tolerances, each given once")
    if a.meter_interval <= 0 or a.idle_seconds < 0:
        ap.error("--meter-interval must be above zero and --idle-seconds cannot be negative")
    if not a.dry_run and os.path.exists(a.out):
        with open(a.out, newline="") as f:
            header = next(csv.reader(f), None)
        if header != COLUMNS:
            ap.error(f"{a.out} has a different set of columns from the ones this runner writes; give another --out")
    backend = "aer_shots_" + a.device.lower()
    task = ShotH2(a.device, a.seed)
    meter = None
    if not a.dry_run:
        own = a.meter == "own-process" or (a.meter == "auto" and platform.system() == "Linux")
        if own:
            log = a.meter_log or os.path.join(
                "results", "meter_logs", "h2_shots_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".csv")
            meter = OwnProcessMeter(log, a.meter_interval)
            print(f"meter: own process, reading '{meter.power_field}' power, log {log}", flush=True)
        else:
            meter = InProcessMeter()
    warmed, everything = set(), {}
    try:
        for round_number in range(1, a.rounds + 1):
            for mha in round_order(a.tolerance_mha, round_number):
                tol = mha / 1000.0
                results, w = window(task, a.runs, tol, a.idle_seconds, a.dry_run, meter, warm_up=mha not in warmed)
                warmed.add(mha)
                everything.setdefault(mha, []).extend(results)
                if not a.dry_run:
                    new = not os.path.exists(a.out)
                    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                    window_id = uuid.uuid4().hex[:12]
                    with open(a.out, "a", newline="") as f:
                        wr = csv.writer(f)
                        if new:
                            wr.writerow(COLUMNS)
                        for r in results:
                            wr.writerow(row(r, w, a, window_id, backend, tol, round_number))
                label = f"tolerance {mha:g} mHa  fine shots {fine_shots(tol):,}"
                if a.rounds > 1:
                    label = f"round {round_number}  " + label
                report(label, summarise(results, tol), w)
    finally:
        if meter is not None:
            meter.close()
    if a.rounds > 1:
        for mha, results in sorted(everything.items(), key=lambda kv: a.tolerance_mha.index(kv[0])):
            report(f"all rounds  tolerance {mha:g} mHa  fine shots {fine_shots(mha / 1000.0):,}",
                   summarise(results, mha / 1000.0))
    if a.dry_run:
        print("dry run: no meter was used and nothing was written")


if __name__ == "__main__":
    main()
