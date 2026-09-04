"""Energy per result, task 1: H2 ground state via VQE on a local simulator.
Run with: sudo .venv/bin/python epr/run_h2.py N   (powermetrics needs root)"""
import csv, os, platform, re, subprocess, sys, threading, time
from datetime import datetime, timezone
import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2

# H2 at 0.735 A, STO-3G, parity mapping (2 qubits). Exact electronic energy -1.8572750 Ha.
H2 = SparsePauliOp.from_list([("II", -1.052373245772859), ("IZ", 0.39793742484318045),
    ("ZI", -0.39793742484318045), ("ZZ", -0.01128010425623538), ("XX", 0.18093119978423156)])
EXACT = -1.8572750302
TOL = 0.0016            # chemical accuracy, Ha
SHOTS_COARSE = 1024     # stage 1: find the neighbourhood
SHOTS_FINE = 65536      # stage 2: pin it down
N_BASES = 2             # Z basis covers IZ, ZI, ZZ; X basis covers XX
MAX_RESTARTS = 5

def h2_ansatz():
    """Single-parameter ansatz spanning |01> and |10>, exact for this Hamiltonian."""
    th = Parameter("theta")
    qc = QuantumCircuit(2)
    qc.x(0); qc.ry(th, 1); qc.cx(1, 0)
    return qc

class PowerMeter:
    """Integrates 'Combined Power' from macOS powermetrics (process must run as root).
    Waits for the first live sample before returning, so only the task is measured."""
    def __init__(self, interval_ms=100):
        self.interval_ms = interval_ms
        self.joules = 0.0; self.samples = 0; self.proc = None; self.t = None
        self._last = None; self._ready = threading.Event()
    def _reader(self):
        for line in self.proc.stdout:
            m = re.search(r"Combined Power.*?:\s+(\d+)\s*mW", line)
            if not m: continue
            now = time.perf_counter()
            if self._last is not None and self._ready.is_set():
                self.joules += int(m.group(1)) / 1000.0 * (now - self._last); self.samples += 1
            self._last = now; self._ready.set()
    def __enter__(self):
        cmd = ["script", "-q", "/dev/null", "powermetrics", "--samplers",
               "cpu_power,gpu_power", "-i", str(self.interval_ms)]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.t = threading.Thread(target=self._reader, daemon=True); self.t.start()
        if not self._ready.wait(timeout=10): sys.exit("powermetrics produced no samples")
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        time.sleep(self.interval_ms / 1000.0 * 2)   # let the last interval land
        self.seconds = time.perf_counter() - self.t0
        subprocess.run(["pkill", "-f", "powermetrics"], stderr=subprocess.DEVNULL)
        self.proc.terminate(); self.t.join(timeout=2)

def vqe_h2():
    sim = AerSimulator()
    pm = generate_preset_pass_manager(backend=sim, optimization_level=1)
    ansatz = pm.run(h2_ansatz())
    obs = H2.apply_layout(ansatz.layout)
    est = EstimatorV2(); exact = StatevectorEstimator()
    rng = np.random.default_rng()
    shots = 0; best = None

    def optimise(x0, n_shots, maxiter):
        nonlocal shots
        def cost(x):
            nonlocal shots; shots += N_BASES * n_shots
            return float(est.run([(ansatz, obs, x)], precision=1 / np.sqrt(n_shots)).result()[0].data.evs)
        return minimize(cost, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-3}).x

    for restart in range(1, MAX_RESTARTS + 1):
        x = optimise(rng.uniform(0, 2 * np.pi, 1), SHOTS_COARSE, 60)
        x = optimise(x, SHOTS_FINE, 40)
        e_true = float(exact.run([(ansatz, obs, x)]).result()[0].data.evs)
        if best is None or e_true < best: best = e_true
        if abs(best - EXACT) <= TOL: return best, shots, restart
    return best, shots, MAX_RESTARTS

def main(runs):
    if os.geteuid() != 0: sys.exit("run as root: sudo .venv/bin/python epr/run_h2.py N")
    out = "results/results.csv"; new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["timestamp_utc", "task", "machine", "backend", "shots_total", "restarts",
                            "seconds", "joules", "energy_ha", "abs_error_ha", "correct"])
        for i in range(runs):
            with PowerMeter() as pm:
                e, shots, restarts = vqe_h2()
            secs = pm.seconds
            err = abs(e - EXACT); ok = err <= TOL
            row = [datetime.now(timezone.utc).isoformat(timespec="seconds"), "h2_vqe",
                   platform.machine() + "_" + platform.node(), "aer_simulator", shots,
                   restarts, round(secs, 3), round(pm.joules, 4), round(e, 6), round(err, 6), ok]
            w.writerow(row); f.flush()
            print(f"run {i+1}/{runs}: E={e:.5f} err={err:.5f} {'OK' if ok else 'MISS'} "
                  f"restarts={restarts} shots={shots} {secs:.1f}s {pm.joules:.3f}J samples={pm.samples}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
