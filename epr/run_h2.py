"""Energy per result, task 1: H2 ground state via VQE.
macOS:  sudo .venv/bin/python epr/run_h2.py N            (powermetrics, package power)
Linux:  python epr/run_h2.py N --device GPU              (NVML, GPU board power)"""
import argparse, csv, os, platform, re, subprocess, sys, threading, time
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
SHOTS_COARSE = 1024
SHOTS_FINE = 65536
N_BASES = 2             # Z basis covers IZ, ZI, ZZ; X basis covers XX
MAX_RESTARTS = 5

def h2_ansatz():
    """Single-parameter ansatz spanning |01> and |10>, exact for this Hamiltonian."""
    th = Parameter("theta")
    qc = QuantumCircuit(2)
    qc.x(0); qc.ry(th, 1); qc.cx(1, 0)
    return qc

class MeterBase:
    def __init__(self):
        self.joules = 0.0; self.samples = 0; self._last = None
        self._ready = threading.Event(); self._stop = threading.Event()
    def _add(self, watts):
        now = time.perf_counter()
        if self._last is not None and self._ready.is_set():
            self.joules += watts * (now - self._last); self.samples += 1
        self._last = now; self._ready.set()
    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()
        if not self._ready.wait(timeout=10): sys.exit("meter produced no samples")
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        time.sleep(0.2); self.seconds = time.perf_counter() - self.t0
        self._stop.set(); self.t.join(timeout=3)

class PowermetricsMeter(MeterBase):
    """macOS: CPU + GPU + ANE package power. Process must run as root."""
    name = "powermetrics_package"
    def _loop(self):
        cmd = ["script", "-q", "/dev/null", "powermetrics", "--samplers", "cpu_power,gpu_power", "-i", "100"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for line in p.stdout:
            m = re.search(r"Combined Power.*?:\s+(\d+)\s*mW", line)
            if m: self._add(int(m.group(1)) / 1000.0)
            if self._stop.is_set(): break
        subprocess.run(["pkill", "-f", "powermetrics"], stderr=subprocess.DEVNULL); p.terminate()

class NvmlMeter(MeterBase):
    """Linux + NVIDIA: GPU board power via NVML, sampled every 20 ms. Host CPU is NOT included."""
    name = "nvml_gpu_board"
    def __init__(self, index=0):
        super().__init__()
        import pynvml; self.nv = pynvml; pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.gpu_name = pynvml.nvmlDeviceGetName(self.h)
    def _loop(self):
        while not self._stop.is_set():
            self._add(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0); time.sleep(0.02)

def make_meter():
    if platform.system() == "Darwin":
        if os.geteuid() != 0: sys.exit("run as root on macOS: sudo .venv/bin/python epr/run_h2.py N")
        return PowermetricsMeter()
    return NvmlMeter()

def vqe_h2(device):
    sim = AerSimulator(device=device)
    pm = generate_preset_pass_manager(backend=sim, optimization_level=1)
    ansatz = pm.run(h2_ansatz())
    obs = H2.apply_layout(ansatz.layout)
    est = EstimatorV2(options={"backend_options": {"device": device}})
    exact = StatevectorEstimator()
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=int, nargs="?", default=1)
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    a = ap.parse_args()
    out = "results/results.csv"; new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["timestamp_utc", "task", "machine", "backend", "meter", "shots_total", "restarts",
                            "seconds", "joules", "energy_ha", "abs_error_ha", "correct"])
        for i in range(a.runs):
            with make_meter() as pm:
                e, shots, restarts = vqe_h2(a.device)
            machine = getattr(pm, "gpu_name", platform.machine() + "_" + platform.node())
            err = abs(e - EXACT); ok = err <= TOL
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), "h2_vqe", machine,
                        "aer_simulator_" + a.device.lower(), pm.name, shots, restarts, round(pm.seconds, 3),
                        round(pm.joules, 4), round(e, 6), round(err, 6), ok]); f.flush()
            print(f"run {i+1}/{a.runs}: E={e:.5f} err={err:.5f} {'OK' if ok else 'MISS'} restarts={restarts} "
                  f"shots={shots} {pm.seconds:.1f}s {pm.joules:.3f}J samples={pm.samples}")

if __name__ == "__main__":
    main()
