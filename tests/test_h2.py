import numpy as np
from scipy.optimize import minimize
from qiskit.primitives import StatevectorEstimator
from epr.run_h2 import H2, EXACT, TOL, h2_ansatz

def test_reference_energy_is_exact_ground_state():
    lowest = np.linalg.eigvalsh(H2.to_matrix()).min()
    assert abs(lowest - EXACT) < 1e-7

def test_ansatz_reaches_chemical_accuracy_noiselessly():
    qc = h2_ansatz(); est = StatevectorEstimator()
    cost = lambda x: float(est.run([(qc, H2, x)]).result()[0].data.evs)
    r = minimize(cost, [1.0], method="COBYLA", options={"maxiter": 200})
    assert abs(r.fun - EXACT) <= TOL
