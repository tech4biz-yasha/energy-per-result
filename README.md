# energy-per-result

**How many joules does it take to get one correct answer, and which machine gets it cheapest?**

A vendor neutral benchmark that runs a fixed computational task on any machine, meters the total energy drawn from the moment the task starts until a verified correct answer comes out, and reports one number: **joules per correct result**.

Speed benchmarks are everywhere. Honest energy comparisons are rare, because the numbers quoted in datasheets and whitepapers usually cover the chip alone and leave out cooling, control electronics, the classical host, and the repeated runs a probabilistic method needs before it converges. This project measures the whole thing, on the same task, on every machine, with the method published so anyone can repeat it.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-v0.2%20laptop%20vs%20GPU-orange)

---

## Contents

1. [The metric](#the-metric)
2. [Architecture](#architecture)
3. [Measurement protocol](#measurement-protocol)
4. [Task 1: H2 ground state](#task-1-h2-ground-state)
5. [Results so far](#results-so-far)
6. [Run it yourself](#run-it-yourself)
7. [What is inside the energy boundary](#what-is-inside-the-energy-boundary)
8. [Backends and roadmap](#backends-and-roadmap)
9. [Known limitations](#known-limitations)
10. [Contributing](#contributing)
11. [Citing](#citing)

---

## The metric

For a task with a known reference answer and a stated tolerance:

```
                      t_end
   E_result   =   ∫        P(t) dt          [joules]
                      t_start
```

where `t_start` is the moment the task begins on the machine under test, `t_end` is the moment an answer is produced **and verified** to be within tolerance of the reference, and `P(t)` is the total power drawn by the machine during that window.

Three rules make the number honest:

| Rule | Why it matters |
|---|---|
| The clock runs until the answer is **verified correct**, not until the program exits. | A fast wrong answer costs zero credit. Restarts, retries and re-sampling are all inside the window. |
| The energy is **integrated from measured power**, never estimated from a rated TDP or a vendor figure. | Rated power and actual draw differ by large factors on every platform we have looked at. |
| The task, tolerance and reference answer are **fixed in code**, identical for every backend. | Otherwise two machines are solving two different problems. |

Alongside joules, every run records wall time, the number of measurement shots consumed (for sampling based methods), restart count, the final answer and its error. Joules is the headline. The rest is there so the joules can be questioned.

---

## Architecture

The benchmark is three small pieces that stay separate on purpose: a **task** that knows the problem and the reference answer, a **backend** that runs it on a specific machine, and a **meter** that measures the machine. A **runner** wires them together and writes one CSV row per run.

```mermaid
flowchart LR
    subgraph TASK["Task definition"]
        T1["Problem instance<br/>(Hamiltonian, dataset, prompt set)"]
        T2["Reference answer"]
        T3["Tolerance"]
    end

    subgraph RUNNER["Runner"]
        R1["Start meter"]
        R2["Execute task<br/>on backend"]
        R3["Verify answer<br/>against reference"]
        R4{"Within<br/>tolerance?"}
        R5["Stop meter"]
        R6["Write CSV row"]
    end

    subgraph BACKEND["Backend (machine under test)"]
        B1["Local CPU / GPU simulator"]
        B2["Cloud GPU"]
        B3["FPGA board"]
        B4["Remote QPU"]
    end

    subgraph METER["Meter"]
        M1["macOS powermetrics"]
        M2["nvidia-smi / NVML"]
        M3["USB / inline power analyser"]
        M4["Vendor disclosed figures<br/>(flagged as unmeasured)"]
    end

    TASK --> R1 --> R2
    R2 <--> BACKEND
    R1 -. samples .-> METER
    R2 --> R3 --> R4
    R4 -- no, restart --> R2
    R4 -- yes --> R5 --> R6
    METER -. integrated joules .-> R6
```

Each backend pairs with the meter that can actually see it. A laptop is metered by the OS power telemetry. A GPU is metered by NVML. A development board is metered by a power analyser on its supply line. A remote quantum processor cannot be metered by us at all, so runs on it record the vendor's disclosed system power together with our measured shot count and wall time, and the row is flagged as **unmeasured** so nobody mistakes it for a reading.

### Code layout

```
energy-per-result/
├── epr/
│   └── run_h2.py        # task 1, meter, runner (v0.1 keeps them in one file)
├── results/
│   └── results.csv      # every run ever made, appended, never edited
├── LICENSE              # Apache-2.0
└── README.md
```

The single file layout is deliberate for v0.1: a reviewer should be able to read the whole method in one sitting. Splitting into `tasks/`, `backends/` and `meters/` happens when the second task and second backend land, so that the abstraction is drawn around two real cases rather than guessed in advance.

---

## Measurement protocol

The runner does not start the clock until the meter has produced its first live sample, and it does not stop until the answer has been checked. This is the sequence for one run:

```mermaid
sequenceDiagram
    participant R as Runner
    participant M as Meter
    participant B as Backend
    participant V as Verifier

    R->>M: launch sampler
    M-->>R: first live sample (meter is ready)
    Note over R: t_start
    loop until verified or restart cap
        R->>B: run task from fresh random start
        B-->>R: candidate parameters
        R->>V: evaluate candidate exactly
        V-->>R: energy, error vs reference
    end
    Note over R: t_end
    R->>M: stop sampler
    M-->>R: ∫ P dt over [t_start, t_end]
    R->>R: append row to results.csv
```

Power is integrated using the real timestamp gap between consecutive samples, not the nominal sampling interval, because OS telemetry tools do not sample at exactly the rate they are asked for. The sample count is written to every row so that low resolution runs are visible.

Every row in `results/results.csv` carries:

| Column | Meaning |
|---|---|
| `timestamp_utc` | When the run finished |
| `task` | Task identifier, e.g. `h2_vqe` |
| `machine` | Architecture and hostname of the machine under test |
| `backend` | Execution backend, e.g. `aer_simulator` |
| `shots_total` | Measurement shots consumed across the whole run, including restarts |
| `restarts` | How many optimisation attempts it took |
| `seconds` | Metered wall time from `t_start` to `t_end` |
| `joules` | Integrated energy over the same window |
| `energy_ha` | The answer the run produced |
| `abs_error_ha` | Distance from the reference answer |
| `correct` | Whether it landed inside tolerance |

The CSV is append only. Runs are never deleted or edited, including bad ones. If a method changes, the old rows stay and the new method gets a new backend or task name.

---

## Task 1: H2 ground state

The first task is the ground state energy of the hydrogen molecule, chosen because it is the smallest problem that runs end to end on a laptop, a GPU, a simulator and a real quantum processor, and because the exact answer is known.

| Item | Value |
|---|---|
| System | H2 at 0.735 Å bond length, STO-3G basis |
| Qubit mapping | Parity mapping with two qubit reduction, 2 qubits |
| Hamiltonian | 5 Pauli terms: II, IZ, ZI, ZZ, XX |
| Reference answer | −1.8572750 Ha (electronic energy, exact diagonalisation) |
| Tolerance | 1.6 mHa, the standard definition of chemical accuracy |
| Method | Variational quantum eigensolver, single parameter ansatz |
| Optimiser | COBYLA, two stage shot schedule |

### The ansatz

The ground state of this Hamiltonian lives in the span of |01⟩ and |10⟩, so one rotation angle is enough to reach it exactly. This is the same ansatz used in the original superconducting hardware demonstrations of H2, which makes results comparable to the published literature.

```
     q0: ──X───────■──
                   │
     q1: ──RY(θ)───⊕──
```

Starting from |01⟩ (the Hartree Fock state), the RY rotation and CNOT produce cos(θ/2)|01⟩ + sin(θ/2)|10⟩. The optimiser searches θ.

### Why two stages

Shot noise sets a floor on how precisely any single energy evaluation can be known. At 1,024 shots the standard error on the energy is about 0.03 Ha, twenty times larger than the 1.6 mHa tolerance. No optimiser can converge inside a target smaller than the noise it is reading. The protocol therefore runs a coarse search at 1,024 shots to find the neighbourhood, then a fine search at 65,536 shots to settle, then evaluates the final parameters exactly to decide whether the answer counts.

```mermaid
flowchart TD
    S["Random θ₀ in [0, 2π)"] --> C["Stage 1: COBYLA at 1,024 shots<br/>up to 60 evaluations"]
    C --> F["Stage 2: COBYLA at 65,536 shots<br/>up to 40 evaluations, warm start from stage 1"]
    F --> X["Exact evaluation of final θ<br/>(statevector, no sampling)"]
    X --> Q{"|E − E_ref| ≤ 1.6 mHa ?"}
    Q -- yes --> OK["Correct. Stop clock."]
    Q -- no --> RS{"Restarts left?"}
    RS -- yes --> S
    RS -- no --> MISS["Miss. Stop clock, record as incorrect."]
```

Exact verification matters for a reason that showed up on the very first run: the optimiser's own reported minimum was *below* the true ground state, which is physically impossible. It was reporting its luckiest noisy sample. The benchmark never trusts the optimiser's number. It re-evaluates the parameters it found and judges that.

Shot accounting counts two measurement bases per energy evaluation (the Z basis covers IZ, ZI and ZZ together; the X basis covers XX), multiplied by the shots at that stage, summed over every evaluation in every restart.

---

## Results so far

Same task, same tolerance, same code. Two machines so far.

| Backend | Meter | What the meter sees | Runs | Correct | Median J / result | Median shots |
|---|---|---|---:|---:|---:|---:|
| Apple M1, Aer on CPU | macOS powermetrics | CPU + GPU + ANE package | 10 | 10 | **0.35** | 2.27 M |
| NVIDIA RTX 4090, Aer on GPU | NVML | GPU board only | 10 | 10 | **14.8** | 2.26 M |

The 4090 spends about 40 times the energy of the laptop to reach the same answer. That is not a surprise once you see why: a two qubit statevector cannot occupy a 450 W card, so the run pays the card's idle floor (about 20 W on this host) plus the launch overhead for every one of the roughly 200 circuit evaluations, and the answer arrives no faster. The two meters also see different things, which is covered in [What is inside the energy boundary](#what-is-inside-the-energy-boundary), so read the ratio as an honest first indication rather than a settled figure.

### Backend: Aer statevector simulator on Apple M1 (MacBook Pro 17,1)

Meter: macOS `powermetrics`, combined CPU + GPU + ANE package power, 100 ms nominal interval. Ten runs, 4 September 2026.

| Run | Restarts | Shots | Seconds | Joules | Error (mHa) | Correct |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2 | 4,397,056 | 0.4 | 0.539 | 1.19 | yes |
| 2 | 2 | 4,282,368 | 0.4 | 0.516 | 0.52 | yes |
| 3 | 1 | 2,271,232 | 0.3 | 0.358 | 0.37 | yes |
| 4 | 1 | 2,138,112 | 0.3 | 0.348 | 1.03 | yes |
| 5 | 1 | 1,886,208 | 0.3 | 0.336 | 0.81 | yes |
| 6 | 1 | 1,736,704 | 0.3 | 0.301 | 0.34 | yes |
| 7 | 4 | 8,400,896 | 0.4 | 0.989 | 0.18 | yes |
| 8 | 1 | 2,007,040 | 0.3 | 0.341 | 0.07 | yes |
| 9 | 1 | 2,273,280 | 0.3 | 0.350 | 0.84 | yes |
| 10 | 1 | 2,516,992 | 0.3 | 0.625 | 0.00 | yes |

**Summary: 10 of 10 correct. Median 0.354 J per correct result (min 0.301, max 0.989). Median 2.27 million shots.**

Two things are already visible in ten runs:

* **Restarts dominate the cost.** Run 7 needed four attempts and used roughly three times the energy of a single attempt run. On a real quantum processor, where each shot has a real price, this spread is the difference between a cheap answer and an expensive one.
* **Shots scale with the tolerance, not with the problem size.** Over 2 million shots for a two qubit problem is entirely a consequence of asking for chemical accuracy from sampled expectation values. Any energy comparison that quotes a quantum result without stating its tolerance and shot count is not comparable to anything.

### Backend: Aer statevector simulator on NVIDIA RTX 4090 (rented pod, Ubuntu 22.04, CUDA 12.4)

Meter: NVML board power via `nvidia-ml-py`, sampled every 20 ms. Host CPU is outside the container's view and is not included. Ten runs, 4 September 2026.

| Run | Restarts | Shots | Seconds | Joules | Error (mHa) | Correct |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 1 | 2,138,112 | 1.2 | 24.894 | 0.01 | yes |
| 2 | 1 | 2,260,992 | 0.3 | 8.635 | 0.65 | yes |
| 3 | 1 | 2,531,328 | 0.3 | 13.450 | 0.10 | yes |
| 4 | 1 | 2,265,088 | 0.3 | 13.414 | 0.91 | yes |
| 5 | 1 | 2,127,872 | 0.3 | 14.757 | 0.14 | yes |
| 6 | 2 | 5,052,416 | 0.4 | 19.011 | 1.58 | yes |
| 7 | 1 | 2,648,064 | 0.3 | 14.823 | 0.85 | yes |
| 8 | 2 | 4,276,224 | 0.4 | 19.102 | 0.52 | yes |
| 9 | 1 | 1,873,920 | 0.3 | 14.829 | 0.53 | yes |
| 10 | 1 | 2,127,872 | 0.3 | 14.888 | 0.91 | yes |

**Summary: 10 of 10 correct. Median 14.8 J per correct result (min 8.6, max 24.9). Median 2.26 million shots.**

Run 1 in any fresh process is a warm up run: it includes CUDA context creation and kernel loading, and costs three to four times the wall time of the runs that follow. A separate single run earlier in the same session, also a first run, came in at 27.7 J and 1.3 s for the same reason. Both are kept in the CSV. From v0.3 onward the runner will execute and discard one warm up run before the metered set, so that this is handled by rule rather than by reading the table.

The 4090 rows have 14 to 50 meter samples each against 3 on the laptop, so the GPU numbers are the better resolved of the two.

The full rows are in [`results/results.csv`](results/results.csv). Rows where the meter recorded zero samples are kept but carry `joules = 0` and are excluded from every summary above.

---

## Run it yourself

Requirements: Python 3.10 or newer, plus either macOS on Apple silicon (the `powermetrics` meter, needs `sudo`) or Linux with an NVIDIA GPU (the NVML meter). The runner picks the meter from the OS.

**macOS, Apple silicon**

```bash
git clone https://github.com/tech4biz-yasha/energy-per-result.git
cd energy-per-result
python3 -m venv .venv && source .venv/bin/activate
pip install qiskit qiskit-aer scipy numpy

# powermetrics needs root, so the runner runs as root
sudo .venv/bin/python epr/run_h2.py 10
sudo chown -R $(whoami) results
```

**Linux with an NVIDIA GPU**

```bash
git clone https://github.com/tech4biz-yasha/energy-per-result.git
cd energy-per-result
python3 -m venv .venv && source .venv/bin/activate
pip install "qiskit<2" qiskit-aer-gpu scipy numpy nvidia-ml-py   # aer-gpu 0.15 needs Qiskit 1.x
python epr/run_h2.py 10 --device GPU
```

`--device CPU` on the same machine runs Aer on the host instead, still metered by NVML, which gives a useful "GPU present but idle" control row.

Each run prints one line and appends one row:

```
run 3/10: E=-1.85690 err=0.00037 OK restarts=1 shots=2271232 0.3s 0.358J samples=3
```

If `samples` is zero the meter did not see the task. That happens when the task finishes faster than the meter's first interval; the runner already waits for the first live sample before starting, but very short tasks on very fast machines can still slip through. Treat any row with fewer than three samples as low resolution.

---

## What is inside the energy boundary

This is the part most energy claims get wrong, so it is stated explicitly for each backend. The boundary is drawn around **everything that has to be on for the answer to come out**.

```mermaid
flowchart TB
    subgraph LAPTOP["Laptop / workstation backend"]
        direction LR
        L1["CPU package"] --- L2["GPU"] --- L3["Neural engine"]
        L4["Memory, storage, display: not yet metered"]
    end

    subgraph GPU["Cloud GPU backend"]
        direction LR
        G1["GPU board power via NVML"] --- G2["Host CPU: not visible inside the container, not metered"] --- G3["PSU losses, cooling: not metered"]
    end

    subgraph FPGA["FPGA board backend (planned)"]
        direction LR
        F1["Whole board at the DC input"] --- F2["Host issuing the job"]
    end

    subgraph QPU["Remote QPU backend (planned)"]
        direction LR
        Q1["Cryostat / laser / trap"] --- Q2["Control electronics"] --- Q3["Classical host + optimiser"]
        Q4["All three vendor disclosed, none measured by us: flagged"]
    end
```

For the Apple silicon backend, `powermetrics` reports CPU, GPU and neural engine package power. It does not include DRAM, SSD, display or the power supply's own losses. That makes the laptop numbers a **lower bound**, and the README will say so until an inline wall power meter is added.

For the rented GPU backend, NVML reports the power drawn by the graphics card as a whole, including its memory and fans. It does not include the host CPU that runs Python and the optimiser, because a container on a shared host has no way to read it. That makes the GPU numbers a **lower bound too, with a different thing left out**. The laptop row is missing memory and PSU; the GPU row is missing the host. Until both are measured at the wall, the ratio between them is directional. The next GPU rows will come from a machine where RAPL is readable, so the host can be added back.

For remote quantum processors the honest position is that the benchmark cannot measure them and will not pretend to. Their rows will carry the vendor's disclosed number, the date it was disclosed, and a flag. If a vendor discloses chip power but not cryostat or control power, that row will carry exactly the components disclosed and nothing filled in.

---

## Backends and roadmap

The plan is one backend at a time, each with its own meter, each publishing its rows before the next starts.

```mermaid
gantt
    title Backend roadmap
    dateFormat  YYYY-MM-DD
    axisFormat  %b %Y
    section Classical
    Apple M1 via powermetrics (done)       :done,   a1, 2026-09-01, 7d
    NVIDIA RTX 4090 via NVML (done)        :done,   a2, 2026-09-04, 7d
    Linux CPU via RAPL                     :         a3, 2026-10-01, 14d
    section Quantum
    Aer on GPU with cuQuantum              :         q1, 2026-10-01, 14d
    IBM Quantum (vendor figures flagged)   :         q2, 2026-10-15, 21d
    IonQ and Rigetti via Braket (flagged)  :         q3, 2026-11-01, 21d
    section Edge
    AMD Kria KR260 with inline analyser    :         e1, 2026-11-01, 28d
    section Tasks
    Task 2 LLM inference tokens per joule  :         t2, 2026-11-01, 28d
    Task 3 QAOA MaxCut 8 to 16 nodes       :         t3, 2026-12-01, 28d
```

Milestones the project is working toward:

| Milestone | Definition of done |
|---|---|
| v0.1 | H2 on the local simulator with a working meter. Done. |
| v0.2 | Same task on an NVIDIA GPU with NVML metering. First cross machine comparison. **This release.** |
| v0.3 | Same task submitted to a real QPU. First measured versus disclosed comparison. |
| v0.4 | Second task (LLM inference). Meter and runner split into modules. |
| v1.0 | Three tasks, four backends, a written specification, and at least one independent group reproducing a row. |

---

## Known limitations

These are stated so nobody has to discover them.

* **Meter resolution.** `powermetrics` delivers roughly three to four samples per second in practice regardless of the requested interval, so a 0.3 s task is integrated from three samples. Sub second tasks on fast machines need either a longer task or a faster meter. Task 2 is being chosen partly to run long enough that this stops mattering.
* **Package power only.** The Apple silicon meter sees CPU, GPU and neural engine. Memory, storage and PSU losses are outside it. Laptop joules are a lower bound.
* **Simulator shots are free.** On the simulator, a shot costs a few microseconds of CPU. On real hardware a shot costs real time on an expensive machine. Shot counts are reported precisely so that the same run can be re-costed against any hardware's per shot figure.
* **Two machines, two boundaries.** The laptop meter and the GPU meter leave out different components, so the 40x figure is a first indication, not a measurement of the whole machine on either side. Wall power on both is the fix.
* **Ten runs per backend.** Enough to see the shape, not enough for tight error bars. Thirty or more per backend, with an idle baseline measured separately, is the target before any number is called final.
* **Warm up.** The first run in a fresh process on the GPU carries CUDA startup. It is in the CSV and in the table above. From v0.3 it is discarded by rule before metering starts.
* **Single parameter ansatz.** The H2 task uses the problem specific one parameter circuit. A hardware efficient ansatz with more parameters restarts far more often under shot noise and will be added as a variant, because the difference between the two is itself an energy result worth publishing.

---

## Contributing

The most useful contribution is a row from a machine this project has not seen. Run the task, commit the row, and open a pull request that states the machine, the meter, and what the meter can and cannot see. A row with a clearly stated boundary is worth more than a row with a smaller number.

Issues are open for each roadmap item above. If you have access to hardware on the list, say so in the issue and the task will be shaped to fit.

Method disagreements are welcome and should be raised as issues, with the specific row or protocol step they concern.

---

## Citing

If you use the benchmark or its results, please cite the repository. A Zenodo DOI will be minted at the v0.1 tag and added here.

```bibtex
@software{khandelwal2026energyperresult,
  author  = {Yasha Khandelwal},
  title   = {energy-per-result: a vendor neutral joules per correct result benchmark for classical, GPU, FPGA and quantum machines},
  year    = {2026},
  url     = {https://github.com/tech4biz-yasha/energy-per-result},
  license = {Apache-2.0}
}
```

Author: Yasha Khandelwal, ORCID 0009-0005-2166-4951.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
