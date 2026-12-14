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
| Reference answer | −1.8572750 Ha, the electronic energy from exact diagonalisation in the STO-3G basis. With the nuclear repulsion of 0.7199690 Ha the total energy is −1.1373060 Ha |
| Tolerance | 1.6 mHa, the standard definition of chemical accuracy, measured against the exact result in this basis and not against experiment |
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

### What the run knows in advance

This circuit can reach the ground state exactly, so a run has no approximation error to pay for. What is left is finding one angle from noisy energy readings, which makes this a sampling task and an optimiser task and little else. Each attempt starts from the Hartree Fock state with θ drawn at random from [0, 2π), and the angle it ends on is judged by an exact evaluation with no sampling. That exact check exists only because the problem is small enough to simulate; it is not available on a problem of useful size. The result table should be read with all three facts in mind.

### Two ways the energy is read

The repository holds two runners for this task, and they read the energy differently.

| Runner | Task name in the rows | How one energy evaluation is read |
|---|---|---|
| `epr/run_h2.py` | `h2_vqe` | Qiskit Aer's `EstimatorV2` computes the exact expectation value and adds Gaussian noise whose standard deviation is 1/√shots. **No shot is drawn.** The shot count in these rows is what the schedule would cost on a machine that draws shots |
| `epr/run_h2_shots.py` | `h2_vqe_shots` | The circuit is measured in the Z basis and in the X basis with a stated number of shots, and the energy is computed from the counts. Every shot in these rows was drawn by the simulator inside the metered window |

The first runner's behaviour is read from the Aer source (`qiskit_aer/primitives/estimator_v2.py`, versions 0.15.1 and 0.18.4) and held by a test in this repository: asked for a precision of 1e-9, which would need about 10^18 shots, the estimator returns the exact value to six decimal places. Two things follow for the `h2_vqe` rows. Their joules are the measured cost of the energy evaluations a run makes, 29 to 39 of them in a single attempt run, with nothing added for shots. And the noise those runs saw was a model: 3.9 mHa at 65,536 shots, where the real shot noise of this Hamiltonian is 0.98 mHa at the ground state angle and at most 3.1 mHa at any angle (`shot_standard_error` in `epr/run_h2_shots.py` works these out from the outcome probabilities).

The `h2_vqe` rows stay in `results/results.csv` unchanged. The first rows of the shot-drawing runner are in `results/results_shots.csv`, and rows from its current version go to `results/results_shots_v2.csv`.

### Why two stages

Shot noise sets a floor on how precisely any single energy evaluation can be known. At 1,024 shots the noise the first runner works under is about 0.03 Ha, twenty times larger than the 1.6 mHa tolerance (drawn shots give 0.006 to 0.025 Ha at that count, depending on the angle). No optimiser can converge inside a target smaller than the noise it is reading. The protocol therefore runs a coarse search at 1,024 shots to find the neighbourhood, then a fine search at 65,536 shots to settle, then evaluates the final parameters exactly to decide whether the answer counts.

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

Shot accounting counts two measurement bases per energy evaluation (the Z basis covers IZ, ZI and ZZ together; the X basis covers XX), multiplied by the shots at that stage, summed over every evaluation in every restart. In `h2_vqe` rows this is an accounting figure, as described under [Two ways the energy is read](#two-ways-the-energy-is-read). In `h2_vqe_shots` rows it is the number of shots drawn.

### The shot-drawing runner

`epr/run_h2_shots.py` keeps the task, the ansatz, the optimiser settings and the exact check, and changes four things.

1. **Shots are drawn.** Each evaluation runs the two measured circuits and computes the energy from the counts.
2. **Three energies are recorded for every run:** the exact energy at the final angle, which decides whether the run counts; a fresh evaluation at that angle from fine stage shots, which is the run's own estimate; and the value the optimiser reported. `sampled_correct` records whether the run's own estimate was inside the tolerance, which is the only check a machine too large to simulate could apply. `energy_sampled_se_ha` is the error bar of that estimate, worked out from its counts alone.
3. **The tolerance is an option, and the fine stage shots follow it.** Shot noise falls as one over the square root of the shots, so the fine stage uses 65,536 × (1.6 mHa / tolerance)² shots per basis: 6,711 at 5 mHa, 65,536 at 1.6 mHa and 671,089 at 0.5 mHa. The coarse stage stays at 1,024. The shot count is therefore set by rule; what a sweep over the three tolerances measures is the joules and the two success counts.
4. **Runs are metered together.** Before its first window each tolerance gets one warm up run, which is discarded. A window is an idle reading with the process asleep, then its runs back to back inside one metered stretch. Each run's joules are the window's mean power multiplied by that run's own wall time, and `joules_net` is the same with the idle power subtracted. A run of a few tenths of a second is too short for the meter on its own; the window is long enough for it. The cost is that every run in a window is charged at the same mean power.

Joules per correct result is the energy of all the runs, correct or not, divided by the number of correct ones. Joules per accepted result divides the same energy by the number of runs whose own estimate was inside the tolerance. With no exact reference a run can only be judged that way, and a run that fails it is run again.

Three further things came out of a review of the first measured rows, and the runner now does them.

* **The tolerances can be interleaved.** With `--rounds`, every round visits each tolerance once, each visit with its own idle reading and its own window, and each round takes the tolerances in a different order: with three tolerances, six rounds use each of the six possible orders once. A slow drift of the idle power over a session then falls on every tolerance alike, and no tolerance always runs straight after the same one. Without it, each tolerance gets one window, as in the first rows.
* **On Linux the meter is a process of its own.** `epr/gpu_meter.py` takes a reading every 20 ms by default and writes each one as a line with a wall clock time, three NVML power readings and the GPU temperature, and the runner only notes the time at which each idle reading and each window starts and ends. The meter and the work no longer share a Python interpreter. `--meter in-process` keeps the meter thread inside the runner, which is how the first rows were taken.
* **Three power readings are logged, and the row says which one it used.** NVML gives a power usage reading, which the first rows used, and two fields it calls power instant and power average. NVIDIA's `nvidia-smi` documentation describes the instantaneous draw as the last measured power draw for the entire board and the average draw as the average for the last second. The window's power is taken from the instant reading where the driver gives it and from the usage reading otherwise; `power_field` records which, and `window_watts_usage` holds the same window read from the usage reading so the two can be compared.

The runner also counts the energy evaluations of each stage and the time spent inside them, so the split of a run's time between evaluations and shots is recorded and does not have to be fitted.

The first measured rows are in `results/results_shots.csv` and keep the 30 columns they were written with. Rows from the current runner go to `results/results_shots_v2.csv`, which has those 30 columns and the ten at the foot of this table:

| Column | Meaning |
|---|---|
| `timestamp_utc`, `task`, `machine`, `backend`, `meter` | As in `results.csv`; `task` is `h2_vqe_shots` and `backend` is `aer_shots_cpu` or `aer_shots_gpu` |
| `window_id`, `window_runs` | Which metered window the run belongs to, and how many runs that window held |
| `tolerance_ha` | The tolerance the run was judged against |
| `shots_coarse`, `shots_fine`, `shots_total` | Shots per basis in each stage, and all shots drawn in the run |
| `restarts` | How many attempts the run took |
| `seconds` | The run's own wall time |
| `joules`, `joules_net` | Window mean power times `seconds`, and the same above idle |
| `window_watts`, `idle_watts`, `window_seconds`, `window_samples` | Mean power in the window, mean power in the idle reading, the time the meter integrated over, and its sample count |
| `theta_start`, `theta_final` | The random starting angle and the final angle of the attempt that gave the answer |
| `energy_exact_ha`, `energy_sampled_ha`, `energy_optimiser_ha` | The three energies described above |
| `abs_error_exact_ha`, `abs_error_sampled_ha` | Their distances from the reference answer |
| `correct`, `sampled_correct` | Inside the tolerance by the exact check, and by the run's own estimate |
| `qiskit`, `qiskit_aer` | Library versions |
| `round` | Which pass over the list of tolerances the window belongs to |
| `evals_coarse`, `evals_fine` | Energy evaluations in each stage, over all attempts; the fine count includes the fresh estimate of each attempt. `shots_total` is two bases times (1,024 × `evals_coarse` + `shots_fine` × `evals_fine`) |
| `seconds_coarse`, `seconds_fine` | Wall time spent inside those evaluations |
| `energy_sampled_se_ha` | The error bar of `energy_sampled_ha`, from the counts of that one evaluation |
| `window_temp_c`, `idle_temp_c` | Mean GPU temperature in the window and in its idle reading (own-process meter only) |
| `power_field`, `window_watts_usage` | Which NVML reading `window_watts` was taken from, and the window's mean power by the usage reading |

---

## Results so far

Same task, same tolerance, same code. Two machines so far.

| Backend | Meter | What the meter sees | Runs | Correct | Median J / result | Median shots |
|---|---|---|---:|---:|---:|---:|
| Apple M1, Aer on CPU | macOS powermetrics | CPU + GPU + ANE package | 10 | 10 | **0.35** | 2.27 M |
| NVIDIA RTX 4090, Aer on GPU | NVML | GPU board only | 10 | 10 | **14.8** | 2.26 M |

The 4090 spends about 40 times the energy of the laptop to reach the same answer. That is not a surprise once you see why: a two qubit statevector cannot occupy a 450 W card, so the run pays the card's idle floor (about 20 W on this host) plus the launch overhead for every one of its energy evaluations, 29 to 39 in a single attempt run, and the answer arrives no faster. These are `h2_vqe` rows, in which no shot is drawn, so the ratio compares the cost of those evaluations on the two machines. The two meters also see different things, which is covered in [What is inside the energy boundary](#what-is-inside-the-energy-boundary), so read the ratio as an honest first indication rather than a settled figure.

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
* **The shot count in these rows is an accounting figure.** The schedule comes to over 2 million shots for a two qubit problem, and on a machine that draws shots that count would be set by the tolerance and not by the problem size. In these rows the simulator did not draw them, so the joules above do not contain their cost. The shot-drawing runner measures the version that does. Any energy comparison that quotes a quantum result without stating its tolerance and shot count is not comparable to anything.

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

Run 1 in any fresh process is a warm up run: it includes CUDA context creation and kernel loading, and costs three to four times the wall time of the runs that follow. A separate single run earlier in the same session, also a first run, came in at 27.7 J and 1.3 s for the same reason. Both are kept in the CSV. The shot-drawing runner executes and discards one warm up run before its metered window, so that this is handled by rule rather than by reading the table.

The 4090 rows have 14 to 50 meter samples each against 3 on the laptop, so the GPU numbers are the better resolved of the two.

The full rows are in [`results/results.csv`](results/results.csv). Rows where the meter recorded zero samples are kept but carry `joules = 0` and are excluded from every summary above.

### Task 1 with drawn shots

#### First session

Backend: Aer statevector simulator on an NVIDIA RTX 4090 (rented pod), Qiskit 1.4.6, Aer 0.18.4. Meter: NVML board power via `nvidia-ml-py`; the host CPU is outside the container's view and is not included. Three windows of 30 runs, one per tolerance, 13 December 2026, with the meter thread inside the runner's process (repository revision `b18029f`).

| Tolerance | Fine stage shots per basis | Runs | Correct by exact check | Correct by own sampled estimate | Median shots drawn | Median seconds | Window power (W) | Idle power (W) | J per correct result | J above idle per correct result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 mHa | 6,711 | 30 | 30 | 27 | 267,086 | 2.095 | 56.04 | 54.81 | **124.65** | **2.73** |
| 1.6 mHa | 65,536 | 30 | 30 | 28 | 2,259,968 | 5.245 | 58.12 | 56.15 | **327.99** | **11.12** |
| 0.5 mHa | 671,089 | 30 | 30 | 27 | 21,521,952 | 12.698 | 61.30 | 58.11 | **793.20** | **41.22** |

The windows lasted 66.7 s, 169.3 s and 388.2 s and hold 663, 1,089 and 1,160 meter samples. Joules per correct result is the energy of all 30 runs in a window divided by the number of correct runs.

What these 90 rows show:

* **The card's idle draw is nearly all of the energy.** The idle reading was 54.8 to 58.1 W and the windows ran at 56.0 to 61.3 W, so the task added 1.2 W, 2.0 W and 3.2 W. Between 95% and 98% of each window's joules would have been spent by the card doing nothing. Both columns are printed for that reason: the first is what the answer cost on this card, the second is what the task added to it. Which one leads depends on the machine. This card was rented for the task alone, so its whole draw is what the answers cost, and the first column leads here. On a machine shared with other work, the figure above idle is the closer one.
* **Energy grows far more slowly than shots.** From 5 mHa to 0.5 mHa the fine stage shots rise 100 times and the median shots drawn rise about 81 times. Joules per correct result rise 6.4 times, and joules above idle rise 15 times. A simulator samples a stored two qubit state, so a hundred times the shots does not cost a hundred times the energy. On hardware that pays for each shot in machine time, the shot column is the one to re-cost.
* **The exact check passed all 90 runs. The run's own estimate passed 82.** In the other eight, the final angle was inside the tolerance, and the fresh estimate drawn at that angle landed outside it, at 1.05 to 1.81 times the tolerance. The shot rule holds the standard error of that estimate at about 0.61 of the tolerance at the ground state angle (`shot_standard_error`), and a normal spread of that width puts about one estimate in ten outside. Eight of 90 is in line with that. A machine too large to simulate would have only this second column, and would have to spend more shots on the final reading to trust it. The table below takes that view.
* **The optimiser's reported minimum was below the true ground state in 87 of the 90 runs.** It reports the lowest of many noisy evaluations, and the lowest of many noisy readings is biased low, so this is expected. No state has an energy below the ground state, so a reported value under it looks better than is possible. It is a sign of noise and cannot be a result, which is why that number is recorded and never used to judge a run (see [Why two stages](#why-two-stages)).
* **One run in 90 needed a second attempt.** It is in the 1.6 mHa window.

Judged by the run's own estimate, the same rows read:

| Tolerance | Runs | Accepted | J per accepted result | J above idle per accepted result |
|---:|---:|---:|---:|---:|
| 5 mHa | 30 | 27 | **138.50** | **3.04** |
| 1.6 mHa | 30 | 28 | **351.42** | **11.92** |
| 0.5 mHa | 30 | 27 | **881.33** | **45.80** |

In a workflow with no exact reference the eight runs outside the tolerance would be rejected and run again, so this is the cost such a workflow would see: 7% to 11% above the cost per correct result. Every one of the eight had passed the exact check, so here a rejection is shot noise alone. An ansatz that is not exact for its problem brings the opposite error as well: a run accepted on its own estimate while its state is off. These rows hold the estimate without its error bar; rows from the current runner hold both.

Where the run time goes: a least squares fit of run time against the number of energy evaluations and the number of shots drawn gives 89 ms per evaluation (standard error 5 ms) and 0.44 microseconds per shot (standard error 0.01 microseconds), with R² of 0.91. On that split the shots are about 4% of the run time at 5 mHa, 24% at 1.6 mHa and 75% at 0.5 mHa. The fit is rough. It puts the median run at 3.45 s, 4.11 s and 12.84 s where the runs it used took 2.10 s, 5.19 s and 12.70 s, so one cost per evaluation does not describe all three tolerances. These rows do not record evaluations, so the counts are worked back from the shot totals, and the fit uses 89 of the 90 runs: the run with a second attempt is left out because its total can be split two ways. Each of those runs made 28 to 44 evaluations. Rows from the current runner record the evaluations and the time inside them, which replaces the fit with a measurement.

The counts, the joules per result and the fit in this section are rebuilt from the rows by `python epr/analyse_shots.py results/results_shots.csv`.

Four things to hold against these rows:

* The meter asks for a sample every 20 ms and delivered about 10, 6 and 3 samples per second in the three windows. The windows are long enough that each still holds several hundred samples. The falling rate suggests the meter thread and the work were competing inside one Python process, which is why the current runner puts the meter in a process of its own.
* The idle reading rose across the session, from 54.81 W to 56.15 W to 58.11 W, so each window is set against the idle reading taken just before it. With one window per tolerance, the drift still leans on the tolerances unequally, and the GPU temperature was not recorded. The current runner interleaves the tolerances and records the temperature.
* Of the 90 run times, 82 sit within 10 ms of a multiple of 0.1 s. The cause has not been traced; the second session, with the meter in its own process, shows far less of it. It bounds how finely the energy is shared between the runs of a window, and leaves the window totals untouched.
* These rows come from a different rented pod than the `h2_vqe` rows above, with a different idle draw and a different way of metering, so the two sets of 4090 figures are not a like for like pair.

The full rows are in [`results/results_shots.csv`](results/results_shots.csv).

#### Second session: interleaved rounds and a meter in its own process

Backend: Aer statevector simulator on an NVIDIA RTX 4090 in a different rented pod from the first session (host CPU AMD Ryzen 9 7950X, driver 595.112.13), Python 3.12.3, Qiskit 1.4.6, qiskit-aer-gpu 0.18.4. Meter: `epr/gpu_meter.py` in a process of its own, NVML instant reading; the host CPU is not included. Six rounds over the three tolerances in six different orders, five runs per window, 18 windows, 14 December 2026, repository revision `baec34f`, from the first command under [Run it yourself](#run-it-yourself).

| Tolerance | Runs | Correct by exact check | Accepted by own estimate | Median shots drawn | Median seconds | J per correct result | J above idle per correct result | J per accepted result | J above idle per accepted result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 mHa | 30 | 30 | 25 | 267,086 | 0.291 | **16.68** | 0.15 | **20.02** | 0.18 |
| 1.6 mHa | 30 | 30 | 28 | 2,333,696 | 1.011 | **57.32** | 0.39 | **61.42** | 0.42 |
| 0.5 mHa | 30 | 30 | 25 | 24,192,996 | 2.727 | **149.90** | 4.14 | **179.88** | 4.97 |

What these 90 rows show:

* **The idle draw has two levels, and the tables use the higher one.** Before the runner started, the bare card drew 14.6 W (248 readings over 5 s). With the runner started and asleep between windows, the 18 idle readings were 51.09 to 51.69 W. The step is in the meter log: its first 23 readings are between 14.3 and 15.0 W and every later reading is between 49.8 and 54.3 W. About 37 W of what these tables call idle is therefore the card held open by the runner's process before any run is made, and the figures above idle are what the runs add on top of that.
* **The energy above idle is resolved at 0.5 mHa only.** The six 0.5 mHa windows each added between 1.06 and 1.78 W to their idle reading. The six 1.6 mHa windows added between 0.00 and 0.68 W, and the six 5 mHa windows between minus 0.11 and 0.96 W, while the idle readings themselves have a standard deviation of 0.18 W. The 5 mHa windows lasted 1.2 to 2.2 s, and the power reading takes a new value about twice a second, so each held only a few distinct readings. The figures above idle at 5 and 1.6 mHa are at the level of that noise. The full draw figures do not have this problem: they rest on a window power of 51.4 to 53.1 W and are set almost entirely by the run time.
* **What the power readings are.** The usage reading, which the first session used, equals NVML's average reading in 14,810 of the 14,811 readings of the session, so on this card and driver it is the one second average. The instant reading and the usage reading both took a new value about twice a second during the session (a median of 508 ms between changes) and about once a second on the bare card. The meter asked 50 times a second and was served 47.4 times a second, so it read the same value about two dozen times in a row, and energy cannot be shared between runs more finely than about half a second. Over a window the two readings differ by at most 0.50 W at 5 mHa, 0.22 W at 1.6 mHa and 0.16 W at 0.5 mHa.
* **The meter in its own process kept its rate.** It delivered 14,811 readings over 312.5 s with a longest gap of 80 ms, against 3 to 10 readings a second in the first session. Of the 90 run times, 30 sit within 10 ms of a multiple of 0.1 s, against 82 of 90 in the first session. Two things changed between the sessions, the meter moved out of the runner's process and the pod is a different machine, so these rows do not say which of the two removed the pattern.
* **No drift this time.** The idle reading stayed between 51.09 and 51.69 W while the GPU temperature rose from 34 to 39 °C over the session.
* **Where the run time goes, measured.** Energy evaluations are 94%, 98% and 99% of the run time at 5, 1.6 and 0.5 mHa. A coarse evaluation (1,024 shots per basis) took 6.3 ms, 11.3 ms and 7.5 ms in the three groups of runs. A fine evaluation took 9.3 ms at 6,711 shots per basis, 45.4 ms at 65,536 and 147.4 ms at 671,089. So the fixed cost of an evaluation on this pod is roughly 6 to 11 ms, and the cost of a shot is not one figure: between the first two fine sizes it is 0.31 microseconds per shot, and between the last two it is 0.084. This is why a single cost per evaluation and a single cost per shot again fit poorly (14.3 ms and 0.096 microseconds, R² of 0.92, with the median 5 mHa run put at 0.57 s where 0.29 s was measured).
* **The error bar behaves as an error bar should.** The exact energy lay within one error bar of the run's own estimate in 62 of the 90 runs and within two in 85, where a normal spread gives about 68% and 95%. The run's own estimate accepted 78 of the 90 runs, and all 12 it rejected had passed the exact check. Counting only accepted results raises the cost by 20% at 5 and 0.5 mHa and by 7% at 1.6 mHa.
* **The optimiser's reported minimum was below the ground state in 84 of the 90 runs, and six runs needed a second attempt** (two at 5 mHa, three at 1.6 mHa, one at 0.5 mHa).

The two sessions side by side: with the same card model, the same task and the same Qiskit and Aer versions, the second session spent 7.5, 5.7 and 5.3 times fewer joules per correct result than the first at 5, 1.6 and 0.5 mHa. The board power was close in both (51.8 to 52.8 W in the runs here, 56.0 to 61.3 W there). The run time is what differs: the median run was 7.2, 5.2 and 4.7 times shorter here. The sessions differ in the pod and in where the meter ran, and the first pod's host CPU was not recorded, so the rows do not say how much of that each accounts for. They do show that the joules a board meter reports for this task follow the run time, and that the run time is set by more than the card model.

Three things to hold against these rows:

* The 5 mHa windows are too short for this meter, as described above. A later session should size each window by time, so that every window holds enough distinct power readings.
* The idle reading is taken with the runner's process holding the card open. Against the bare card the runs would be charged more.
* This is one session on one rented card, with the host CPU outside the meter.

The rows are in [`results/results_shots_v2.csv`](results/results_shots_v2.csv) and the meter's readings in [`results/meter_logs/h2_shots_20261214T054701Z.csv`](results/meter_logs/h2_shots_20261214T054701Z.csv). The run's printed lines, the pod's driver and package versions and the bare card readings are under [`docs/evidence/2026-12-14-rtx4090/`](docs/evidence/2026-12-14-rtx4090/). The figures in this subsection are rebuilt by:

```bash
python epr/analyse_shots.py results/results_shots_v2.csv --meter-log results/meter_logs/h2_shots_20261214T054701Z.csv --meter-log docs/evidence/2026-12-14-rtx4090/bare_idle_check.csv
```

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
pip install "qiskit<2" qiskit-aer-gpu scipy numpy nvidia-ml-py   # the shot-drawing rows used qiskit 1.4.6 and qiskit-aer-gpu 0.18.4
python epr/run_h2.py 10 --device GPU
```

`--device CPU` on the same machine runs Aer on the host instead, still metered by NVML, which gives a useful "GPU present but idle" control row.

**The shot-drawing runner**

```bash
# Linux with an NVIDIA GPU: six rounds over the three tolerances, five runs per window, meter in its own process
python epr/run_h2_shots.py --runs 5 --rounds 6 --tolerance-mha 5 1.6 0.5 --device GPU

# the method of the first rows: one window of 30 runs per tolerance, meter thread inside the runner
python epr/run_h2_shots.py --runs 30 --tolerance-mha 5 1.6 0.5 --device GPU --meter in-process

# macOS, Apple silicon
sudo .venv/bin/python epr/run_h2_shots.py --runs 30 --tolerance-mha 5 1.6 0.5

# any machine, no meter: checks the task and writes nothing
python epr/run_h2_shots.py --runs 3 --dry-run

# rebuild the quoted figures from a results file
python epr/analyse_shots.py results/results_shots.csv
```

It prints one line per window, and with `--rounds` one line per tolerance at the end, and appends one row per run to `results/results_shots_v2.csv`. The readings of the own-process meter go to a file under `results/meter_logs/`.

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
| v0.3 | The H2 task with drawn shots: exact and sampled energy recorded for every run, a tolerance sweep at 5, 1.6 and 0.5 mHa, runs metered in one window with an idle reading. The runner and measured rows from two sessions on rented NVIDIA RTX 4090 pods are in the repository. |
| v0.4 | Same task submitted to a real QPU. First measured versus disclosed comparison. |
| v0.5 | Second task (LLM inference). Meter and runner split into modules. |
| v1.0 | Three tasks, four backends, a written specification, and at least one independent group reproducing a row. |

---

## Known limitations

These are stated so nobody has to discover them.

* **Meter resolution.** `powermetrics` delivers roughly three to four samples per second in practice regardless of the requested interval, so a 0.3 s task is integrated from three samples. Sub second tasks on fast machines need either a longer task or a faster meter. The shot-drawing runner meters all its runs in one window for this reason. Task 2 is being chosen partly to run long enough that this stops mattering.
* **The GPU power reading is slow.** On the RTX 4090 of the second shot-drawing session, NVML's power readings took a new value about twice a second, and the usage reading was the one second average. A window of a second or two holds only a few distinct readings, so short windows give a poorly resolved power.
* **Package power only.** The Apple silicon meter sees CPU, GPU and neural engine. Memory, storage and PSU losses are outside it. Laptop joules are a lower bound.
* **Simulator shots are cheap, and in the `h2_vqe` rows they were not drawn.** Those rows read each energy from an estimator that adds modelled noise to the exact value, so their joules hold no shot cost at all. In `h2_vqe_shots` rows the shots are drawn, but drawing a shot on the simulator is sampling from a stored two qubit state, far cheaper than a shot on real hardware, where it costs real time on an expensive machine. Shot counts are reported precisely so that the same run can be re-costed against any hardware's per shot figure.
* **The exact check is a simulator's privilege.** A run counts as correct when the exact energy at its final angle is inside the tolerance. A machine too large to simulate has only its own sampled estimate, which is why the shot-drawing runner records both.
* **Two machines, two boundaries.** The laptop meter and the GPU meter leave out different components, so the 40x figure is a first indication, not a measurement of the whole machine on either side. Wall power on both is the fix.
* **Ten runs per backend.** Enough to see the shape, not enough for tight error bars. Thirty or more per backend, with an idle baseline measured separately, is the target before any number is called final, and is what the shot-drawing runner does by default.
* **Warm up.** The first run in a fresh process on the GPU carries CUDA startup. It is in the CSV and in the table above. The shot-drawing runner discards it by rule before metering starts.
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
