"""Rebuild the figures quoted for the shot-drawing H2 runs from a results file.

    python epr/analyse_shots.py results/results_shots.csv
    python epr/analyse_shots.py results/results_shots_v2.csv
    python epr/analyse_shots.py --meter-log results/meter_logs/h2_shots_20261214T054701Z.csv

For each tolerance it prints the counts, the joules per correct result and the joules per accepted result. A result
is correct when the exact energy at the final angle is inside the tolerance. It is accepted when the run's own
sampled estimate is inside the tolerance, which is the only judge a machine with no exact reference has.

It then splits the run time into a cost per energy evaluation and a cost per shot, by a least squares fit of
    seconds = a * evaluations + b * shots drawn
over the runs. Files written by the current runner record the evaluations of each run. The first rows do not, so
there the count is worked back from the shot total, which is two bases times (1,024 shots for each coarse
evaluation plus the fine stage shots for each fine one); a run whose total can be split in more than one way is
left out of the fit and counted.

For files that record them it also prints the measured time per evaluation in each stage, the spread of the idle
readings and of the GPU temperature, the power each window added above its idle reading, and how often the exact
energy lay inside the error bar of the run's own estimate.

With --meter-log it summarises a file written by epr/gpu_meter.py: how many readings it holds, how often each power
reading changed its value, and how often the usage reading equals the average reading.
"""
import argparse, csv
from collections import OrderedDict

import numpy as np

EXACT = -1.8572750302
SHOTS_COARSE = 1024
MAX_COARSE, MAX_FINE = 60, 41            # per attempt: the coarse search, and the fine search plus one fresh estimate


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def evaluations(r):
    """(coarse, fine) energy evaluations of one run, or None when the shot total does not settle it."""
    if r.get("evals_coarse") not in (None, ""):
        return int(r["evals_coarse"]), int(r["evals_fine"])
    fine, half, attempts = int(r["shots_fine"]), int(r["shots_total"]) // 2, int(r["restarts"])
    found = []
    for coarse in range(0, MAX_COARSE * attempts + 1):
        left = half - SHOTS_COARSE * coarse
        if left >= 0 and left % fine == 0 and attempts <= left // fine <= MAX_FINE * attempts:
            found.append((coarse, left // fine))
    return found[0] if len(found) == 1 else None


def by_tolerance(rows):
    groups = OrderedDict()
    for r in rows:
        groups.setdefault(float(r["tolerance_ha"]), []).append(r)
    return groups


def summary(rows):
    """The per tolerance figures. Energy is summed over every run of the tolerance, correct or not."""
    out = []
    for tol, rs in by_tolerance(rows).items():
        correct = sum(r["correct"] == "True" for r in rs)
        accepted = sum(r["sampled_correct"] == "True" for r in rs)
        joules = sum(float(r["joules"]) for r in rs)
        net = sum(float(r["joules_net"]) for r in rs)
        seconds = sum(float(r["seconds"]) for r in rs)
        per = lambda total, n: total / n if n else float("nan")
        out.append(dict(tolerance_ha=tol, runs=len(rs), correct=correct, accepted=accepted,
                        second_attempts=sum(int(r["restarts"]) > 1 for r in rs),
                        optimiser_below_ground=sum(float(r["energy_optimiser_ha"]) < EXACT for r in rs),
                        median_shots=float(np.median([int(r["shots_total"]) for r in rs])),
                        median_seconds=float(np.median([float(r["seconds"]) for r in rs])),
                        run_watts=joules / seconds, added_watts=net / seconds,
                        joules_per_correct=per(joules, correct), joules_net_per_correct=per(net, correct),
                        joules_per_accepted=per(joules, accepted), joules_net_per_accepted=per(net, accepted)))
    return out


def time_fit(rows):
    """Least squares fit of seconds = a * evaluations + b * shots over the runs whose evaluations are known."""
    used, left_out = [], 0
    for r in rows:
        e = evaluations(r)
        if e is None:
            left_out += 1
        else:
            used.append((float(r["tolerance_ha"]), sum(e), int(r["shots_total"]), float(r["seconds"])))
    A = np.array([[u[1], u[2]] for u in used], float)
    y = np.array([u[3] for u in used])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    dof = len(y) - 2
    errors = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(A.T @ A)))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    medians = OrderedDict()
    for tol in dict.fromkeys(u[0] for u in used):
        pick = np.array([u[0] == tol for u in used])
        medians[tol] = dict(predicted=float(np.median(A[pick] @ coef)), measured=float(np.median(y[pick])),
                            evaluations=float(np.median(A[pick][:, 0])),
                            shot_share=float(np.median(A[pick][:, 1] * coef[1] / (A[pick] @ coef))))
    return dict(seconds_per_evaluation=float(coef[0]), seconds_per_evaluation_se=float(errors[0]),
                seconds_per_shot=float(coef[1]), seconds_per_shot_se=float(errors[1]), r_squared=float(r2),
                runs_used=len(used), runs_left_out=left_out, medians=medians)


def stage_times(rows):
    """Measured seconds per evaluation in each stage, for files that record the time spent in each stage."""
    if not rows or rows[0].get("seconds_coarse") in (None, ""):
        return None
    out = OrderedDict()
    for tol, rs in by_tolerance(rows).items():
        total = lambda k: sum(float(r[k]) for r in rs)
        out[tol] = dict(coarse=total("seconds_coarse") / total("evals_coarse"),
                        fine=total("seconds_fine") / total("evals_fine"),
                        fine_shots=int(rs[0]["shots_fine"]),
                        inside_evaluations=(total("seconds_coarse") + total("seconds_fine")) / total("seconds"))
    return out


def windows(rows):
    """One record per metered window, in the order the windows were run, for files that record temperatures."""
    if not rows or rows[0].get("window_temp_c") in (None, ""):
        return None
    seen = OrderedDict()
    for r in rows:
        seen.setdefault(r["window_id"], r)
    return [dict(tolerance_ha=float(r["tolerance_ha"]), round=int(r["round"]), idle_watts=float(r["idle_watts"]),
                 window_watts=float(r["window_watts"]), added_watts=float(r["window_watts"]) - float(r["idle_watts"]),
                 window_seconds=float(r["window_seconds"]), window_samples=int(r["window_samples"]),
                 idle_temp_c=float(r["idle_temp_c"]), window_temp_c=float(r["window_temp_c"]),
                 usage_gap_watts=float(r["window_watts"]) - float(r["window_watts_usage"]))
            for r in seen.values()]


def error_bar_coverage(rows):
    """How many runs have the exact energy within one, and within two, error bars of their own estimate."""
    if not rows or rows[0].get("energy_sampled_se_ha") in (None, ""):
        return None
    ratio = [abs(float(r["energy_sampled_ha"]) - float(r["energy_exact_ha"])) / float(r["energy_sampled_se_ha"])
             for r in rows]
    return dict(runs=len(ratio), within_one=sum(x <= 1 for x in ratio), within_two=sum(x <= 2 for x in ratio))


def round_seconds(rows, step=0.1, margin=0.010):
    """How many run times sit within `margin` seconds of a multiple of `step` seconds."""
    return sum(abs(float(r["seconds"]) / step - round(float(r["seconds"]) / step)) * step <= margin for r in rows)


def meter_log(path):
    """A summary of a file written by epr/gpu_meter.py."""
    t, usage, instant, average, temp = [], [], [], [], []
    num = lambda v: float(v) if v != "" else None
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) >= 5 and p[0][:1].isdigit():
                t.append(float(p[0])); usage.append(num(p[1])); instant.append(num(p[2]))
                average.append(num(p[3])); temp.append(num(p[4]))
    span = t[-1] - t[0]
    def changes(values):
        """Times at which a reading shows a new value, and the median time between two such changes."""
        at = [t[i] for i in range(1, len(values)) if values[i] is not None and values[i] != values[i - 1]]
        gaps = [b - a for a, b in zip(at, at[1:])]
        return len(at), (float(np.median(gaps)) if gaps else float("nan"))
    mean = lambda values: float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else float("nan")
    out = dict(readings=len(t), seconds=span, per_second=(len(t) - 1) / span if span > 0 else float("nan"),
               longest_gap=max(b - a for a, b in zip(t, t[1:])) if len(t) > 1 else float("nan"),
               usage_equals_average=sum(u is not None and u == a for u, a in zip(usage, average)),
               blank_instant=sum(v is None for v in instant), blank_usage=sum(v is None for v in usage),
               usage_mean=mean(usage), instant_mean=mean(instant), average_mean=mean(average),
               instant_min=min(v for v in instant if v is not None) if mean(instant) == mean(instant) else float("nan"),
               instant_max=max(v for v in instant if v is not None) if mean(instant) == mean(instant) else float("nan"),
               temp_min=min(v for v in temp if v is not None), temp_max=max(v for v in temp if v is not None))
    out["instant_changes"], out["instant_change_gap"] = changes(instant)
    out["usage_changes"], out["usage_change_gap"] = changes(usage)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild the quoted figures from results files and meter logs.")
    ap.add_argument("results", nargs="*", help="results files; default results/results_shots.csv")
    ap.add_argument("--meter-log", action="append", default=[], help="a file written by epr/gpu_meter.py")
    a = ap.parse_args(argv)
    paths = a.results or ([] if a.meter_log else ["results/results_shots.csv"])
    for path in a.meter_log:
        m = meter_log(path)
        print(f"{path}: {m['readings']} readings over {m['seconds']:.1f} s, {m['per_second']:.1f} per second, longest "
              f"gap {m['longest_gap'] * 1000:.0f} ms; blank instant {m['blank_instant']}, blank usage {m['blank_usage']}")
        print(f"  mean power: usage {m['usage_mean']:.3f} W, instant {m['instant_mean']:.3f} W, average "
              f"{m['average_mean']:.3f} W; instant from {m['instant_min']:.3f} to {m['instant_max']:.3f} W; temperature "
              f"{m['temp_min']:g} to {m['temp_max']:g} C")
        print(f"  the usage reading equals the average reading in {m['usage_equals_average']} of {m['readings']} readings")
        print(f"  a new value: instant {m['instant_changes']} times (median {m['instant_change_gap'] * 1000:.0f} ms "
              f"apart), usage {m['usage_changes']} times (median {m['usage_change_gap'] * 1000:.0f} ms apart)")
    for path in paths:
        rows = load(path)
        print(f"{path}: {len(rows)} runs")
        for s in summary(rows):
            print(f"  tolerance {s['tolerance_ha'] * 1000:g} mHa  runs {s['runs']}  correct {s['correct']}  accepted "
                  f"{s['accepted']}  second attempts {s['second_attempts']}  optimiser below ground state "
                  f"{s['optimiser_below_ground']}  median shots {s['median_shots']:,.0f}  median "
                  f"{s['median_seconds']:.3f} s  power in runs {s['run_watts']:.2f} W ({s['added_watts']:.2f} W above "
                  f"idle)")
            print(f"    J per correct result {s['joules_per_correct']:.4f} ({s['joules_net_per_correct']:.4f} above "
                  f"idle)   J per accepted result {s['joules_per_accepted']:.4f} "
                  f"({s['joules_net_per_accepted']:.4f} above idle)")
        fit = time_fit(rows)
        print(f"  time fit over {fit['runs_used']} runs ({fit['runs_left_out']} left out): "
              f"{fit['seconds_per_evaluation'] * 1000:.1f} ms per evaluation (standard error "
              f"{fit['seconds_per_evaluation_se'] * 1000:.1f}), {fit['seconds_per_shot'] * 1e6:.3f} microseconds per "
              f"shot (standard error {fit['seconds_per_shot_se'] * 1e6:.3f}), R squared {fit['r_squared']:.3f}")
        for tol, m in fit["medians"].items():
            print(f"    tolerance {tol * 1000:g} mHa  median evaluations {m['evaluations']:.1f}  median run "
                  f"{m['measured']:.2f} s, the fit gives {m['predicted']:.2f} s, shots are {m['shot_share'] * 100:.0f}% "
                  f"of the fitted time")
        stages = stage_times(rows)
        if stages:
            for tol, st in stages.items():
                print(f"    tolerance {tol * 1000:g} mHa  measured {st['coarse'] * 1000:.1f} ms per coarse evaluation "
                      f"(1,024 shots per basis), {st['fine'] * 1000:.1f} ms per fine evaluation ({st['fine_shots']:,} "
                      f"shots per basis); evaluations are {st['inside_evaluations'] * 100:.0f}% of the run time")
        print(f"  run times within 10 ms of a multiple of 0.1 s: {round_seconds(rows)} of {len(rows)}")
        cover = error_bar_coverage(rows)
        if cover:
            print(f"  exact energy within one error bar of the run's own estimate: {cover['within_one']} of "
                  f"{cover['runs']}; within two: {cover['within_two']}")
        wins = windows(rows)
        if wins:
            idle = [w["idle_watts"] for w in wins]
            temps = [w["idle_temp_c"] for w in wins] + [w["window_temp_c"] for w in wins]
            print(f"  {len(wins)} windows; idle readings {min(idle):.2f} to {max(idle):.2f} W, mean {np.mean(idle):.2f}, "
                  f"standard deviation {np.std(idle):.2f}; GPU temperature {min(temps):g} to {max(temps):g} C")
            for tol in dict.fromkeys(w["tolerance_ha"] for w in wins):
                mine = [w for w in wins if w["tolerance_ha"] == tol]
                added = [w["added_watts"] for w in mine]; secs = [w["window_seconds"] for w in mine]
                gap = [abs(w["usage_gap_watts"]) for w in mine]
                print(f"    tolerance {tol * 1000:g} mHa  {len(mine)} windows of {min(secs):.1f} to {max(secs):.1f} s; "
                      f"power added above idle {min(added):.2f} to {max(added):.2f} W, mean {np.mean(added):.2f}; "
                      f"instant and usage readings of a window differ by at most {max(gap):.2f} W")


if __name__ == "__main__":
    main()
