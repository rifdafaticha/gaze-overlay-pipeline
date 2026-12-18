#!/usr/bin/env python3
"""
STEP 3 — The decision test.

Reads metrics_v2.csv from step 2 and answers one question:

    Does a stable person-level gaze signal exist in these recordings?

Two independent reliability estimates, which mean different things:

  ODD-EVEN SPLIT-HALF (within task)
      Fixations within a single task are split into odd- and even-numbered,
      metrics computed separately, then correlated across participants and
      stepped up by Spearman-Brown. This isolates MEASUREMENT reliability:
      it asks whether the pipeline measures the same person consistently
      within a single task, where genuine behaviour is constant.
      Odd-even is used rather than first/second half because the halves of a
      search task differ systematically (early exploration vs. late targeting).

  BETWEEN-TASK ICC(1)
      Consistency of a person's metric across the four tasks. Lower than
      split-half by construction, since different tasks legitimately elicit
      different behaviour. This is the quantity that bounds correlation with
      a once-measured questionnaire.

READING THE RESULT
  split-half HIGH + ICC HIGH   -> measurement sound, person signal stable.
                                  Correlational analysis is viable. Paper A
                                  becomes possible.
  split-half HIGH + ICC LOW    -> measurement sound, but gaze behaviour is
                                  task-driven not person-driven. A real and
                                  reportable finding. Correlating task-averaged
                                  gaze with a one-shot questionnaire is invalid.
  split-half LOW               -> measurement still too noisy. The nulls are an
                                  instrument property. Paper B stands, now with
                                  much stronger evidence.

USAGE
    python3 03_reliability_check.py --metrics results/metrics_v2.csv
    python3 03_reliability_check.py --metrics results/metrics_v2.csv \
        --compare merged_participant_level.csv
"""

import argparse, csv, math, sys
from collections import defaultdict


def mean(x):
    return sum(x) / len(x)


def sd(x):
    if len(x) < 2:
        return float("nan")
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def rank(x):
    idx = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[idx[j + 1]] == x[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            r[idx[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 4:
        return float("nan")
    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def icc1(groups):
    groups = [g for g in groups if len(g) >= 2]
    k = len(groups)
    if k < 2:
        return float("nan")
    N = sum(len(g) for g in groups)
    grand = sum(sum(g) for g in groups) / N
    dfb, dfw = k - 1, N - k
    if dfb <= 0 or dfw <= 0:
        return float("nan")
    MSB = sum(len(g) * (mean(g) - grand) ** 2 for g in groups) / dfb
    MSW = sum(sum((v - mean(g)) ** 2 for v in g) for g in groups) / dfw
    k0 = (N - sum(len(g) ** 2 for g in groups) / N) / dfb
    den = MSB + (k0 - 1) * MSW
    return (MSB - MSW) / den if den else float("nan")


def spearman_brown(r, k):
    if math.isnan(r) or r <= 0:
        return float("nan")
    return k * r / (1 + (k - 1) * r)


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def label(v):
    if v is None or math.isnan(v):
        return "undefined"
    if v >= 0.80:
        return "excellent"
    if v >= 0.60:
        return "good"
    if v >= 0.40:
        return "moderate"
    if v >= 0.20:
        return "poor"
    return "NEGLIGIBLE"


METRICS = [("fixation_rate_hz", "Fixation rate (Hz)"),
           ("mean_fixation_duration_ms", "Mean fixation duration"),
           ("fixation_time_proportion", "Fixation-time proportion"),
           ("mean_saccade_amp_deg", "Mean saccade amplitude (deg)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--compare", help="v1 participant-level csv, for contrast")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.metrics)))
    if not rows:
        sys.exit("no rows")
    print("=" * 74)
    print("STEP 3 — RELIABILITY DECISION TEST")
    print("=" * 74)
    print(f"Task-instances: {len(rows)}")

    # ---------------- data quality gate -----------------------------------
    det = [fnum(r.get("detection_rate")) for r in rows]
    det = [d for d in det if d is not None]
    spf = [fnum(r.get("mean_samples_per_fixation")) for r in rows]
    spf = [s for s in spf if s is not None]
    print("\n--- DATA QUALITY ---")
    if det:
        det.sort()
        low = sum(1 for d in det if d < 0.70)
        print(f"  Detection rate : median {det[len(det)//2]:.1%}  "
              f"min {det[0]:.1%}   below 70%: {low}/{len(det)}")
    if spf:
        spf.sort()
        print(f"  Samples/fixation: median {spf[len(spf)//2]:.1f}  min {spf[0]:.1f}")
        if spf[len(spf) // 2] < 4:
            print("    WARNING: still gap-driven. Detection has not been fixed.")

    rate = [fnum(r.get("all_fixation_rate_hz")) for r in rows]
    rate = [x for x in rate if x]
    if rate:
        rate.sort()
        med = rate[len(rate) // 2]
        print(f"  Fixation rate  : median {med:.2f} Hz "
              f"({'PLAUSIBLE' if 2.0 <= med <= 5.0 else 'IMPLAUSIBLE — expect 3–4 Hz'})")

    # ---------------- split-half ------------------------------------------
    print("\n--- ODD-EVEN SPLIT-HALF (measurement reliability, within task) ---")
    print(f"  {'Metric':34s} {'r(half)':>8s} {'S-B':>8s}  {'verdict':>12s}")
    sh_results = {}
    for key, lab in METRICS:
        pairs = []
        for r in rows:
            x, y = fnum(r.get(f"odd_{key}")), fnum(r.get(f"even_{key}"))
            if x is not None and y is not None:
                pairs.append((x, y))
        if len(pairs) < 10:
            print(f"  {lab:34s} {'--':>8s} {'--':>8s}  {'no data':>12s}")
            continue
        r_half = spearman([p[0] for p in pairs], [p[1] for p in pairs])
        sb = spearman_brown(r_half, 2)
        sh_results[key] = sb
        print(f"  {lab:34s} {r_half:8.3f} {sb:8.3f}  {label(sb):>12s}")

    # ---------------- between-task ICC ------------------------------------
    print("\n--- BETWEEN-TASK ICC(1) (person-level stability across tasks) ---")
    byp = defaultdict(list)
    for r in rows:
        byp[r.get("participant")].append(r)
    print(f"  {'Metric':34s} {'ICC(1)':>8s} {'rel of 4':>9s}  {'verdict':>12s}")
    icc_results = {}
    for key, lab in METRICS:
        groups = []
        for _, rs in byp.items():
            vals = [fnum(r.get(f"all_{key}")) for r in rs]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 2:
                groups.append(vals)
        i = icc1(groups)
        rel = spearman_brown(i, 4)
        icc_results[key] = i
        print(f"  {lab:34s} {i:8.3f} {rel:9.3f}  {label(rel):>12s}")

    # ---------------- v1 comparison ---------------------------------------
    if a.compare:
        try:
            old = list(csv.DictReader(open(a.compare)))
            print(f"\n--- COMPARISON WITH ORIGINAL PIPELINE ---")
            print("  v1 between-task ICC(1) was: tfd 0.008, fc 0.028, mfd -0.076,")
            print("     dwell -0.058, ttff -0.097, saccade -0.229")
            best_new = max([v for v in icc_results.values()
                            if not math.isnan(v)] or [float("nan")])
            if not math.isnan(best_new):
                print(f"  v2 best between-task ICC(1): {best_new:.3f}")
                if best_new > 0.20:
                    print("  -> Substantial improvement. The v1 values were "
                          "pipeline artifacts.")
                else:
                    print("  -> No substantial improvement.")
        except OSError:
            pass

    # ---------------- verdict ---------------------------------------------
    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    sh = max([v for v in sh_results.values() if v and not math.isnan(v)] or [0])
    ic = max([v for v in icc_results.values() if not math.isnan(v)] or [0])

    if sh >= 0.60 and ic >= 0.40:
        print("  MEASUREMENT SOUND, PERSON SIGNAL STABLE.")
        print("  Correlational analysis is defensible. Recompute the gaze x UEQ")
        print("  matrix on v2 metrics, report reliability alongside, and Paper A")
        print("  becomes possible as a separate, valid study.")
    elif sh >= 0.60:
        print("  MEASUREMENT SOUND, BUT GAZE IS TASK-DRIVEN NOT PERSON-DRIVEN.")
        print(f"  Split-half {sh:.2f} shows the pipeline measures consistently;")
        print(f"  between-task ICC {ic:.2f} shows little stable person signal.")
        print("  This is a genuine, reportable finding: task-aggregated gaze")
        print("  metrics cannot validly be correlated with a one-shot")
        print("  questionnaire. Strengthens Paper B considerably.")
    else:
        print("  MEASUREMENT STILL UNRELIABLE.")
        print(f"  Split-half {sh:.2f} — the pipeline does not measure the same")
        print("  person consistently even within one task. Most likely cause is")
        print("  the temporal filtering applied to the rendered gaze indicator,")
        print("  which no extraction can undo.")
        print("  Paper B stands, now with direct evidence that the nulls are an")
        print("  instrument property rather than an extraction bug.")
        print("  For future work: capture raw gaze via the device SDK.")
    print()


if __name__ == "__main__":
    main()
