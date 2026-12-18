#!/usr/bin/env python3
"""
STEP 2 — Corrected gaze extraction.

Supersedes extract_gaze_v2.py: faster detection, and odd-even fixation splitting
for the reliability test in step 3.

DO NOT RUN THIS UNTIL STEP 1 REPORTS "PROCEED".

CORRECTIONS RELATIVE TO THE ORIGINAL PIPELINE
  1. No motion gating. The original required inter-frame motion AND redness,
     so the indicator vanished during fixations -- the very events being
     measured. Detection here is by appearance on every frame.
  2. No AOI bias in candidate selection. The original scored candidates as
     (inside_AOI, area), so any red blob inside the AOI outranked the true
     indicator outside it, inflating dwell and deflating TTFF.
  3. Fixations break at detection gaps and require a minimum sample count.
     The original bridged gaps of any length, turning dropouts into
     "fixations" of up to 1506 ms built from two samples.
  4. Saccades computed between all consecutive fixations. The original used
     only within-AOI fixations, making the metric a function of AOI width
     (r = 0.999) rather than of behaviour.
  5. Thresholds specified in degrees of visual angle.
  6. Per-recording quality metrics emitted so bad recordings are identifiable.

USAGE
    python3 02_extract_gaze.py --batch videos/ --aoi-file aois.csv --out results/

    aois.csv:
        task,x_min,x_max,y_min,y_max
        1,236,421,672,842
        2,632,1650,298,389
        3,226,726,429,516
        4,840,973,828,960

Videos must be named so task and participant are recoverable, e.g. T1_040.mp4.
"""

import argparse, csv, glob, math, os, re, sys

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("pip install opencv-python numpy")


# ------------------------------------------------------------ screen geometry
SCREEN_W_PX, SCREEN_H_PX = 1920, 1080
SCREEN_DIAG_IN = 24.0
VIEW_DIST_M = 0.60


def _px_per_deg():
    aspect = SCREEN_W_PX / SCREEN_H_PX
    w_in = SCREEN_DIAG_IN * aspect / math.sqrt(1 + aspect ** 2)
    ppi = SCREEN_W_PX / w_in
    return (2 * VIEW_DIST_M * math.tan(math.radians(0.5))) / (0.0254 / ppi)


PX_PER_DEG = _px_per_deg()

# ------------------------------------------------------------------ detection
# Replace with the colours reported by step 1 --sample-colours.
GAZE_HEX = ["#e93f3b", "#e83f39", "#ca301e", "#c9301e", "#cb301e",
            "#e43f38", "#ec3e3b", "#ea403b", "#e8403d", "#e93e39"]
DELTA_E_MAX = 35.0
HSV_RANGES = [((0, 70, 50), (12, 255, 255)), ((168, 70, 50), (180, 255, 255))]
DOT_AREA_MIN, DOT_AREA_MAX = 20, 12000   # raised: observed indicator is large
DOT_ASPECT_MAX = 3.0   # relaxed: indicator morphs, not circular
JUMP_MAX_PX = 600.0

# ------------------------------------------------------------------ fixations
DISPERSION_DEG = 1.0
MIN_FIX_DUR_MS = 100
MIN_FIX_SAMPLES = 3
MAX_GAP_MS = 100


def _palette_lab(hexes):
    bgr = []
    for h in hexes:
        h = h.lstrip("#")
        bgr.append([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)])
    arr = np.array(bgr, np.uint8).reshape((-1, 1, 3))
    return cv2.cvtColor(arr, cv2.COLOR_BGR2Lab).reshape((-1, 3)).astype(np.float32)


PALETTE_LAB = _palette_lab(GAZE_HEX)
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def detect_dot(frame, prev_xy):
    """
    Colour-based detection, every frame, no motion gating.
    Cheap HSV pre-mask, then per-contour CIELAB check (not per-pixel).
    """
    blur = cv2.GaussianBlur(frame, (3, 3), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = None
    for lo, hi in HSV_RANGES:
        part = cv2.inRange(hsv, lo, hi)
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    if not mask.any():
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K3, iterations=2)

    cont, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, None
    for c in cont:
        area = cv2.contourArea(c)
        if not (DOT_AREA_MIN <= area <= DOT_AREA_MAX):
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0 or max(w / h, h / w) > DOT_ASPECT_MAX:
            continue
        blob = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        mb, mg, mr = cv2.mean(blur, mask=blob)[:3]
        lab = cv2.cvtColor(np.array([[[mb, mg, mr]]], np.uint8),
                           cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
        de = float(np.min(np.sqrt(((PALETTE_LAB - lab) ** 2).sum(axis=1))))
        if de > DELTA_E_MAX:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        jump = math.hypot(cx - prev_xy[0], cy - prev_xy[1]) if prev_xy else 0.0
        if prev_xy and jump > JUMP_MAX_PX:
            continue
        score = de + 0.02 * jump          # colour fidelity first, then continuity
        if best is None or score < best_score:
            best, best_score = (cx, cy), score
    return best


def detect_fixations(samples, disp_px, min_dur, min_n, max_gap):
    """I-DT with gap breaking and a minimum sample requirement."""
    fix, win = [], []

    def flush():
        if len(win) < min_n:
            return
        dur = win[-1]["ms"] - win[0]["ms"]
        if dur < min_dur:
            return
        fix.append({"start_ms": win[0]["ms"], "end_ms": win[-1]["ms"],
                    "duration_ms": dur,
                    "cx": sum(p["x"] for p in win) / len(win),
                    "cy": sum(p["y"] for p in win) / len(win),
                    "n_samples": len(win)})

    for s in samples:
        if win and (s["ms"] - win[-1]["ms"]) > max_gap:
            flush()
            win = [s]
            continue
        win.append(s)
        xs = [p["x"] for p in win]
        ys = [p["y"] for p in win]
        if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) > disp_px:
            win.pop()
            flush()
            win = [s]
    flush()
    return fix


def saccades(fixes):
    out = []
    for i in range(len(fixes) - 1):
        a, b = fixes[i], fixes[i + 1]
        amp = math.hypot(b["cx"] - a["cx"], b["cy"] - a["cy"])
        out.append({"amplitude_px": amp, "amplitude_deg": amp / PX_PER_DEG})
    return out


def summarise(fixes, dur_ms):
    sac = saccades(fixes)
    tfd = sum(f["duration_ms"] for f in fixes)
    return {
        "fixation_count": len(fixes),
        "total_fixation_duration_ms": tfd,
        "mean_fixation_duration_ms": (tfd / len(fixes)) if fixes else None,
        "fixation_rate_hz": (len(fixes) / (dur_ms / 1000.0)) if dur_ms else None,
        "fixation_time_proportion": (tfd / dur_ms) if dur_ms else None,
        "mean_saccade_amp_deg": (sum(s["amplitude_deg"] for s in sac) / len(sac))
                                 if sac else None,
    }


def process(path, aoi, pid, task, outdir):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"  ! cannot open {path}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    samples, prev, nframes = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        nframes += 1
        ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        hit = detect_dot(frame, prev)
        if hit:
            samples.append({"ms": ms, "x": hit[0], "y": hit[1]})
            prev = hit
    cap.release()

    dur_ms = (nframes / fps) * 1000.0
    det_rate = len(samples) / nframes if nframes else 0.0
    gaps = [samples[i + 1]["ms"] - samples[i]["ms"] for i in range(len(samples) - 1)]
    gaps.sort()

    fixes = detect_fixations(samples, DISPERSION_DEG * PX_PER_DEG,
                             MIN_FIX_DUR_MS, MIN_FIX_SAMPLES, MAX_GAP_MS)

    xmin, xmax, ymin, ymax = aoi
    inside = lambda f: xmin <= f["cx"] <= xmax and ymin <= f["cy"] <= ymax
    fix_aoi = [f for f in fixes if inside(f)]

    # odd-even split: measurement reliability within a single task, avoiding
    # the systematic early/late differences of a first/second-half split
    odd = fixes[0::2]
    even = fixes[1::2]

    rec = {
        "participant": pid, "task": task, "video": os.path.basename(path),
        "fps": round(fps, 2), "frames": nframes, "duration_ms": round(dur_ms),
        "detection_rate": round(det_rate, 4),
        "n_samples": len(samples),
        "median_gap_ms": gaps[len(gaps) // 2] if gaps else None,
        "long_gaps": sum(1 for g in gaps if g > MAX_GAP_MS),
        "mean_samples_per_fixation": (sum(f["n_samples"] for f in fixes) / len(fixes))
                                      if fixes else None,
        "aoi_fixation_count": len(fix_aoi),
        "aoi_dwell_time_ms": sum(f["duration_ms"] for f in fix_aoi),
        "aoi_dwell_proportion": (sum(f["duration_ms"] for f in fix_aoi) / dur_ms)
                                 if dur_ms else None,
        "ttff_ms": fix_aoi[0]["start_ms"] if fix_aoi else None,
        "aoi_ever_fixated": bool(fix_aoi),
        "aoi_area_px": (xmax - xmin) * (ymax - ymin),
    }
    for k, v in summarise(fixes, dur_ms).items():
        rec[f"all_{k}"] = v
    for k, v in summarise(odd, dur_ms / 2).items():
        rec[f"odd_{k}"] = v
    for k, v in summarise(even, dur_ms / 2).items():
        rec[f"even_{k}"] = v

    os.makedirs(outdir, exist_ok=True)
    stem = f"P{pid}_T{task}"
    with open(os.path.join(outdir, f"fixations_{stem}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fix_id", "start_ms", "end_ms", "duration_ms",
                    "cx", "cy", "n_samples", "inside_AOI"])
        for i, f in enumerate(fixes, 1):
            w.writerow([i, f["start_ms"], f["end_ms"], f["duration_ms"],
                        round(f["cx"], 1), round(f["cy"], 1),
                        f["n_samples"], inside(f)])

    warn = []
    if det_rate < 0.70:
        warn.append(f"LOW DETECTION {det_rate:.0%}")
    p = rec["all_fixation_time_proportion"]
    if p and p > 1.0:
        warn.append("FIX TIME > DURATION")
    s = rec["mean_samples_per_fixation"]
    if s and s < 4:
        warn.append("FEW SAMPLES/FIX")
    print(f"  {stem}: det={det_rate:.0%} fix={len(fixes)} "
          f"rate={rec['all_fixation_rate_hz'] or 0:.2f}Hz "
          f"s/f={s or 0:.1f} TTFF={rec['ttff_ms']}"
          + ("   ** " + "; ".join(warn) if warn else ""))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch")
    ap.add_argument("--video")
    ap.add_argument("--aoi-file")
    ap.add_argument("--aoi")
    ap.add_argument("--participant")
    ap.add_argument("--task", type=int)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    aois = {}
    if a.aoi_file:
        for r in csv.DictReader(open(a.aoi_file)):
            aois[int(r["task"])] = (int(r["x_min"]), int(r["x_max"]),
                                    int(r["y_min"]), int(r["y_max"]))
    if a.aoi:
        aois[a.task or 0] = tuple(int(v) for v in a.aoi.split(","))

    print(f"Geometry: {PX_PER_DEG:.1f} px/deg | dispersion {DISPERSION_DEG}deg "
          f"= {DISPERSION_DEG*PX_PER_DEG:.0f} px | min {MIN_FIX_SAMPLES} samples")

    jobs = []
    if a.batch:
        for p in sorted(glob.glob(os.path.join(a.batch, "*.mp4"))):
            m = re.search(r"T(\d+)[_-](\d+)", os.path.basename(p))
            if m:
                jobs.append((p, int(m.group(1)), m.group(2)))
            else:
                print(f"  ! cannot parse name: {p}")
    elif a.video:
        jobs.append((a.video, a.task, a.participant))
    else:
        sys.exit("need --batch or --video")

    recs = []
    for path, task, pid in jobs:
        if task not in aois:
            print(f"  ! no AOI for task {task}: {path}")
            continue
        r = process(path, aois[task], pid, task, a.out)
        if r:
            recs.append(r)

    if not recs:
        sys.exit("nothing processed")
    out = os.path.join(a.out, "metrics_v2.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    dets = sorted(r["detection_rate"] for r in recs)
    print(f"\nWrote {out}  ({len(recs)} videos)")
    print(f"Detection rate: median {dets[len(dets)//2]:.1%}, "
          f"{sum(1 for d in dets if d < 0.70)} below 70%")
    print("\nNext:  python3 03_reliability_check.py --metrics " + out)


if __name__ == "__main__":
    main()
