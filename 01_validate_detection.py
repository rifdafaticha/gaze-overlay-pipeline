#!/usr/bin/env python3
"""
STEP 1 — Detection validation and colour calibration.

RUN THIS BEFORE ANYTHING ELSE, ON ONE VIDEO.

The previous pipeline's core failure was that it ran to completion and produced
plausible numbers while measuring the wrong thing. This script exists so you can
SEE what is being detected before committing to a full run.

Two modes:

  --sample-colours   Reports the actual colours of the gaze indicator in YOUR
                     videos. Your v1 script had per-video hex palettes
                     (e.g. "#T2-001"), which suggests colours were retuned per
                     recording. If so, a single fixed palette will not
                     generalise, and you need to know that now.

  (default)          Runs detection on sampled frames, writes annotated images,
                     and reports detection rate, dot size, and position spread.

USAGE
    python3 01_validate_detection.py --video T1_040.mp4 --sample-colours
    python3 01_validate_detection.py --video T1_040.mp4 --out check_T1_040/

WHAT TO LOOK FOR IN THE ANNOTATED FRAMES
    1. Is a green circle drawn on the gaze indicator? (detection working)
    2. Is it on the indicator and nothing else? (no false positives)
    3. Pick frames where the participant is clearly reading -- is the indicator
       still detected while stationary? This is the specific failure of v1.
"""

import argparse, csv, os, sys
from collections import Counter

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("pip install opencv-python numpy")


# Broad red pre-mask. Deliberately permissive -- narrowed later per contour.
HSV_RANGES = [((0, 70, 50), (12, 255, 255)),
              ((168, 70, 50), (180, 255, 255))]

DOT_AREA_MIN, DOT_AREA_MAX = 20, 12000   # raised: observed indicator is large
DOT_ASPECT_MAX = 3.0   # relaxed: indicator morphs, not circular


def red_mask(frame):
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    m = None
    for lo, hi in HSV_RANGES:
        part = cv2.inRange(hsv, lo, hi)
        m = part if m is None else cv2.bitwise_or(m, part)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)


def candidates(frame):
    """All plausible indicator blobs in a frame, with mean BGR colour."""
    mask = red_mask(frame)
    cont, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cont:
        area = cv2.contourArea(c)
        if not (DOT_AREA_MIN <= area <= DOT_AREA_MAX):
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0 or max(w / h, h / w) > DOT_ASPECT_MAX:
            continue
        blob = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        mean = cv2.mean(frame, mask=blob)[:3]
        out.append({"cx": x + w / 2, "cy": y + h / 2, "area": area,
                    "w": w, "h": h, "bgr": tuple(int(v) for v in mean)})
    return out


def sample_colours(video, n=200):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // n)
    hexes, areas, found = Counter(), [], 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cs = candidates(frame)
            if cs:
                found += 1
                for c in cs:
                    b, g, r = c["bgr"]
                    hexes[f"#{r:02x}{g:02x}{b:02x}"] += 1
                    areas.append(c["area"])
        idx += 1
    cap.release()

    sampled = max(1, idx // step)
    print(f"\nFrames sampled: {sampled}   with >=1 candidate: {found} "
          f"({found/sampled*100:.0f}%)")
    if not areas:
        print("\n!! NO CANDIDATES FOUND. The indicator may not be red, may be")
        print("   semi-transparent, or may not be captured. Open a frame and look.")
        return
    areas.sort()
    print(f"Blob area: min {areas[0]:.0f}  median {areas[len(areas)//2]:.0f}  "
          f"max {areas[-1]:.0f} px^2")
    print(f"  -> implies indicator radius ~{(areas[len(areas)//2]/3.1416)**0.5:.1f} px")
    print("\nMost frequent indicator colours (paste into GAZE_HEX in step 2):")
    for hx, n_ in hexes.most_common(15):
        print(f"   {hx}   ({n_} observations)")
    multi = sum(1 for _, n_ in hexes.most_common() if n_ > found * 0.05)
    print(f"\nDistinct frequent colours: {multi}")
    if multi > 8:
        print("  NOTE: many distinct colours -> the indicator likely has a")
        print("  gradient or variable opacity. Use a generous DELTA_E_MAX (35-45).")


def validate(video, outdir, n_frames=12):
    os.makedirs(outdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"{os.path.basename(video)}: {fps:.1f} fps, {total} frames, "
          f"{total/fps:.1f} s")

    picks = {int(total * i / (n_frames + 1)) for i in range(1, n_frames + 1)}
    det_frames = 0
    rows = []
    prev = None
    still_run = 0
    max_still = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cs = candidates(frame)
        best = max(cs, key=lambda c: c["area"]) if cs else None
        if best:
            det_frames += 1
            if prev and abs(best["cx"] - prev[0]) < 3 and abs(best["cy"] - prev[1]) < 3:
                still_run += 1
                max_still = max(max_still, still_run)
            else:
                still_run = 0
            prev = (best["cx"], best["cy"])
            rows.append([idx, round(best["cx"], 1), round(best["cy"], 1),
                         round(best["area"], 1), len(cs)])
        if idx in picks:
            ann = frame.copy()
            for c in cs:
                col = (0, 255, 0) if (best and c is best) else (0, 165, 255)
                cv2.circle(ann, (int(c["cx"]), int(c["cy"])), 14, col, 2)
                cv2.putText(ann, f"{int(c['area'])}", (int(c["cx"]) + 16,
                            int(c["cy"])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            label = f"frame {idx}  candidates={len(cs)}"
            if not cs:
                label += "  <<< NOTHING DETECTED"
            cv2.putText(ann, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(outdir, f"frame_{idx:06d}.jpg"), ann)
        idx += 1
    cap.release()

    with open(os.path.join(outdir, "detections.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "cx", "cy", "area", "n_candidates"])
        w.writerows(rows)

    rate = det_frames / idx if idx else 0
    multi = sum(1 for r in rows if r[4] > 1) / max(1, len(rows))

    print(f"\nDetection rate      : {rate:.1%}   ({det_frames}/{idx} frames)")
    print(f"Frames with >1 blob : {multi:.1%}")
    print(f"Longest stationary run: {max_still} frames "
          f"({max_still/fps:.2f} s)")
    print(f"\nAnnotated frames -> {outdir}/")

    print("\n--- ASSESSMENT ---")
    ok_all = True
    if rate >= 0.90:
        print(f"  PASS  detection rate {rate:.0%}")
    elif rate >= 0.70:
        print(f"  MARGINAL  detection rate {rate:.0%} -- widen the colour palette")
        ok_all = False
    else:
        print(f"  FAIL  detection rate {rate:.0%} -- recalibrate before proceeding")
        ok_all = False

    if max_still >= int(fps * 0.3):
        print(f"  PASS  indicator stays detected while stationary "
              f"({max_still/fps:.2f} s) -- the v1 motion-gating failure is gone")
    else:
        print(f"  CONCERN  longest stationary run only {max_still/fps:.2f} s.")
        print("           Either the indicator jitters constantly (heavy filtering,")
        print("           in which case fixation metrics remain unusable), or")
        print("           detection is dropping out. Inspect the frames.")
        ok_all = False

    if multi > 0.25:
        print(f"  CONCERN  {multi:.0%} of frames have multiple candidates --")
        print("           red page elements are being picked up. Tighten colour.")
        ok_all = False

    print("\n  -> PROCEED to step 2" if ok_all else
          "\n  -> DO NOT PROCEED. Fix the issues above first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="detection_check")
    ap.add_argument("--sample-colours", action="store_true")
    ap.add_argument("--frames", type=int, default=12)
    a = ap.parse_args()
    if a.sample_colours:
        sample_colours(a.video)
    else:
        validate(a.video, a.out, a.frames)


if __name__ == "__main__":
    main()
