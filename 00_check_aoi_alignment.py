#!/usr/bin/env python3
"""
STEP 0 — AOI alignment check.  RUN THIS BEFORE STEP 1.

WHY THIS EXISTS
    Inspection of four scenario-1 recordings showed the page rendering at
    different vertical positions across sessions: two browsers were used
    (Edge and Chrome, with different toolbar heights) and a cookie consent
    banner appears in some sessions but not others.

    Your AOIs are fixed in absolute pixel coordinates, so they do not follow
    the content. Where the page sits ~20 px lower, the AOI frames different
    material -- clipping the target on one side and admitting the table header
    on the other. Fixations near the boundary are then classified differently
    depending on which browser a participant happened to use.

    This is a nuisance variable that varies BETWEEN participants but not
    within them, so it depresses between-task reliability and biases TTFF and
    dwell in a way no amount of careful fixation detection can fix.

WHAT THIS DOES
    Picks a distinctive anchor patch from a reference video (by default the
    region just above the AOI, which contains the table header), then template-
    matches that anchor in every other video to measure each recording's
    content offset. Outputs a per-video corrected AOI.

USAGE
    # 1. Inspect the anchor that will be used
    python3 00_check_aoi_alignment.py --reference videos/T1_001.mp4 \
        --aoi 236,421,672,842 --save-anchor anchor_T1.png

    # 2. Measure offsets across all scenario-1 videos
    python3 00_check_aoi_alignment.py --reference videos/T1_001.mp4 \
        --aoi 236,421,672,842 --batch videos/ --task 1 --out aoi_offsets_T1.csv

    Repeat per scenario. Then feed the corrected AOI file to step 2.

INTERPRETING THE OUTPUT
    offset_y within +/-5 px    -> alignment fine, fixed AOI acceptable
    offset_y 5-30 px           -> real drift; use the per-video corrected AOI
    offset_y > 30 px, or low
    match confidence           -> page content genuinely differs (site updated,
                                  zoom level changed, different resolution).
                                  Those recordings may not be comparable at all.
"""

import argparse, csv, glob, os, re, sys

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("pip install opencv-python numpy")


MATCH_MIN = 0.70          # normalised cross-correlation floor
ANCHOR_PAD_Y = 90         # how far above the AOI to take the anchor from


def stable_frame(path, at_fraction=0.25):
    """A frame from partway in, avoiding page-load transients."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * at_fraction))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def build_anchor(frame, aoi):
    """
    Anchor = a band spanning the AOI horizontally, taken from just above it.
    Contains the table header, which is high-contrast text and matches reliably,
    without including the gaze dot region itself.
    """
    x0, x1, y0, y1 = aoi
    h, w = frame.shape[:2]
    ax0 = max(0, x0 - 30)
    ax1 = min(w, x1 + 260)          # extend right to include header text
    ay0 = max(0, y0 - ANCHOR_PAD_Y)
    ay1 = max(0, y0 - 5)
    if ay1 - ay0 < 20 or ax1 - ax0 < 40:
        return None, None
    return frame[ay0:ay1, ax0:ax1].copy(), (ax0, ay0)


def find_offset(frame, anchor, anchor_origin):
    g_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g_anchor = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    if g_frame.shape[0] < g_anchor.shape[0] or g_frame.shape[1] < g_anchor.shape[1]:
        return None, None, 0.0
    res = cv2.matchTemplate(g_frame, g_anchor, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, maxloc = cv2.minMaxLoc(res)
    return maxloc[0] - anchor_origin[0], maxloc[1] - anchor_origin[1], float(maxv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--aoi", required=True, help="x_min,x_max,y_min,y_max")
    ap.add_argument("--batch")
    ap.add_argument("--task", type=int)
    ap.add_argument("--save-anchor")
    ap.add_argument("--out", default="aoi_offsets.csv")
    a = ap.parse_args()

    aoi = tuple(int(v) for v in a.aoi.split(","))
    ref = stable_frame(a.reference)
    if ref is None:
        sys.exit(f"cannot read {a.reference}")
    H, W = ref.shape[:2]
    print(f"Reference: {os.path.basename(a.reference)}  {W}x{H}")
    if (W, H) != (1920, 1080):
        print(f"  !! NOT 1920x1080. AOI coordinates and the degrees-per-pixel")
        print(f"     conversion in step 2 both assume 1920x1080. Update them.")

    anchor, origin = build_anchor(ref, aoi)
    if anchor is None:
        sys.exit("AOI too close to the top edge to build an anchor above it")
    print(f"Anchor: {anchor.shape[1]}x{anchor.shape[0]} px at {origin}")

    if a.save_anchor:
        cv2.imwrite(a.save_anchor, anchor)
        vis = ref.copy()
        cv2.rectangle(vis, (origin[0], origin[1]),
                      (origin[0] + anchor.shape[1], origin[1] + anchor.shape[0]),
                      (255, 0, 255), 2)
        cv2.rectangle(vis, (aoi[0], aoi[2]), (aoi[1], aoi[3]), (0, 255, 0), 2)
        cv2.putText(vis, "magenta = anchor, green = AOI", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        ctx = os.path.splitext(a.save_anchor)[0] + "_context.png"
        cv2.imwrite(ctx, vis)
        print(f"Wrote {a.save_anchor} and {ctx}")
        print("Check that the anchor is stable page furniture (table header),")
        print("not something that moves or is covered by the gaze dot.")
        if not a.batch:
            return

    if not a.batch:
        sys.exit("supply --batch to measure offsets")

    pat = f"T{a.task}_*.mp4" if a.task else "*.mp4"
    vids = sorted(glob.glob(os.path.join(a.batch, pat)))
    if not vids:
        sys.exit(f"no videos matching {pat}")
    print(f"\nChecking {len(vids)} videos\n")
    print(f"  {'video':22s} {'res':>10s} {'dx':>5s} {'dy':>5s} {'conf':>6s}  status")

    rows, bad, shifted = [], 0, 0
    for v in vids:
        f = stable_frame(v)
        if f is None:
            print(f"  {os.path.basename(v):22s} {'--':>10s}  cannot read")
            continue
        h, w = f.shape[:2]
        dx, dy, conf = find_offset(f, anchor, origin)
        res = f"{w}x{h}"
        if conf < MATCH_MIN:
            status = "LOW CONFIDENCE - content differs?"
            bad += 1
        elif abs(dy) > 30 or abs(dx) > 30:
            status = "LARGE SHIFT"
            shifted += 1
        elif abs(dy) > 5 or abs(dx) > 5:
            status = "shifted - correction applied"
            shifted += 1
        else:
            status = "ok"
        print(f"  {os.path.basename(v):22s} {res:>10s} {dx:5d} {dy:5d} "
              f"{conf:6.2f}  {status}")
        m = re.search(r"T(\d+)[_-](\d+)", os.path.basename(v))
        rows.append({
            "video": os.path.basename(v),
            "participant": m.group(2) if m else "",
            "task": m.group(1) if m else (a.task or ""),
            "width": w, "height": h,
            "offset_x": dx, "offset_y": dy, "confidence": round(conf, 3),
            "x_min": aoi[0] + dx, "x_max": aoi[1] + dx,
            "y_min": aoi[2] + dy, "y_max": aoi[3] + dy,
        })

    with open(a.out, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        w_.writerows(rows)

    dys = [r["offset_y"] for r in rows if r["confidence"] >= MATCH_MIN]
    print(f"\nWrote {a.out}")
    if dys:
        dys_sorted = sorted(dys)
        print(f"Vertical offset: min {dys_sorted[0]}, median "
              f"{dys_sorted[len(dys_sorted)//2]}, max {dys_sorted[-1]} px")
    print(f"Low confidence: {bad}/{len(rows)}   shifted: {shifted}/{len(rows)}")

    print("\n--- ASSESSMENT ---")
    if bad > len(rows) * 0.1:
        print("  FAIL  Many videos do not match the reference. The stimulus")
        print("        likely changed during data collection. Inspect those")
        print("        recordings before proceeding -- they may not be comparable.")
    elif shifted > len(rows) * 0.1:
        print("  ACTION  Substantial layout drift confirmed. Use the per-video")
        print("          corrected AOI columns rather than a fixed rectangle.")
        print("          Report this in Methods: it is a real nuisance variable")
        print("          that varies between participants.")
    else:
        print("  PASS  Layout is stable. A fixed AOI is acceptable.")


if __name__ == "__main__":
    main()
