#!/usr/bin/env python3
"""
STEP 5 -- Extraction error in isolation, by blind manual annotation.

Companion to 04_validate_accuracy.py. Where step 4 measures TOTAL end-to-end
error against known targets, this measures only the pipeline's localisation
error: detected indicator centroid vs. where a human says the indicator is.

Together they bound the renderer's own contribution.

WHY THREE SEPARATE MODES
    Blind coding is the whole point. The annotator must never see the
    pipeline's marker, or the comparison is circular and a reviewer will say
    so. --sample therefore writes clean frames for the coder and the pipeline's
    predictions into a separate file the coder never opens. --compare joins
    them afterwards.

    02_extract_gaze.py stores fixations, not per-frame detections, so --sample
    re-runs the detector during its own sequential pass. It maintains the same
    streaming `prev` state, so the predictions are what the study's pipeline
    actually produced, not an isolated-frame approximation.

USAGE
    python3 05_annotate_frames.py --sample --videos videos/ --out annot/
    python3 05_annotate_frames.py --annotate --dir annot/ --coder A
    python3 05_annotate_frames.py --annotate --dir annot/ --coder B --subset 60
    python3 05_annotate_frames.py --compare --dir annot/

ANNOTATION KEYS
    left click  place / move the indicator centre
    n           indicator not visible in this frame
    u           undo this frame's mark
    space       confirm and advance
    b           go back one frame
    q           save and quit (progress is resumable)
"""

import argparse
import csv
import glob
import importlib.util
import math
import os
import random
import re
import statistics
import sys

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("pip install opencv-python numpy")


PER_VIDEO = 3            # 3 x 128 videos = 384 frames, ~75 per task condition
SUBSET_DEFAULT = 60      # double-coded frames for inter-annotator agreement
DISPLAY_MAX = (1600, 900)


def load_detector(script_dir):
    path = os.path.join(script_dir, "02_extract_gaze.py")
    if not os.path.exists(path):
        sys.exit("FATAL: 02_extract_gaze.py not found beside this script.\n"
                 "       The comparison must use the study's own detector.")
    spec = importlib.util.spec_from_file_location("_extract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.detect_dot, float(mod.PX_PER_DEG)


def parse_name(path):
    m = re.search(r"T(\d+)[_-](\d+)", os.path.basename(path))
    return (int(m.group(1)), m.group(2)) if m else (None, None)


# ------------------------------------------------------------------ sample
def sample(videos_dir, outdir, per_video, seed):
    detect_dot, _ = load_detector(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(seed)
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(videos_dir, "*.mp4")))
    if not paths:
        sys.exit(f"no .mp4 under {videos_dir}")

    manifest, predictions = [], []
    for vi, path in enumerate(paths, 1):
        task, pid = parse_name(path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"  ! cannot open {path}")
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 60:
            print(f"  ! too short, skipped: {path}")
            cap.release()
            continue

        # Avoid the first and last second: startup and teardown are not
        # representative of the recording.
        lo, hi = 30, max(31, total - 30)
        picks = sorted(rng.sample(range(lo, hi), min(per_video, hi - lo)))
        want = set(picks)

        prev, idx = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            hit = detect_dot(frame, prev)
            if hit:
                prev = hit
            if idx in want:
                fid = f"P{pid}_T{task}_f{idx:06d}"
                cv2.imwrite(os.path.join(frames_dir, fid + ".png"), frame)
                manifest.append({"frame_id": fid, "video": os.path.basename(path),
                                 "participant": pid, "task": task,
                                 "frame_index": idx})
                predictions.append({
                    "frame_id": fid,
                    "pipeline_detected": int(bool(hit)),
                    "pipeline_x": round(hit[0], 2) if hit else "",
                    "pipeline_y": round(hit[1], 2) if hit else ""})
            idx += 1
        cap.release()
        print(f"  [{vi}/{len(paths)}] {os.path.basename(path)}: "
              f"{len(picks)} frames")

    rng.shuffle(manifest)                    # decouple coding order from task
    for i, r in enumerate(manifest):
        r["order"] = i

    _write(os.path.join(outdir, "manifest.csv"), manifest,
           ["order", "frame_id", "video", "participant", "task", "frame_index"])
    _write(os.path.join(outdir, "pipeline.csv"), predictions,
           ["frame_id", "pipeline_detected", "pipeline_x", "pipeline_y"])

    by_task = {}
    for r in manifest:
        by_task[r["task"]] = by_task.get(r["task"], 0) + 1
    print(f"\n{len(manifest)} frames -> {frames_dir}")
    print("Per task: " + ", ".join(f"T{k}={v}" for k, v in sorted(by_task.items())))
    print("\nmanifest.csv carries NO detection information. Give the coder only")
    print("frames/ and manifest.csv. Keep pipeline.csv closed until --compare.")


def _write(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- annotate
def annotate(outdir, coder, subset):
    manifest = _read(os.path.join(outdir, "manifest.csv"))
    if not manifest:
        sys.exit("no manifest.csv -- run --sample first")
    manifest.sort(key=lambda r: int(r["order"]))
    if subset:
        manifest = manifest[:subset]

    ann_path = os.path.join(outdir, f"annotations_{coder}.csv")
    done = {r["frame_id"]: r for r in _read(ann_path)}
    todo = [r for r in manifest if r["frame_id"] not in done]
    if not todo:
        print(f"All {len(manifest)} frames already coded by {coder}.")
        return
    print(f"Coder {coder}: {len(done)} done, {len(todo)} remaining.")

    state = {"pt": None}

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["pt"] = (x / param, y / param)

    win = f"annotate [{coder}]"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    i = 0
    while 0 <= i < len(todo):
        rec = todo[i]
        img = cv2.imread(os.path.join(outdir, "frames", rec["frame_id"] + ".png"))
        if img is None:
            print(f"  ! missing image for {rec['frame_id']}")
            i += 1
            continue
        h, w = img.shape[:2]
        scale = min(DISPLAY_MAX[0] / w, DISPLAY_MAX[1] / h, 1.0)
        cv2.setMouseCallback(win, on_mouse, scale)
        state["pt"] = None

        while True:
            disp = cv2.resize(img, (int(w * scale), int(h * scale)))
            if state["pt"] == "absent":
                cv2.putText(disp, "NOT VISIBLE", (14, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            elif state["pt"]:
                p = (int(state["pt"][0] * scale), int(state["pt"][1] * scale))
                cv2.drawMarker(disp, p, (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
            cv2.putText(disp, f"{i+1}/{len(todo)}  click / n / u / space / b / q",
                        (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(win, disp)

            k = cv2.waitKey(20) & 0xFF
            if k == ord("n"):
                state["pt"] = "absent"
            elif k == ord("u"):
                state["pt"] = None
            elif k == ord("b"):
                i -= 2
                break
            elif k == ord("q"):
                cv2.destroyAllWindows()
                _save_ann(ann_path, done)
                print(f"Saved {len(done)} annotations -> {ann_path}")
                return
            elif k in (32, 13):
                if state["pt"] is None:
                    continue              # refuse to advance with no decision
                absent = state["pt"] == "absent"
                done[rec["frame_id"]] = {
                    "frame_id": rec["frame_id"],
                    "coder": coder,
                    "visible": 0 if absent else 1,
                    "x": "" if absent else round(state["pt"][0], 2),
                    "y": "" if absent else round(state["pt"][1], 2)}
                _save_ann(ann_path, done)
                break
        i += 1

    cv2.destroyAllWindows()
    print(f"Done. {len(done)} annotations -> {ann_path}")


def _save_ann(path, done):
    _write(path, list(done.values()), ["frame_id", "coder", "visible", "x", "y"])


# ----------------------------------------------------------------- compare
def compare(outdir):
    _, px_per_deg = load_detector(os.path.dirname(os.path.abspath(__file__)))
    manifest = {r["frame_id"]: r for r in _read(os.path.join(outdir, "manifest.csv"))}
    pipe = {r["frame_id"]: r for r in _read(os.path.join(outdir, "pipeline.csv"))}
    coders = sorted(glob.glob(os.path.join(outdir, "annotations_*.csv")))
    if not coders:
        sys.exit("no annotations_*.csv")

    anns = {}
    for p in coders:
        name = re.sub(r".*annotations_(.+)\.csv", r"\1", p)
        anns[name] = {r["frame_id"]: r for r in _read(p)}
    primary = sorted(anns, key=lambda k: -len(anns[k]))[0]
    print(f"Coders: " + ", ".join(f"{k} (n={len(v)})" for k, v in anns.items()))
    print(f"Primary coder: {primary}\n")

    rows, errs = [], []
    tally = {"hit": 0, "miss": 0, "false_positive": 0, "true_negative": 0}
    for fid, a in anns[primary].items():
        p = pipe.get(fid)
        if not p:
            continue
        a_vis = a["visible"] == "1"
        p_vis = p["pipeline_detected"] == "1"
        err_px = ""
        if a_vis and p_vis:
            err_px = math.hypot(float(p["pipeline_x"]) - float(a["x"]),
                                float(p["pipeline_y"]) - float(a["y"]))
            errs.append(err_px)
            out = "hit"
        elif a_vis and not p_vis:
            out = "miss"
        elif p_vis and not a_vis:
            out = "false_positive"
        else:
            out = "true_negative"
        tally[out] += 1
        m = manifest.get(fid, {})
        rows.append({"frame_id": fid, "task": m.get("task", ""),
                     "participant": m.get("participant", ""),
                     "outcome": out,
                     "error_px": round(err_px, 2) if err_px != "" else "",
                     "error_deg": round(err_px / px_per_deg, 3) if err_px != "" else ""})

    _write(os.path.join(outdir, "comparison.csv"), rows,
           ["frame_id", "participant", "task", "outcome", "error_px", "error_deg"])

    n = sum(tally.values())
    print(f"{'outcome':<18}{'n':>6}{'share':>9}")
    print("-" * 33)
    for k in ("hit", "miss", "false_positive", "true_negative"):
        print(f"{k:<18}{tally[k]:>6}{tally[k]/n:>9.1%}")

    vis = tally["hit"] + tally["miss"]
    notvis = tally["false_positive"] + tally["true_negative"]
    print(f"\nIndicator visible to the coder     : {vis} frames")
    print(f"Indicator not visible to the coder : {notvis} frames")
    if vis:
        print(f"Detection hit rate      : {tally['hit']/vis:.1%}  (n={vis})")
    if notvis:
        print(f"False-positive rate     : {tally['false_positive']/notvis:.1%}  (n={notvis})")
        if notvis < 20:
            print("  NOTE: too few not-visible frames for a stable rate. Report the")
            print("        raw counts rather than this percentage.")

    if errs:
        errs.sort()
        q95 = errs[min(len(errs) - 1, int(0.95 * len(errs)))]
        print(f"\nLocalisation error, {len(errs)} hits")
        print(f"  median : {statistics.median(errs):6.2f} px "
              f"({statistics.median(errs)/px_per_deg:.3f} deg)")
        print(f"  mean   : {statistics.mean(errs):6.2f} px "
              f"({statistics.mean(errs)/px_per_deg:.3f} deg)")
        print(f"  p95    : {q95:6.2f} px ({q95/px_per_deg:.3f} deg)")
        print(f"  max    : {max(errs):6.2f} px ({max(errs)/px_per_deg:.3f} deg)")

    # inter-annotator agreement on doubly coded frames
    others = [k for k in anns if k != primary]
    for o in others:
        shared = [f for f in anns[o]
                  if f in anns[primary]
                  and anns[o][f]["visible"] == "1" == anns[primary][f]["visible"]]
        if not shared:
            continue
        d = [math.hypot(float(anns[o][f]["x"]) - float(anns[primary][f]["x"]),
                        float(anns[o][f]["y"]) - float(anns[primary][f]["y"]))
             for f in shared]
        agree = sum(1 for f in anns[o]
                    if f in anns[primary]
                    and anns[o][f]["visible"] == anns[primary][f]["visible"])
        tot = sum(1 for f in anns[o] if f in anns[primary])
        print(f"\nInter-annotator {primary} vs {o}, {tot} shared frames")
        print(f"  visibility agreement : {agree}/{tot} ({agree/tot:.1%})")
        print(f"  position difference  : median {statistics.median(d):.2f} px, "
              f"mean {statistics.mean(d):.2f} px  (n={len(d)})")

    print(f"\n-> {os.path.join(outdir, 'comparison.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--annotate", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--videos")
    ap.add_argument("--dir", default="annot")
    ap.add_argument("--out", default="annot")
    ap.add_argument("--coder", default="A")
    ap.add_argument("--subset", type=int, nargs="?", const=SUBSET_DEFAULT)
    ap.add_argument("--per-video", type=int, default=PER_VIDEO)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    if a.sample:
        if not a.videos:
            ap.error("--sample needs --videos")
        sample(a.videos, a.out, a.per_video, a.seed)
    elif a.annotate:
        annotate(a.dir, a.coder, a.subset)
    elif a.compare:
        compare(a.dir)
    else:
        ap.error("pick one of --sample / --annotate / --compare")


if __name__ == "__main__":
    main()
