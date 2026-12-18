# Gaze extraction from screen-recorded eye-tracking overlays

Computer vision pipeline that recovers fixation and saccade metrics from screen
recordings in which eye-tracking software renders a gaze indicator onto the
captured frame.

This repository accompanies the manuscript *Gaze Metrics Identify the Task
Condition, Not the User: Reliability and Cross-Validated Classification Evidence
from Screen-Recorded Eye Tracking*, submitted to the International Journal of
Computing and Digital Systems.

## Why this exists

Consumer eye trackers such as the Tobii Eye Tracker 5 expose no sanctioned raw
gaze stream for research use. Where a gaze indicator is rendered onto a screen
capture, the recording itself becomes the only available data source. This
pipeline treats that recording as a measurement instrument, and documents five
failure modes that otherwise yield complete, plausible, and wholly incorrect
metric tables.

## Requirements

```
python >= 3.8
opencv-python
numpy
```

No other dependencies. The analysis scripts implement their own statistics, so
results do not shift with SciPy versions.

## Configuration before first use

Screen geometry is set at the top of `02_extract_gaze.py` and must match the
recording setup, or every threshold expressed in degrees of visual angle will be
wrong:

```python
SCREEN_W_PX, SCREEN_H_PX = 1920, 1080
SCREEN_DIAG_IN = 24.0
VIEW_DIST_M = 0.60
```

The indicator palette in `GAZE_HEX` is specific to the overlay renderer and must
be re-sampled for any other setup. Step 1 does this.

## Pipeline

Run in order. Steps 0, 1 and 3 are gates: do not continue past a step that does
not report PASS or PROCEED.

### 0. AOI alignment check

Fixed-pixel AOIs do not follow page content. Where browser chrome height differs
between sessions, or a cookie banner appears in some but not others, the same
AOI frames different material. This varies between participants but not within
them, so it depresses between-task reliability and biases dwell time and
time-to-first-fixation in a way that no refinement of fixation detection can
repair.

```bash
# inspect the anchor patch that will be used
python3 00_check_aoi_alignment.py --reference videos/T1_001.mp4 \
    --aoi 236,421,672,842 --save-anchor anchor_T1.png

# measure each recording's content offset
python3 00_check_aoi_alignment.py --reference videos/T1_001.mp4 \
    --aoi 236,421,672,842 --batch videos/ --task 1 --out aoi_offsets.csv
```

### 1. Calibrate colour and validate detection

```bash
python3 01_validate_detection.py --video T1_040.mp4 --sample-colours
python3 01_validate_detection.py --video T1_040.mp4 --out check_T1_040/
```

Reports the indicator's actual colours and writes annotated frames. Open them.
Confirm the indicator is detected **while the participant is reading**, not only
while the gaze point is moving. Paste the reported colours into `GAZE_HEX`.

### 2. Extract gaze

```bash
python3 02_extract_gaze.py --batch videos/ --aoi-file aois.csv --out results/
```

`aois.csv`:

```
task,x_min,x_max,y_min,y_max
1,236,421,672,842
```

Videos must be named so that task and participant are recoverable, for example
`T1_040.mp4`. Outputs per-recording fixation lists and a combined
`metrics_v2.csv`.

### 3. Reliability check

```bash
python3 03_reliability_check.py --metrics results/metrics_v2.csv
```

Compares within-task odd-even split-half reliability against between-condition
ICC(1), and reports which interpretation the data support.

Note that count-normalised metrics are excluded from the split-half comparison.
Odd-even splitting forces them toward unity even on data with no within-person
consistency; this was confirmed by simulation, where fixation rate reached 0.998
and fixation-time proportion 0.935 on data constructed to have none.

### 4. Extraction error by blind annotation

```bash
python3 05_annotate_frames.py --sample --videos videos/ --out annot/
python3 05_annotate_frames.py --annotate --dir annot/ --coder A
python3 05_annotate_frames.py --compare --dir annot/
```

Samples frames, collects manual annotations **without** showing the pipeline's
prediction, then reports localisation error, detection hit rate, and
false-positive rate. Blind coding is deliberate: if the coder sees the
pipeline's marker, the comparison is circular.

## Corrections relative to a naive implementation

1. **No motion gating.** Requiring inter-frame motion makes the indicator vanish
   during fixations, which are by definition stationary and are the very events
   being measured.
2. **No AOI bias in candidate selection.** Scoring candidates by whether they
   fall inside the AOI inflates dwell time and deflates time-to-first-fixation.
3. **Fixations break at detection gaps** and require a minimum sample count,
   rather than bridging dropouts of arbitrary length.
4. **Saccades computed between all consecutive fixations**, not only within-AOI
   fixations, which otherwise makes the metric a function of AOI width.
5. **Thresholds expressed in degrees of visual angle**, derived from screen
   geometry rather than fixed in pixels.

## Not included

Screen recordings and participant-level data are not distributed. They contain
participants' screen contents together with their gaze traces, and a portion of
the sample consists of minors. Requests regarding derived, de-identified data
may be directed to the corresponding author.

## Citation

Aziza, R. F. A., Frobenius, A. C., & Huda, A. A. (2026). Gaze Metrics Identify
the Task Condition, Not the User: Reliability and Cross-Validated Classification
Evidence from Screen-Recorded Eye Tracking. International Journal of Computing
and Digital Systems.

## License

MIT. See `LICENSE`.
