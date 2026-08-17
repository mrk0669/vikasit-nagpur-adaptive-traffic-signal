# Technical write-up — paste-ready slide content

## Architecture

Single 4-lane intersection, one overhead/elevated camera feed →

```
Video frame
   │
   ▼
YOLOv8n (pretrained, COCO weights) — detects vehicles per frame
   │
   ▼
ByteTrack (bundled in ultralytics) — assigns stable IDs across frames
   │
   ├─► Lane assignment: detection center point tested against 4 ROI polygons
   ├─► Speed: pixel displacement of each tracked ID / time, calibrated to m/s
   │
   ▼
LaneObservation × 4 (count, class breakdown, avg speed, emergency flag)
   │
   ▼
Rule-based signal-timing engine (density + speed buffer + starvation
prevention + emergency override + congestion trend flag)
   │
   ▼
Streamlit dashboard — live counts, current signal, explanation text,
adaptive-vs-fixed-timer comparison
```

Fixed-timer baseline runs on the exact same observation stream in parallel, purely for the comparison metric — it never influences the real signal.

## Models / algorithms used

- **YOLOv8n** (nano) — pretrained on COCO, zero training required. Filtered to 5 vehicle classes: bicycle, motorcycle, car, bus, truck.
- **ByteTrack** — multi-object tracker, ships inside `ultralytics`; re-associates detections into consistent tracks even through brief occlusion, which is what makes per-vehicle speed measurable.
- **Signal-timing logic** — deterministic rule-based formula (not a trained model): green time is a function of live vehicle count, a flat safety-time buffer for high-speed lanes, and a starvation-prevention priority score based on how long a lane has waited. Chosen over RL/DL for the timing layer because it's fully explainable in real time (every decision has a printable one-line reason) and needs no training data or simulator — both hard constraints for a 24-hour build.

## Expected accuracy / performance

### A real finding that changed our demo video, reported honestly

Our first demo clip, `sample_videos/intersection_daytime_60s.mp4`, is a static, straight-down ("nadir") aerial shot. Early testing showed detections, and we initially concluded the boxes were correctly located but sometimes mislabeled. **Closer investigation — checking box coordinates across many frames seconds apart — showed that conclusion was wrong.** Every "detection" was the exact same static object in the same pixel location, just flickering between different (wrong) class labels frame to frame (bus, train, car, parking meter). No moving vehicle in that footage was ever detected, at any confidence down to 0.05, by any model size we tested:

| Model | imgsz | Real vehicle-class detections found |
|---|---|---|
| yolov8n | 1280 | 0 (only the static flickering blob) |
| yolov8n | 1920 | 0 (same) |
| yolov8s | 1920 | **0** |
| yolov8m | 1920 | **0** |

Bigger, better-calibrated models don't find more — they correctly find *nothing*, because there's genuinely nothing in this footage that resembles what COCO-pretrained YOLO was trained to recognize. This is a training-distribution gap (extreme nadir/drone angles are rare in COCO), not something a bigger model or higher resolution can fix.

**The fix: a different camera angle, not a different model.** We switched the primary demo clip to `sample_videos/intersection_busy_street.mp4` — a moderately-elevated, oblique (~30-45°) CCTV-style shot, much closer to COCO's actual training distribution. On this footage, `yolov8n` correctly detects 9-15 real vehicles per frame at varied, genuinely moving positions (verified by checking that box coordinates actually change frame to frame, unlike the nadir clip) — real detection, not a lucky-looking false positive.

### What's still true, and what's now corrected

- **Inference resolution still matters at extreme angles.** At YOLO's default `imgsz=640`, the original nadir shot produced zero detections outright; `imgsz=1280` is still the default in `detection/lane_detector.py`. This lesson holds even though that specific clip is no longer the primary demo.
- **`yolov8n` is still the model we use** — but not because it "won" against `yolov8s` on the old footage (that earlier conclusion is retracted above). On the new footage, `yolov8n` detects correctly and is the fastest/most CPU-friendly option, which is now the actual reason for keeping it.
- **Class labels can still be imperfect** on the new footage too (COCO's classes are broad), but detections are now genuinely real, moving vehicles, not a single mislabeled static object.
- Runs comfortably real-time on a CUDA GPU (confirmed on our own dev hardware); CPU-only will be noticeably slower per frame — budget for a 1–2s decision cycle rather than sub-second on CPU.
- Speed estimation is a linear pixel→meters calibration (no perspective correction), so absolute speed values carry a real but bounded error (~10–20% depending on camera angle) — reported as approximate speed, used for relative decisions (fast lane vs. slow lane), not as a certified speed-gun reading.
- **Adaptive vs. fixed-timer, measured end-to-end on the corrected pipeline and video** (not simulated, and not the invalidated old number): running the full clip through YOLOv8n + ByteTrack into the adaptive engine, benchmarked against a fixed-timer baseline on the identical detected traffic — **1.5% reduction in total wait time**, 3 real signal decisions in the window. Reported honestly rather than replaced with a bigger-looking number: this specific 13-second clip shows traffic mostly stopped and queued at a crosswalk, with limited density variation between lanes — the same root cause we found and documented in Part B ("uniform demand gives an adaptive controller nothing to differentiate on"). The pipeline and detection are now genuinely correct; this particular clip just doesn't showcase much density contrast. A longer or more varied real clip would be expected to show a bigger gap, consistent with what Part B measured once given asymmetric ("rush hour") traffic instead of uniform demand.

## Handling Indian-condition edge cases

- **Non-lane-disciplined traffic**: lane assignment uses each vehicle's detection centroid against a lane *region*, not painted lane lines — a vehicle straddling or weaving still gets assigned to whichever region its center currently sits in, rather than failing when lane markings are ignored.
- **Mixed vehicle types**: COCO's five vehicle classes cover the bulk of Indian traffic composition (two-wheelers dominate, then cars, then buses/trucks). Auto-rickshaws are a known gap — they get classified as the nearest visual match (car or motorcycle) for now; a fine-tuned model on an Indian-traffic dataset is the natural next step, not a blocker for this prototype.
- **Occlusion / dense packing**: ByteTrack is specifically designed to keep a vehicle's ID alive through brief occlusion (e.g. a bus blocking a bike momentarily), rather than double counting it as a new vehicle when it re-emerges.
- **Lighting/weather variance**: pretrained COCO weights were trained on a broad, real-world image distribution, giving reasonable baseline robustness to daylight variation; night/heavy-rain footage would need a lower confidence threshold or a fine-tune, called out honestly as future work rather than claimed as solved.

## Scalability, cost, and retrofit

- No new sensor hardware: reuses existing CCTV/traffic cameras already installed at most signalized junctions — this is a software layer on top of infrastructure that's largely already there.
- Per-intersection inference is independent and lightweight enough to run on a low-cost edge device (e.g. a Jetson-class board) or a shared edge server handling several nearby junctions — no need for a central datacenter per city.
- Far cheaper than physical retrofits like under-pavement inductive loop sensors, and easier to maintain (a software update vs. digging up a road).
- Natural scale-up path: aggregate per-intersection outputs into a city-wide traffic ops dashboard, and correlate with third-party live traffic layers (TomTom Traffic Stats, Mapbox Traffic Data, Esri/ArcGIS traffic feeds) for corridor-level and city-level coordination beyond a single junction — an engineering extension, not a redesign.
- Longer-term optimization research: coordinating multiple intersections as one optimization problem is well studied — including a QUBO/quantum-annealing formulation (Hussain et al., arXiv:1912.07134) that showed real gains from coordinating signals, though the paper's own results found quantum annealing performs about on par with classical solvers today. That validates the *approach* (treat signal coordination as a cost-function optimization) without requiring quantum hardware to realize the benefit now — a classical RL or optimization-based coordinator across intersections is the credible next phase.

## Privacy and ethics

Camera frames are processed in memory for detection and tracking only — bounding boxes, a class label, and a centroid position per vehicle per frame. No frames are stored, no faces or license plates are extracted, and no vehicle identity persists beyond the tracking ID needed to compute frame-to-frame speed within a single session. The system counts and times traffic, it does not identify or follow anyone.

## References (for the "Research & References" slide)

- Hussain, H. et al., *"Optimal control of traffic signals using quantum annealing,"* arXiv:1912.07134 — cost-function/QUBO formulation of signal coordination; classical vs. quantum-annealing comparison.
- Ultralytics YOLOv8 + ByteTrack documentation — pretrained detection/tracking used in this prototype.
- TomTom Traffic Stats, Mapbox Traffic Data, Esri/ArcGIS traffic data layers — referenced as future real-world data integration points for city-scale rollout, not used in the current prototype.
