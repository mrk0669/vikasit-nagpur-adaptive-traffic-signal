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

Measured directly against our own sample footage (static aerial daylight shot of a real 4-way intersection, `sample_videos/intersection_daytime_60s.mp4`), not just quoted from COCO leaderboards:

- **Inference resolution matters more than model size at this camera angle.** At YOLO's default `imgsz=640`, our elevated shot produced **zero** detections — vehicles were too small after downsampling. Raising `imgsz` to 1280 is what makes detection work at all; this is now hardcoded as the default in `detection/lane_detector.py` with a comment explaining why.
- **Nano actually outperformed the larger `yolov8s` on this footage.** At the same confidence threshold, `yolov8n` (mislabeled) but correctly *located* real vehicles, while `yolov8s` — better calibrated — declined to call the same ambiguous nadir-view shapes anything at all, and returned zero. We kept `yolov8n`: for counting/occupancy, correct localization matters more than the exact class label.
- **Class labels are unreliable from directly overhead** — pretrained COCO weights have very little nadir/drone training data, so parked cars are frequently labeled "bus." We verified this by drawing the boxes: they sit correctly on real vehicles, just mislabeled. Since the signal-timing engine only consumes total `vehicle_count` (not the class label), this doesn't affect signal decisions — it only means the two-wheeler/four-wheeler/heavy-transport breakdown shown on the dashboard is best-effort, not authoritative. Flagged honestly rather than hidden.
- Recall (how many of the visibly-present vehicles get detected at all) is noticeably lower than a street-level camera would give — expected for a general-purpose pretrained model on an out-of-distribution viewing angle. A production deployment would fine-tune on an aerial/drone traffic dataset (e.g. VisDrone, UAVDT) rather than rely on pretrained COCO weights alone.
- Runs comfortably real-time on a CUDA GPU (confirmed on our own dev hardware); CPU-only will be noticeably slower per frame — budget for a 1–2s decision cycle rather than sub-second on CPU.
- Speed estimation is a linear pixel→meters calibration (no perspective correction), so absolute speed values carry a real but bounded error (~10–20% depending on camera angle) — reported as approximate speed, used for relative decisions (fast lane vs. slow lane), not as a certified speed-gun reading.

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
