# Integration contract — read this first (Sanket + Keshav)

Two pieces are being built in parallel and need to snap together at the end
without a rewrite. This file is the handshake.

## What exists right now (Keshav's side — done)

- `traffic_core/models.py` — the `LaneObservation` dataclass. This is the
  ONLY thing your detection code needs to produce.
- `traffic_core/signal_logic.py` — the adaptive green-time engine (density +
  speed buffer + starvation prevention + emergency override + congestion
  trend flag + explainability string). Takes `LaneObservation`s in, no CV
  code inside it at all.
- `traffic_core/baseline.py` — fixed-timer comparison engine + the
  vehicle-seconds "wait time" metric used for the before/after % improvement.
- `traffic_core/simulator.py` — fake traffic generator standing in for the
  real video feed, so the dashboard already runs end-to-end today.
- `dashboard.py` — the Streamlit app. Run it now with:

  ```bash
  pip install -r requirements.txt
  streamlit run dashboard.py
  ```

  It's fully working against synthetic data. It's also your **fallback
  demo** if the live camera/video breaks on stage — just don't wire in the
  real source and it still tells a complete story.

## What Sanket's pipeline needs to produce

Once per "cycle" (recommend every 1–2 real seconds, or every N frames),
produce a `List[LaneObservation]` — one per lane, 4 total:

```python
from traffic_core.models import LaneObservation

LaneObservation(
    lane_id=1,                                   # which of your 4 ROI boxes
    vehicle_count=7,                              # vehicles currently in that ROI
    class_counts={"car": 4, "motorcycle": 2, "bus": 1, "truck": 0},  # raw YOLO class names
    avg_speed_kmph=18.5,                           # from ByteTrack position deltas + your calibration
    emergency_present=False,                       # leave False; dashboard's manual button sets this for the demo
    timestamp=12.0,                                # seconds since video/session start
)
```

`class_counts` keys should be COCO class names as YOLOv8 gives them
(`motorcycle`, `car`, `bus`, `truck`, `bicycle` if it shows up) — the
dashboard groups them into two-wheeler / four-wheeler / heavy-transport
automatically, no extra work needed on your end.

## Wiring it into the dashboard (do this last, once your detector is stable)

In `dashboard.py`, replace this line:

```python
st.session_state.source = SyntheticTrafficSource(LANE_IDS)
```

with a small adapter class that has the same two methods
(`step(dt) -> List[LaneObservation]`, and `trigger_emergency`/`clear_emergency`
which can just be no-ops if you don't build a real emergency classifier) but
pulls from your video loop instead of the sine-wave generator. Everything
else in the dashboard, the signal engine, and the baseline comparison needs
zero changes.

## Sample videos to test with

- `sample_videos/intersection_busy_street.mp4` — **use this one for the real demo, this is the recommended default now.** Moderately-elevated, oblique (~30-45°) CCTV-style shot, 1280x720, 30fps, ~13s (loops automatically), free-licensed (Mixkit Free License). Matching lane ROI polygons are in `detection/video_configs.py` (`BUSY_STREET_NYC`) — don't re-eyeball coordinates, import that dict. `dashboard.py`'s real-video mode already uses this by default.
- We previously tried a straight-down aerial shot (`intersection_daytime_60s.mp4`) and confirmed (see `WRITEUP.md`) it's undetectable by every COCO-pretrained YOLO variant tested (n/s/m, up to imgsz=1920) — every earlier "detection" on it turned out to be one static object flickering between wrong labels, not real vehicles. It's been removed from `sample_videos/` since it's not usable for anything; the finding itself is preserved in `WRITEUP.md`.
- `sample_videos/intersection_sample.mp4` — night, 6s, fast traffic. Code smoke-test clip only (personal-use license) — good for a quick "does the pipeline run at all" check, not for the pitch.

Run the standalone detector against the real demo clip once `ultralytics` is installed:

```bash
python - <<'PY'
from detection.lane_detector import LiveLaneSource
from detection.video_configs import BUSY_STREET_NYC

source = LiveLaneSource(
    "sample_videos/intersection_busy_street.mp4",
    lane_polygons=BUSY_STREET_NYC,
    conf_threshold=0.25,
)
for _ in range(10):
    for obs in source.step(dt=1.0):
        print(obs)
PY
```

## Emergency vehicles

We are **not** training an ambulance/siren classifier tonight — not enough
time/data. The dashboard has manual trigger buttons per lane that simulate
"emergency vehicle detected here" for the demo. Pitch this honestly as: rule
engine already supports instant override the moment such a signal exists;
production version adds a lightweight classifier as the next engineering
step.
