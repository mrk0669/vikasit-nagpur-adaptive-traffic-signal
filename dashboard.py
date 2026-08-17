"""
Step 4: live dashboard.

Runs the adaptive engine and the fixed-timer baseline side by side on the
same traffic stream and shows:

  - per-lane vehicle count (+ two-wheeler/four-wheeler/heavy split) and speed
  - which lane is green right now and the countdown
  - the one-line explanation for the latest decision
  - a rolling decision log
  - the adaptive-vs-fixed-timer wait time comparison

Data source is switchable live from the sidebar: synthetic (safe fallback,
always available) or real video (YOLOv8n + ByteTrack running on
sample_videos/intersection_busy_street.mp4, see detection/lane_detector.py).

Run with:
    streamlit run dashboard.py
"""

import time

import streamlit as st

from traffic_core.baseline import FixedTimerBaseline, FixedTimerConfig, WaitTimeTracker
from traffic_core.signal_logic import AdaptiveSignalEngine, EngineConfig
from traffic_core.simulator import SyntheticTrafficSource

LANE_IDS = [1, 2, 3, 4]
TICK_SECONDS = 1.0  # how much simulated time passes per dashboard refresh

SIMULATED = "Simulated traffic"
REAL_VIDEO = "Real video (YOLOv8 + ByteTrack)"
DATA_SOURCES = [SIMULATED, REAL_VIDEO]

st.set_page_config(page_title="Adaptive Traffic Signal — Live Dashboard", layout="wide")


def _build_source(mode: str):
    if mode == REAL_VIDEO:
        # imported lazily so the simulated-data path never depends on
        # ultralytics/opencv being installed -- keeps the safe fallback safe
        from detection.lane_detector import LiveLaneSource
        from detection.video_configs import BUSY_STREET_NYC
        # intersection_busy_street.mp4, not intersection_daytime_60s.mp4:
        # the straight-down aerial clip turned out to be undetectable by any
        # COCO-pretrained YOLO variant (see WRITEUP.md) -- this oblique
        # CCTV-angle clip is what actually detects real moving traffic.
        return LiveLaneSource(
            "sample_videos/intersection_busy_street.mp4",
            lane_polygons=BUSY_STREET_NYC,
            conf_threshold=0.25,
        )
    return SyntheticTrafficSource(LANE_IDS)


# ---------- one-time session state setup ----------

def _init_state(mode: str = SIMULATED):
    st.session_state.data_source_mode = mode
    st.session_state.source = _build_source(mode)
    st.session_state.engine = AdaptiveSignalEngine(LANE_IDS, EngineConfig())
    st.session_state.baseline = FixedTimerBaseline(LANE_IDS, FixedTimerConfig())
    st.session_state.tracker = WaitTimeTracker()
    st.session_state.now = 0.0
    st.session_state.latest_obs = st.session_state.source.step(dt=0)  # t=0 snapshot
    st.session_state.decision_log = []
    st.session_state.running = False


if "engine" not in st.session_state:
    _init_state()

engine: AdaptiveSignalEngine = st.session_state.engine
baseline: FixedTimerBaseline = st.session_state.baseline
tracker: WaitTimeTracker = st.session_state.tracker
source = st.session_state.source  # SyntheticTrafficSource or LiveLaneSource -- same step()/trigger_emergency() interface


# ---------- sidebar controls ----------

st.sidebar.title("Controls")

chosen_source = st.sidebar.selectbox(
    "Data source", DATA_SOURCES,
    index=DATA_SOURCES.index(st.session_state.data_source_mode),
)
if chosen_source != st.session_state.data_source_mode:
    with st.spinner("Loading YOLOv8 model + video…" if chosen_source == REAL_VIDEO else "Resetting…"):
        _init_state(chosen_source)
    st.rerun()

if st.session_state.data_source_mode == REAL_VIDEO:
    st.sidebar.caption("Running real YOLOv8n + ByteTrack detection on sample_videos/intersection_busy_street.mp4.")
else:
    st.sidebar.caption("Synthetic data — switch to real video above once you want to demo actual detection.")

play = st.sidebar.toggle("▶ Auto-run", value=st.session_state.running)
st.session_state.running = play
manual_tick = st.sidebar.button("⏭ Advance one tick", disabled=play)

st.sidebar.divider()
st.sidebar.subheader("🚨 Emergency vehicle trigger (demo)")
st.sidebar.caption("Simulates an ambulance/fire-truck being detected in a lane.")
emg_cols = st.sidebar.columns(4)
for i, lid in enumerate(LANE_IDS):
    if emg_cols[i].button(f"Lane {lid}", key=f"emg_{lid}"):
        source.trigger_emergency(lid)
if st.sidebar.button("Clear emergency"):
    source.clear_emergency()

if st.sidebar.button("🔄 Reset simulation"):
    _init_state()
    st.rerun()


# ---------- advance simulation ----------

def advance_tick():
    st.session_state.now += TICK_SECONDS
    now = st.session_state.now
    obs = source.step(dt=TICK_SECONDS)
    st.session_state.latest_obs = obs

    engine.record(obs)

    adaptive_decision = engine.decide(obs, now)
    if adaptive_decision:
        st.session_state.decision_log.insert(0, adaptive_decision)
        st.session_state.decision_log = st.session_state.decision_log[:12]
        # after an emergency-triggered green, clear the flag so it doesn't loop forever
        if adaptive_decision.is_emergency:
            source.clear_emergency()

    baseline.decide(now)  # fixed timer just cycles regardless of return value

    tracker.tick(obs, engine.current_lane, baseline.current_lane, dt=TICK_SECONDS)


if manual_tick or play:
    advance_tick()


# ---------- layout ----------

st.title("🚦 Adaptive Traffic Signal — Live Dashboard")
st.caption(f"Simulated time elapsed: {st.session_state.now:.0f}s")

if st.session_state.data_source_mode == REAL_VIDEO and getattr(source, "last_annotated_frame", None) is not None:
    st.subheader("📹 Live detection feed")
    st.caption("The actual video frame the numbers below came from — lane ROIs outlined, "
               "every detected vehicle boxed and labeled, gray boxes are detections outside all 4 lanes.")
    # OpenCV frames are BGR; Streamlit/browsers expect RGB, so flip the channel order for display
    st.image(source.last_annotated_frame[:, :, ::-1], use_container_width=True)
    st.divider()

lane_cols = st.columns(4)
flags = engine.congestion_flags()
for i, lid in enumerate(LANE_IDS):
    obs = next(o for o in st.session_state.latest_obs if o.lane_id == lid)
    grouped = obs.grouped_counts
    with lane_cols[i]:
        is_green = engine.current_lane == lid
        badge = "🟢 GREEN" if is_green else "🔴 red"
        st.subheader(f"Lane {lid} — {badge}")
        if is_green:
            st.metric("Time remaining", f"{engine.remaining_green(st.session_state.now):.0f}s")
        st.write(f"**{obs.vehicle_count}** vehicles")
        st.caption(
            f"🏍️ {grouped['two_wheeler']}  ·  🚗 {grouped['four_wheeler']}  ·  🚚 {grouped['heavy_transport']}"
        )
        st.write(f"Avg speed: **{obs.avg_speed_kmph:.0f} km/h**")
        if obs.emergency_present:
            st.error("🚨 Emergency vehicle present")
        if flags.get(lid):
            st.warning("📈 Building congestion")

st.divider()

log_col, metric_col = st.columns([2, 1])

with log_col:
    st.subheader("Decision log (adaptive engine)")
    if st.session_state.decision_log:
        for d in st.session_state.decision_log:
            st.write(("🚨 " if d.is_emergency else "• ") + d.reason)
    else:
        st.caption("No decisions yet — press *Advance one tick* or turn on *Auto-run*.")

with metric_col:
    st.subheader("Adaptive vs. fixed-timer baseline")
    st.metric("Adaptive total wait (veh·s)", f"{tracker.total_adaptive:,.0f}")
    st.metric("Fixed-timer total wait (veh·s)", f"{tracker.total_fixed:,.0f}")
    st.metric("Improvement", f"{tracker.improvement_pct:.1f}%")
    st.caption(
        "Metric: sum over time of (vehicles waiting at red × seconds waited), "
        "same traffic stream fed to both controllers."
    )

if play:
    time.sleep(0.6)
    st.rerun()
