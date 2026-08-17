"""
Judge-facing demo page: matches the "4 real videos arranged like a real
4-way junction" mockup — one independent video feed per lane (North/South/
East/West), each with its own traffic-light indicator, live vehicle count,
decision reason, and green-time countdown.

Reuses the EXISTING decision logic (traffic_core.signal_logic) untouched --
this page is only the visual layer on top of it, wired to
detection.multi_video_source.MultiVideoLaneSource for real per-lane
detection instead of one video split into 4 ROI regions.

Run with:
    streamlit run dashboard.py
then open "Junction Demo" from the sidebar.
"""

import time

import streamlit as st

from traffic_core.signal_logic import AdaptiveSignalEngine, EngineConfig

st.set_page_config(page_title="Smart Intersection Dashboard", layout="wide")

LANE_NAMES = {1: "North", 2: "West", 3: "East", 4: "South"}
DEFAULT_VIDEOS = {
    1: "sample_videos/lane_north_busy_street.mp4",
    2: "sample_videos/lane_west_intersection.mp4",
    3: "sample_videos/lane_east_vegas2.mp4",
    4: "sample_videos/lane_south_vegas.mp4",
}
LANE_IDS = [1, 2, 3, 4]

st.markdown(
    """
    <style>
    .junction-title {background:#1E3A8A; color:white; padding:14px 20px; border-radius:8px;
        font-size:22px; font-weight:700; margin-bottom:18px;}
    .lane-card {background:#0F172A; border-radius:10px; padding:12px; margin-bottom:10px;}
    .lane-name {color:#93C5FD; font-weight:700; font-size:14px; text-transform:uppercase;
        letter-spacing:1px; margin-bottom:6px;}
    .lane-reason {color:#CBD5E1; font-size:12.5px; margin-top:6px;}
    .lane-count {color:white; font-size:15px; font-weight:600;}
    .junction-center {background:#334155; color:#E2E8F0; border-radius:10px; padding:18px;
        text-align:center; font-weight:700; font-size:14px; height:100%;
        display:flex; align-items:center; justify-content:center;}
    </style>
    """,
    unsafe_allow_html=True,
)


def traffic_light_html(active: str) -> str:
    """3 stacked circles, red/yellow/green -- only the active one lit,
    matching a normal real-world signal light."""
    colors = {"red": "#EF4444", "yellow": "#F59E0B", "green": "#22C55E"}
    dim = "#3F3F46"
    circles = ""
    for c in ["red", "yellow", "green"]:
        lit = c == active
        fill = colors[c] if lit else dim
        glow = f"box-shadow:0 0 10px {colors[c]};" if lit else ""
        circles += (
            f'<div style="width:20px;height:20px;border-radius:50%;background:{fill};'
            f'margin:3px auto;{glow}"></div>'
        )
    return f'<div style="background:#000;padding:6px 5px;border-radius:6px;display:inline-block;">{circles}</div>'


# ---------------- state ----------------

def _init_state():
    from detection.multi_video_source import MultiVideoLaneSource
    st.session_state.jd_source = MultiVideoLaneSource(
        dict(DEFAULT_VIDEOS), lane_labels=LANE_NAMES, conf_threshold=0.25,
    )
    st.session_state.jd_engine = AdaptiveSignalEngine(LANE_IDS, EngineConfig())
    st.session_state.jd_now = 0.0
    st.session_state.jd_latest_obs = None
    st.session_state.jd_running = False
    st.session_state.jd_last_decision = None


if "jd_source" not in st.session_state:
    with st.spinner("Loading YOLOv8 model + 4 lane videos…"):
        _init_state()

source = st.session_state.jd_source
engine: AdaptiveSignalEngine = st.session_state.jd_engine


# ---------------- sidebar: controls + per-lane upload ----------------

st.sidebar.title("Controls")
play = st.sidebar.toggle("▶ Auto-run", value=st.session_state.jd_running)
st.session_state.jd_running = play
manual_tick = st.sidebar.button("⏭ Advance one tick", disabled=play)

st.sidebar.divider()
st.sidebar.subheader("🚨 Emergency vehicle trigger (demo)")
emg_cols = st.sidebar.columns(4)
for i, lid in enumerate(LANE_IDS):
    if emg_cols[i].button(LANE_NAMES[lid][:1], key=f"jd_emg_{lid}", help=f"Trigger emergency in {LANE_NAMES[lid]}"):
        source.trigger_emergency(lid)
if st.sidebar.button("Clear emergency"):
    source.clear_emergency()

st.sidebar.divider()
st.sidebar.subheader("📹 Swap a lane's video")
st.sidebar.caption("Upload your own clip for any lane — replaces the demo default live.")
upload_lane = st.sidebar.selectbox("Lane", LANE_IDS, format_func=lambda l: LANE_NAMES[l])
uploaded = st.sidebar.file_uploader("Video file (mp4)", type=["mp4", "mov", "avi"], key="jd_upload")
if uploaded is not None and st.sidebar.button("Use this video"):
    import os
    tmp_path = os.path.join("sample_videos", f"_uploaded_lane{upload_lane}.mp4")
    with open(tmp_path, "wb") as f:
        f.write(uploaded.getbuffer())
    source.replace_lane_video(upload_lane, tmp_path)
    st.sidebar.success(f"{LANE_NAMES[upload_lane]} now using {uploaded.name}")

if st.sidebar.button("🔄 Reset simulation"):
    _init_state()
    st.rerun()


# ---------------- advance ----------------

def advance_tick():
    st.session_state.jd_now += 1.0
    now = st.session_state.jd_now
    obs = source.step(dt=1.0)
    st.session_state.jd_latest_obs = obs
    engine.record(obs)
    decision = engine.decide(obs, now)
    if decision:
        st.session_state.jd_last_decision = decision
        if decision.is_emergency:
            source.clear_emergency()


if manual_tick or play:
    advance_tick()

if st.session_state.jd_latest_obs is None:
    advance_tick()

obs_by_lane = {o.lane_id: o for o in st.session_state.jd_latest_obs}
now = st.session_state.jd_now


# ---------------- layout: cross/plus shape matching the mockup ----------------

st.markdown('<div class="junction-title">🚦 Smart Intersection Dashboard — Live Demo (Prototype)</div>',
            unsafe_allow_html=True)
st.caption(f"Simulated time elapsed: {now:.0f}s  ·  every lane is its own independent video feed, "
           f"detected live with YOLOv8 + ByteTrack — the same decision engine as the single-camera dashboard.")


def render_lane(lane_id: int):
    obs = obs_by_lane.get(lane_id)
    is_green = engine.current_lane == lane_id
    active_color = "green" if is_green else "red"
    remaining = engine.remaining_green(now) if is_green else None

    st.markdown(f'<div class="lane-card"><div class="lane-name">Lane: {LANE_NAMES[lane_id]}</div>', unsafe_allow_html=True)
    frame = source.last_annotated_frames.get(lane_id)
    if frame is not None:
        st.image(frame[:, :, ::-1], use_container_width=True)
    left, right = st.columns([3, 1])
    with left:
        st.markdown(f'<div class="lane-count">Vehicles detected: {obs.vehicle_count if obs else 0}</div>',
                    unsafe_allow_html=True)
        if is_green and remaining is not None:
            st.markdown(f'<div class="lane-count" style="color:#22C55E;">GREEN: {remaining:.0f}s</div>',
                        unsafe_allow_html=True)
        if obs and obs.emergency_present:
            st.markdown('<div class="lane-count" style="color:#EF4444;">🚨 EMERGENCY</div>', unsafe_allow_html=True)
        reason = (st.session_state.jd_last_decision.reason
                  if st.session_state.jd_last_decision and st.session_state.jd_last_decision.lane_id == lane_id
                  else ("Currently green" if is_green else "Waiting"))
        st.markdown(f'<div class="lane-reason">Reason: {reason}</div>', unsafe_allow_html=True)
    with right:
        st.markdown(traffic_light_html(active_color), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


top_l, top_c, top_r = st.columns([1, 2, 1])
with top_c:
    render_lane(1)  # North

mid_l, mid_c, mid_r = st.columns([2, 1, 2])
with mid_l:
    render_lane(2)  # West
with mid_c:
    st.markdown('<div class="junction-center">JUNCTION<br/>4 lanes</div>', unsafe_allow_html=True)
with mid_r:
    render_lane(3)  # East

bot_l, bot_c, bot_r = st.columns([1, 2, 1])
with bot_c:
    render_lane(4)  # South

if play:
    time.sleep(0.6)
    st.rerun()
