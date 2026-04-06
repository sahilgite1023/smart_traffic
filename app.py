from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.emergency_detection import EmergencyDetector
from modules.database import TrafficDatabase
from modules.traffic_logic import build_traffic_summary
from modules.environment import IntersectionEnv, LANES
from modules.rl_agent import QLearningAgent
from modules.vehicle_detection import VehicleDetector


BASE_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger("smart_traffic_app")

st.set_page_config(page_title="Smart Traffic Management", page_icon=":vertical_traffic_light:", layout="wide")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def _initialize_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "running" not in st.session_state:
        st.session_state.running = False
    if "step_counter" not in st.session_state:
        st.session_state.step_counter = 0
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "env" not in st.session_state:
        st.session_state.env = None


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def _get_detector() -> VehicleDetector:
    # lane_count=1 because each camera feed represents one lane.
    return VehicleDetector(model_path="yolov8n.pt", confidence=0.35, lane_count=1)


def _save_uploaded_video(uploaded_file) -> Optional[str]:
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


def _lane_sources_ui() -> Dict[str, Optional[str | int]]:
    """Collect 4 feed sources from the sidebar."""
    sample_path = BASE_DIR / "assets" / "traffic.mp4"
    sources: Dict[str, Optional[str | int]] = {}

    st.subheader("Video Inputs")
    st.caption("Provide 4 feeds: North, South, East, West (upload videos or use webcams).")

    for lane in LANES:
        with st.expander(f"{lane} feed", expanded=(lane == "North")):
            mode = st.radio(
                f"{lane} source",
                ["Sample", "Webcam", "Upload"],
                index=0,
                key=f"{lane}_mode",
                horizontal=True,
            )
            if mode == "Sample":
                if sample_path.exists():
                    sources[lane] = str(sample_path)
                else:
                    st.warning("Sample video missing: add assets/traffic.mp4")
                    sources[lane] = None
            elif mode == "Webcam":
                cam_index = st.number_input(f"{lane} webcam index", min_value=0, max_value=10, value=0, step=1, key=f"{lane}_cam")
                sources[lane] = int(cam_index)
            else:
                uploaded = st.file_uploader(f"Upload {lane} video", type=["mp4", "avi", "mov"], key=f"{lane}_upload")
                sources[lane] = _save_uploaded_video(uploaded)
    return sources


def _load_video_source(source_mode: str, uploaded_file) -> str | int | None:
    sample_path = BASE_DIR / "assets" / "traffic.mp4"

    if source_mode == "Sample video (assets/traffic.mp4)":
        if sample_path.exists():
            return str(sample_path)
        st.warning("Sample video not found. Add assets/traffic.mp4 or use webcam/upload.")
        return None

    if source_mode == "Webcam":
        return 0

    if uploaded_file is None:
        return None

    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


def _overlay_signal(frame_bgr, label: str, color_bgr: Tuple[int, int, int]) -> None:
    cv2.rectangle(frame_bgr, (10, 10), (210, 55), (0, 0, 0), -1)
    cv2.putText(frame_bgr, label, (18, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_bgr, 2)


def _run_rl_pipeline(
    sources: Dict[str, str | int],
    training_mode: bool,
    model_path: str,
    frame_skip: int,
) -> None:
    detector = _get_detector()
    emergency_detector = EmergencyDetector()
    database = TrafficDatabase(db_path=str(BASE_DIR / "data" / "traffic_logs.db"))

    if st.session_state.env is None:
        st.session_state.env = IntersectionEnv(step_duration_sec=1.0, yellow_duration_sec=3.0)
        st.session_state.env.reset()

    if st.session_state.agent is None:
        if Path(model_path).exists():
            st.session_state.agent = QLearningAgent.load(model_path)
        else:
            st.session_state.agent = QLearningAgent()

    env: IntersectionEnv = st.session_state.env
    agent: QLearningAgent = st.session_state.agent

    caps: Dict[str, cv2.VideoCapture] = {}
    for lane, src in sources.items():
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            st.error(
                f"Could not open {lane} feed. "
                "On Streamlit Cloud, MP4 decoding may fail without codecs; try AVI/MJPEG or use Render/Docker."
            )
            for c in caps.values():
                c.release()
            return
        caps[lane] = cap

    # Layout: 2x2 video grid.
    grid_row1 = st.columns(2)
    grid_row2 = st.columns(2)
    placeholders = {
        "North": grid_row1[0].empty(),
        "South": grid_row1[1].empty(),
        "East": grid_row2[0].empty(),
        "West": grid_row2[1].empty(),
    }

    metrics = st.container()
    charts = st.container()
    table_placeholder = st.empty()

    fps_window: List[float] = []
    processed_index = 0

    current_state = env.get_state([0, 0, 0, 0])

    while st.session_state.running:
        loop_start = time.time()
        processed_index += 1

        frames: Dict[str, Optional[Any]] = {}
        for lane, cap in caps.items():
            ok, frame = cap.read()
            if not ok:
                frames[lane] = None
            else:
                frames[lane] = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)

        if any(frame is None for frame in frames.values()):
            break

        if processed_index % max(1, int(frame_skip)) != 0:
            continue

        counts = [0, 0, 0, 0]
        emergency_lane: Optional[int] = None
        emergency_score_max = 0.0

        annotated_frames: Dict[str, Any] = {}
        per_lane_class_counts: Dict[str, Dict[str, int]] = {}

        for idx, lane in enumerate(LANES):
            frame = frames[lane]
            detections, _, annotated = detector.detect_vehicles(frame)
            summary = build_traffic_summary(detections, lane_counts={1: len(detections)})
            counts[idx] = summary.total_vehicles
            per_lane_class_counts[lane] = {
                "car": summary.class_counts.get("car", 0),
                "bike": summary.class_counts.get("bike", 0),
                "bus": summary.class_counts.get("bus", 0),
                "truck": summary.class_counts.get("truck", 0),
            }

            found, _, score = emergency_detector.detect_emergency(frame, detections)
            if found and score >= emergency_score_max:
                emergency_score_max = score
                emergency_lane = idx

            annotated_frames[lane] = annotated

        # Agent action + environment transition.
        forced_action = emergency_lane if emergency_lane is not None else None
        action = agent.act(current_state, training=training_mode, forced_action=forced_action)
        next_state, reward, _, info = env.step(counts, requested_green=action, emergency_lane=emergency_lane)

        if training_mode:
            agent.update(current_state, action, reward, next_state)

        current_state = next_state
        st.session_state.step_counter += 1

        # FPS
        fps = 1.0 / max(time.time() - loop_start, 1e-6)
        fps_window.append(fps)
        if len(fps_window) > 20:
            fps_window.pop(0)
        rolling_fps = sum(fps_window) / len(fps_window)

        # Overlay signal state on each frame.
        for idx, lane in enumerate(LANES):
            frame_bgr = annotated_frames[lane]
            if info.phase == "YELLOW":
                _overlay_signal(frame_bgr, f"{lane}: YELLOW", (0, 255, 255))
            else:
                if info.active_green == idx:
                    _overlay_signal(frame_bgr, f"{lane}: GREEN", (0, 255, 0))
                else:
                    _overlay_signal(frame_bgr, f"{lane}: RED", (0, 0, 255))

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            placeholders[lane].image(rgb, channels="RGB", use_container_width=True)

        total_vehicles = int(sum(counts))
        density = "Low" if total_vehicles <= 10 else "Medium" if total_vehicles <= 20 else "High"
        current_time = time.strftime("%H:%M:%S")

        database.log_event(
            total_vehicles=total_vehicles,
            density=density,
            signal_time=3 if info.phase == "YELLOW" else 30,
            active_lane=int(info.active_green) + 1 if info.active_green is not None else 0,
            emergency_override=bool(info.emergency_override),
            timestamp=current_time,
        )

        st.session_state.history.append(
            {
                "time": current_time,
                "reward": float(reward),
                "total": total_vehicles,
                "density": density,
                "phase": info.phase,
                "green": (LANES[info.active_green] if info.active_green is not None else "ALL_RED"),
                "eps": float(agent.config.epsilon),
                "fps": float(rolling_fps),
                "N": counts[0],
                "S": counts[1],
                "E": counts[2],
                "W": counts[3],
                "wN": int(round(env.waiting_time_sec[0])),
                "wS": int(round(env.waiting_time_sec[1])),
                "wE": int(round(env.waiting_time_sec[2])),
                "wW": int(round(env.waiting_time_sec[3])),
                "emergency_lane": (LANES[emergency_lane] if emergency_lane is not None else "None"),
            }
        )
        st.session_state.history = st.session_state.history[-500:]

        with metrics:
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Mode", "TRAIN" if training_mode else "INFER")
            c2.metric("Phase", info.phase)
            c3.metric("Green", LANES[info.active_green] if info.active_green is not None else "ALL_RED")
            c4.metric("Reward", f"{reward:.2f}")
            c5.metric("Total Vehicles", total_vehicles)
            c6.metric("FPS", f"{rolling_fps:.1f}")

            st.caption(
                f"State: counts={counts} waiting={[int(round(x)) for x in env.waiting_time_sec]} | "
                f"epsilon={agent.config.epsilon:.3f} | emergency={LANES[emergency_lane] if emergency_lane is not None else 'None'}"
            )

        hist = pd.DataFrame(st.session_state.history)
        if not hist.empty:
            with charts:
                fig_r = px.line(hist, x="time", y="reward", title="Reward Over Time", markers=True)
                fig_r.update_layout(height=260)
                st.plotly_chart(fig_r, use_container_width=True)

                fig_c = px.line(hist, x="time", y=["N", "S", "E", "W"], title="Vehicles per Lane", markers=True)
                fig_c.update_layout(height=320)
                st.plotly_chart(fig_c, use_container_width=True)

            table_placeholder.dataframe(hist.tail(12), use_container_width=True)

    for cap in caps.values():
        cap.release()

    # Persist model after a run.
    try:
        agent.save(model_path)
    except Exception:
        LOGGER.exception("Failed saving agent")

    st.session_state.running = False


_initialize_state()

st.title("Smart Traffic Management System")
st.markdown("PRO RL upgrade: learns signal control using Q-learning + YOLOv8 counts.")

st.info(
    "Streamlit Cloud note: server-side webcams (cv2.VideoCapture(0)) usually won't work. "
    "Also, MP4 decoding can fail if codecs aren't available. If an uploaded MP4 doesn't play, try AVI/MJPEG, "
    "or deploy on Render/Docker for full video support.",
    icon=":information_source:",
)

st.markdown(
    """
    <style>
    .stMetric {
        background: #0f172a;
        padding: 12px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Control Panel")
    training_mode = st.toggle("Training mode", value=True)
    frame_skip = st.slider("Process every Nth frame", min_value=1, max_value=6, value=2)
    model_path = st.text_input("RL model path", value=str(BASE_DIR / "models" / "q_table.pkl"))

    st.divider()
    sources = _lane_sources_ui()

    st.divider()
    run_clicked = st.button("Start RL Control", type="primary")
    save_clicked = st.button("Save model now")
    reset_clicked = st.button("Reset env + history")

    st.caption("Debug logs print in terminal.")

st.subheader("System Features")
col_a, col_b, col_c = st.columns(3)
col_a.success("YOLOv8 vehicle detection")
col_b.info("Q-learning signal control")
col_c.error("Emergency override + yellow phase")

if reset_clicked:
    st.session_state.history = []
    st.session_state.step_counter = 0
    st.session_state.env = IntersectionEnv(step_duration_sec=1.0, yellow_duration_sec=3.0)
    st.session_state.env.reset()
    st.success("Environment and history reset.")

if save_clicked and st.session_state.agent is not None:
    st.session_state.agent.save(model_path)
    st.success("Model saved.")

if run_clicked:
    # Validate all 4 sources exist.
    missing = [lane for lane, src in sources.items() if src is None]
    if missing:
        st.error(f"Missing input for: {', '.join(missing)}")
        st.stop()

    st.session_state.running = True
    _run_rl_pipeline(
        sources=sources,
        training_mode=training_mode,
        model_path=model_path,
        frame_skip=frame_skip,
    )
else:
    st.session_state.running = False
    st.write("Click **Start RL Control** to start training/inference.")
