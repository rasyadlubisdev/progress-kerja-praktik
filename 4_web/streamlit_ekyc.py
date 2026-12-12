"""
e-KYC Face Recognition - Streamlit Frontend

Env vars:
  API_URL - Falcon backend URL (default: http://localhost:8000)
  TESTING_MODE - enable file upload testing (default: true)

Run: streamlit run streamlit_ekyc.py
"""

import hashlib
import io
import os
import tempfile
import threading

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image

try:
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
TESTING_MODE = os.environ.get("TESTING_MODE", "true").lower() == "true"

RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
VIDEO_SAMPLE_FPS = 2
WEBCAM_FPS_ESTIMATE = 30
FRAME_SAMPLE_INTERVAL = max(1, WEBCAM_FPS_ESTIMATE // VIDEO_SAMPLE_FPS)


def _init_state():
    defaults = {
        "reg_photos": [],
        "reg_photo_hashes": set(),
        "reg_video_frames": [],
        "login_photos": [],
        "login_photo_hashes": set(),
        "login_video_frames": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def pil_to_bytes(img: Image.Image, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def bgr_to_bytes(frame: np.ndarray) -> bytes:
    _, buf = cv2.imencode(".jpg", frame)
    return buf.tobytes()


def extract_frames_from_video(video_bytes: bytes, target_fps: float = 1.0) -> list[np.ndarray]:
    """Extract frames from video at target fps."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    try:
        cap = cv2.VideoCapture(tmp_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        interval = max(1, int(src_fps / target_fps))
        frames: list[np.ndarray] = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval == 0:
                frames.append(frame)
            idx += 1
        cap.release()
    finally:
        os.remove(tmp_path)
    return frames


def add_photo_to_state(raw: bytes, prefix: str) -> bool:
    """Add photo to session state, deduplicate by MD5."""
    h = hashlib.md5(raw).hexdigest()
    hash_key = f"{prefix}_photo_hashes"
    list_key = f"{prefix}_photos"
    if h not in st.session_state[hash_key]:
        st.session_state[hash_key].add(h)
        st.session_state[list_key].append(raw)
        return True
    return False


def api_register(name: str, image_bytes_list: list[bytes]) -> dict:
    files = [("images", (f"img_{i}.jpg", b, "image/jpeg")) for i, b in enumerate(image_bytes_list)]
    data = {"name": name}
    try:
        r = requests.post(f"{API_URL}/register", data=data, files=files, timeout=120)
        return r.json()
    except requests.ConnectionError:
        return {"success": False, "error": f"Cannot reach API at {API_URL}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def api_login(image_bytes_list: list[bytes]) -> dict:
    files = [("images", (f"img_{i}.jpg", b, "image/jpeg")) for i, b in enumerate(image_bytes_list)]
    try:
        r = requests.post(f"{API_URL}/login", files=files, timeout=120)
        return r.json()
    except requests.ConnectionError:
        return {"success": False, "error": f"Cannot reach API at {API_URL}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def api_users() -> list[dict]:
    try:
        r = requests.get(f"{API_URL}/users", timeout=10)
        return r.json().get("users", [])
    except Exception:
        return []


if WEBRTC_AVAILABLE:

    class FrameCapture(VideoProcessorBase):
        """Capture BGR frames from webcam."""

        def __init__(self):
            self.recording = False
            self._frames: list[np.ndarray] = []
            self._lock = threading.Lock()
            self._count = 0

        def recv(self, frame: "av.VideoFrame") -> "av.VideoFrame":
            self._count += 1
            if self.recording and self._count % FRAME_SAMPLE_INTERVAL == 0:
                img = frame.to_ndarray(format="bgr24")
                with self._lock:
                    self._frames.append(img.copy())
            return frame

        def get_frames(self) -> list[np.ndarray]:
            with self._lock:
                return list(self._frames)

        def clear(self):
            with self._lock:
                self._frames.clear()
            self._count = 0


def _show_captured_thumbnails(raw_list: list[bytes], label: str = "Captured"):
    if not raw_list:
        return
    st.caption(f"{label}: {len(raw_list)} image(s)")
    cols = st.columns(min(len(raw_list), 6))
    for i, raw in enumerate(raw_list):
        img = Image.open(io.BytesIO(raw))
        cols[i % 6].image(img, use_container_width=True)


def _photo_capture_ui(prefix: str) -> list[bytes]:
    """Render live photo capture section."""
    st.markdown("**Capture multiple photos** - each added to the list below.")
    photo = st.camera_input("Camera", key=f"{prefix}_cam")
    if photo is not None:
        raw = photo.getvalue()
        added = add_photo_to_state(raw, prefix)
        if added:
            st.rerun()

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Clear All Photos", key=f"{prefix}_clear_photos"):
            st.session_state[f"{prefix}_photos"] = []
            st.session_state[f"{prefix}_photo_hashes"] = set()
            st.rerun()

    pool = st.session_state[f"{prefix}_photos"]
    _show_captured_thumbnails(pool, label="Photos")
    return pool


def _video_capture_ui(prefix: str) -> list[bytes]:
    """Render live video capture section via WebRTC."""
    if not WEBRTC_AVAILABLE:
        st.warning(
            "**streamlit-webrtc** tidak terinstall. "
            "Install dengan: `pip install streamlit-webrtc`"
        )
        return []

    ctx = webrtc_streamer(
        key=f"{prefix}_webrtc",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        video_processor_factory=FrameCapture,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    state_key = f"{prefix}_video_frames"

    if ctx.video_processor:
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Start Recording", key=f"{prefix}_rec_start"):
                ctx.video_processor.recording = True
                ctx.video_processor.clear()
                st.session_state[state_key] = []
        with col2:
            if st.button("Stop Recording", key=f"{prefix}_rec_stop"):
                ctx.video_processor.recording = False
                frames = ctx.video_processor.get_frames()
                st.session_state[state_key] = [bgr_to_bytes(f) for f in frames]
        with col3:
            live_count = len(ctx.video_processor.get_frames())
            st.metric("Frames", live_count)

    pool = st.session_state[state_key]
    if pool:
        _show_captured_thumbnails(pool, label="Video Frames")
        if st.button("Clear All Frames", key=f"{prefix}_clear_video"):
            st.session_state[state_key] = []
            if ctx.video_processor:
                ctx.video_processor.clear()
            st.rerun()
    return pool


def _upload_ui_testing(prefix: str) -> list[bytes]:
    """Render file-upload widgets (testing only)."""
    st.warning("Testing Mode - remove before production deployment.")
    pool: list[bytes] = []

    uploaded_images = st.file_uploader(
        "Upload Images (jpg/png)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"{prefix}_upload_img",
    )
    if uploaded_images:
        for f in uploaded_images:
            pool.append(f.read())

    uploaded_video = st.file_uploader(
        "Upload Video (mp4/mov/avi)",
        type=["mp4", "mov", "avi", "mkv"],
        key=f"{prefix}_upload_vid",
    )
    if uploaded_video:
        with st.spinner("Extracting frames from video..."):
            frames = extract_frames_from_video(uploaded_video.read(), target_fps=1.0)
        st.success(f"Extracted {len(frames)} frames.")
        pool.extend(bgr_to_bytes(f) for f in frames)

    if pool:
        _show_captured_thumbnails(pool, label="Uploads")

    return pool


def page_register():
    st.header("Register Face")

    name = st.text_input("Full Name", placeholder="Enter your full name")

    tabs = ["Live Photo", "Live Video"]
    if TESTING_MODE:
        tabs.append("Upload (Testing)")
    active_tabs = st.tabs(tabs)

    images: list[bytes] = []

    with active_tabs[0]:
        images = _photo_capture_ui("reg")

    with active_tabs[1]:
        video_frames = _video_capture_ui("reg")
        if video_frames:
            images = video_frames

    if TESTING_MODE and len(active_tabs) == 3:
        with active_tabs[2]:
            upload_pool = _upload_ui_testing("reg")
            if upload_pool:
                images = upload_pool

    st.divider()
    col_submit, col_info = st.columns([1, 3])
    with col_submit:
        submit = st.button("Register", use_container_width=True, type="primary")
    with col_info:
        st.caption(f"{len(images)} images ready to send.")

    if submit:
        if not name.strip():
            st.error("Enter full name first.")
            return
        if not images:
            st.error("Capture or upload at least 1 face image.")
            return

        with st.spinner("Processing registration..."):
            result = api_register(name.strip(), images)

        if result.get("success"):
            st.success(
                f"**{result['name']}** registered successfully!\n\n"
                f"- UUID: `{result['uuid']}`\n"
                f"- Accepted: **{result['images_accepted']}**\n"
                f"- Rejected: {result['images_rejected']}"
            )
            # Clear state after successful registration
            st.session_state["reg_photos"] = []
            st.session_state["reg_photo_hashes"] = set()
            st.session_state["reg_video_frames"] = []
        else:
            err = result.get("description") or result.get("error") or "Registration failed."
            st.error(f"{err}")
            if "details" in result:
                with st.expander("Error Details"):
                    st.json(result["details"])


def page_login():
    st.header("Login with Face")

    tabs = ["Live Photo", "Live Video"]
    if TESTING_MODE:
        tabs.append("Upload (Testing)")
    active_tabs = st.tabs(tabs)

    images: list[bytes] = []

    with active_tabs[0]:
        images = _photo_capture_ui("login")

    with active_tabs[1]:
        video_frames = _video_capture_ui("login")
        if video_frames:
            images = video_frames

    if TESTING_MODE and len(active_tabs) == 3:
        with active_tabs[2]:
            upload_pool = _upload_ui_testing("login")
            if upload_pool:
                images = upload_pool

    st.divider()
    col_submit, col_info = st.columns([1, 3])
    with col_submit:
        submit = st.button("Verify", use_container_width=True, type="primary")
    with col_info:
        st.caption(f"{len(images)} images ready to send.")

    if submit:
        if not images:
            st.error("Capture or upload at least 1 face image.")
            return

        with st.spinner("Verifying identity..."):
            result = api_login(images)

        if result.get("verified"):
            st.success(
                f"**Identity verified!**\n\n"
                f"- Name: **{result['name']}**\n"
                f"- UUID: `{result['uuid']}`\n"
                f"- Match ratio: {result['confidence']['match_ratio']:.1%}\n"
                f"- Avg distance: {result['confidence']['avg_distance']:.4f}"
            )
        elif result.get("success") is False and not result.get("error"):
            reason = result.get("reason", "Face not recognized.")
            st.error(f"{reason}")
        else:
            err = result.get("error") or result.get("description") or "Failed to contact API."
            st.error(f"{err}")

        antispoof = result.get("anti_spoofing", [])
        if antispoof:
            with st.expander("Anti-spoofing Details"):
                for item in antispoof:
                    icon = "OK" if item.get("is_real") else ("WARN" if item.get("has_face") else "CHECK")
                    st.write(
                        f"{icon} Image #{item['index']} - "
                        f"Face detected: {item['has_face']}, "
                        f"Real: {item.get('is_real', 'N/A')}"
                    )

        st.session_state["login_photos"] = []
        st.session_state["login_photo_hashes"] = set()
        st.session_state["login_video_frames"] = []


def page_users():
    st.header("Registered Users")
    users = api_users()
    if not users:
        st.info("No registered users yet.")
        return
    for u in users:
        with st.expander(f"**{u['name']}** - {u['registered_at'][:10]}"):
            st.write(f"- UUID: `{u['uuid']}`")
            st.write(f"- Images: {u['image_count']}")
            st.write(f"- Registered: {u['registered_at']}")


def main():
    st.set_page_config(
        page_title="e-KYC Face Recognition",
        page_icon="ID",
        layout="wide",
    )

    _init_state()

    with st.sidebar:
        st.title("e-KYC")
        st.caption("Face Recognition + Anti-Spoofing")
        st.divider()

        mode = st.radio(
            "Mode",
            ["Register", "Login", "Users"],
            index=0,
        )

        st.divider()
        st.caption(f"API: `{API_URL}`")

        if TESTING_MODE:
            st.caption("Testing Mode: ON")

        try:
            r = requests.get(f"{API_URL}/health", timeout=3)
            if r.ok:
                st.success("API online")
            else:
                st.warning("API error")
        except Exception:
            st.error("API unreachable")

        if not WEBRTC_AVAILABLE:
            st.warning(
                "Live video unavailable.\n\n"
                "Install: pip install streamlit-webrtc"
            )
    if mode == "Register":
        page_register()
    elif mode == "Login":
        page_login()
    else:
        page_users()


if __name__ == "__main__":
    main()
