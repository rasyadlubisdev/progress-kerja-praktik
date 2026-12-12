"""
e-KYC Face Recognition API — Falcon REST Backend
Endpoints:
  POST /register  — Register a new user with name + one or more face images
  POST /login     — Identify a user from one or more face images
  GET  /users     — List all registered users
  GET  /health    — Health / readiness check

Storage layout (relative to this file):
  registered_faces/
    {uuid}/
      metadata.json
      images/
        img_0000.jpg
        img_0001.jpg
        ...

DeepFace model : Facenet512 (higher accuracy than Facenet)
Anti-spoofing  : enabled on every face extraction
"""

import json
import logging
import os
import shutil
import tempfile
import threading
import uuid as uuid_module

import cv2
import falcon
import glob
import numpy as np
from datetime import datetime
from deepface import DeepFace

# ─── Config ──────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTERED_DIR = os.path.join(BASE_DIR, "registered_faces")
MODEL_NAME = "Facenet512"

# Cosine distance threshold; Facenet512 default is ~0.30, relax to 0.40 for
# real-world variation across a few captured frames.
COSINE_THRESHOLD = 0.40

# A user is considered "matched" when at least this fraction of
# (test_image × ref_image) pairs are verified.
MIN_MATCH_RATIO = 0.40

# Maximum face images kept per user (prevents unbounded storage)
MAX_IMAGES_PER_USER = 20

os.makedirs(REGISTERED_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ekyc")

# ─── Model pre-load (happens once at startup) ─────────────────────────────────

logger.info("Pre-loading DeepFace model: %s …", MODEL_NAME)
try:
    DeepFace.build_model(model_name=MODEL_NAME)
    logger.info("Model %s ready.", MODEL_NAME)
except Exception as _e:
    logger.error("Failed to pre-load model: %s", _e)

# ─── Helpers ──────────────────────────────────────────────────────────────────

_tmp_lock = threading.Lock()


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode raw bytes → BGR OpenCV image. Returns None on failure."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def save_temp(img: np.ndarray, prefix: str = "ekyc_") -> str:
    """Write image to a named temp file and return its path."""
    with _tmp_lock:
        fd, path = tempfile.mkstemp(suffix=".jpg", prefix=prefix)
        os.close(fd)
    cv2.imwrite(path, img)
    return path


def check_face(img_path: str, enforce: bool = True) -> dict:
    """
    Run face detection + anti-spoofing on *img_path*.

    Returns:
        has_face : bool
        is_real  : bool  (False if spoof or no face)
        faces    : list  (raw DeepFace output)
        error    : str | None
    """
    try:
        faces = DeepFace.extract_faces(
            img_path=img_path,
            enforce_detection=enforce,
            anti_spoofing=True,
        )
        if not faces:
            return {"has_face": False, "is_real": False, "faces": [], "error": None}
        is_real = all(f.get("is_real", False) for f in faces)
        return {"has_face": True, "is_real": is_real, "faces": faces, "error": None}
    except Exception as exc:
        return {"has_face": False, "is_real": False, "faces": [], "error": str(exc)}


def load_metadata(user_dir: str) -> dict | None:
    path = os.path.join(user_dir, "metadata.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def all_user_dirs() -> list[str]:
    return [
        d
        for d in glob.glob(os.path.join(REGISTERED_DIR, "*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "metadata.json"))
    ]


# ─── CORS middleware ──────────────────────────────────────────────────────────


class CORSMiddleware:
    _METHODS = "GET, POST, OPTIONS"
    _HEADERS = "Content-Type"

    def process_response(self, req, resp, resource, req_succeeded):
        resp.set_header("Access-Control-Allow-Origin", "*")
        resp.set_header("Access-Control-Allow-Methods", self._METHODS)
        resp.set_header("Access-Control-Allow-Headers", self._HEADERS)


# ─── /health ──────────────────────────────────────────────────────────────────


class HealthResource:
    def on_get(self, req, resp):
        resp.media = {"status": "ok", "model": MODEL_NAME}


# ─── /users ───────────────────────────────────────────────────────────────────


class UsersResource:
    def on_get(self, req, resp):
        users = []
        for d in all_user_dirs():
            meta = load_metadata(d)
            if meta:
                users.append(
                    {
                        "uuid": meta["uuid"],
                        "name": meta["name"],
                        "registered_at": meta["registered_at"],
                        "image_count": meta["image_count"],
                    }
                )
        resp.media = {"users": users, "count": len(users)}


# ─── /register ────────────────────────────────────────────────────────────────


class RegisterResource:
    def on_options(self, req, resp):
        resp.status = falcon.HTTP_200

    def on_post(self, req, resp):
        ct = req.content_type or ""
        if "multipart/form-data" not in ct:
            raise falcon.HTTPBadRequest(
                title="Invalid Content-Type",
                description="Expected multipart/form-data",
            )

        name = None
        raw_images: list[bytes] = []

        form = req.get_media()
        for part in form:
            if part.name == "name":
                name = part.text
            elif part.name == "images":
                raw_images.append(part.data)

        if not name or not name.strip():
            raise falcon.HTTPBadRequest(
                title="Missing name", description="Full name is required."
            )
        if not raw_images:
            raise falcon.HTTPBadRequest(
                title="Missing images", description="At least one image is required."
            )

        name = name.strip()
        user_uuid = str(uuid_module.uuid4())
        user_dir = os.path.join(REGISTERED_DIR, user_uuid)
        images_dir = os.path.join(user_dir, "images")
        os.makedirs(images_dir, exist_ok=True)

        valid_count = 0
        spoof_count = 0
        no_face_count = 0
        error_details: list[str] = []

        for idx, raw in enumerate(raw_images[:MAX_IMAGES_PER_USER]):
            img = decode_image(raw)
            if img is None:
                error_details.append(f"image[{idx}]: cannot decode")
                continue

            tmp = save_temp(img, prefix=f"reg_{idx}_")
            try:
                result = check_face(tmp, enforce=True)

                if not result["has_face"]:
                    no_face_count += 1
                    error_details.append(
                        f"image[{idx}]: no face detected"
                        + (f" ({result['error']})" if result["error"] else "")
                    )
                    continue

                if not result["is_real"]:
                    spoof_count += 1
                    error_details.append(f"image[{idx}]: spoof detected — rejected")
                    continue

                dest = os.path.join(images_dir, f"img_{valid_count:04d}.jpg")
                cv2.imwrite(dest, img)
                valid_count += 1
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)

        if valid_count == 0:
            shutil.rmtree(user_dir, ignore_errors=True)
            raise falcon.HTTPUnprocessableEntity(
                title="No valid faces",
                description=(
                    f"Could not find any real faces. "
                    f"Spoof: {spoof_count}, no-face: {no_face_count}. "
                    f"Details: {'; '.join(error_details)}"
                ),
            )

        metadata = {
            "uuid": user_uuid,
            "name": name,
            "registered_at": datetime.now().isoformat(),
            "image_count": valid_count,
        }
        with open(os.path.join(user_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=4)

        logger.info("Registered '%s' (%s) — %d image(s)", name, user_uuid, valid_count)

        resp.status = falcon.HTTP_201
        resp.media = {
            "success": True,
            "uuid": user_uuid,
            "name": name,
            "images_accepted": valid_count,
            "images_rejected": len(raw_images) - valid_count,
            "details": {
                "spoof_detected": spoof_count,
                "no_face": no_face_count,
                "errors": error_details[:10],
            },
        }


# ─── /login ───────────────────────────────────────────────────────────────────


class LoginResource:
    """
    NOTE: Despite the HTTP verb requested in the spec, file uploads require a
    request body — so this uses POST, not GET.
    """

    def on_options(self, req, resp):
        resp.status = falcon.HTTP_200

    def on_post(self, req, resp):
        ct = req.content_type or ""
        if "multipart/form-data" not in ct:
            raise falcon.HTTPBadRequest(
                title="Invalid Content-Type",
                description="Expected multipart/form-data",
            )

        raw_images: list[bytes] = []

        form = req.get_media()
        for part in form:
            if part.name == "images":
                raw_images.append(part.data)

        if not raw_images:
            raise falcon.HTTPBadRequest(
                title="Missing images", description="At least one image is required."
            )

        registered = all_user_dirs()
        if not registered:
            raise falcon.HTTPNotFound(
                title="No users", description="No registered users found."
            )

        # ── decode & validate test images ────────────────────────────────────
        tmp_dir = tempfile.mkdtemp(prefix="ekyc_login_")
        test_paths: list[str] = []
        spoof_detected = False
        antispoof_log: list[dict] = []

        try:
            for idx, raw in enumerate(raw_images):
                img = decode_image(raw)
                if img is None:
                    continue

                path = os.path.join(tmp_dir, f"test_{idx:04d}.jpg")
                cv2.imwrite(path, img)

                check = check_face(path, enforce=False)
                antispoof_log.append(
                    {
                        "index": idx,
                        "has_face": check["has_face"],
                        "is_real": check["is_real"],
                    }
                )

                if check["has_face"]:
                    if not check["is_real"]:
                        spoof_detected = True
                    test_paths.append(path)

            if spoof_detected:
                resp.media = {
                    "success": False,
                    "verified": False,
                    "reason": "Spoof face detected in submitted images.",
                    "anti_spoofing": antispoof_log,
                }
                return

            if not test_paths:
                resp.media = {
                    "success": False,
                    "verified": False,
                    "reason": "No valid face detected in submitted images.",
                    "anti_spoofing": antispoof_log,
                }
                return

            # ── compare against every registered user ────────────────────────
            scores: list[dict] = []

            for user_dir in registered:
                meta = load_metadata(user_dir)
                if not meta:
                    continue

                ref_images = sorted(
                    glob.glob(os.path.join(user_dir, "images", "*.jpg"))
                )
                if not ref_images:
                    continue

                match_count = 0
                total_dist = 0.0
                comparisons = 0

                for test_path in test_paths:
                    for ref_path in ref_images:
                        try:
                            res = DeepFace.verify(
                                img1_path=ref_path,
                                img2_path=test_path,
                                model_name=MODEL_NAME,
                                enforce_detection=False,
                                distance_metric="cosine",
                            )
                            comparisons += 1
                            total_dist += res["distance"]
                            if res["verified"]:
                                match_count += 1
                        except Exception as exc:
                            logger.debug("Verify error: %s", exc)

                if comparisons > 0:
                    scores.append(
                        {
                            "uuid": meta["uuid"],
                            "name": meta["name"],
                            "match_ratio": match_count / comparisons,
                            "avg_distance": total_dist / comparisons,
                            "match_count": match_count,
                            "comparisons": comparisons,
                        }
                    )

            if not scores:
                resp.media = {
                    "success": False,
                    "verified": False,
                    "reason": "Comparison failed for all registered users.",
                    "anti_spoofing": antispoof_log,
                }
                return

            # Best = highest match ratio, then lowest distance as tiebreak
            scores.sort(key=lambda s: (-s["match_ratio"], s["avg_distance"]))
            best = scores[0]

            if best["match_ratio"] >= MIN_MATCH_RATIO:
                logger.info(
                    "Login success: '%s' (%s) ratio=%.2f dist=%.4f",
                    best["name"],
                    best["uuid"],
                    best["match_ratio"],
                    best["avg_distance"],
                )
                resp.media = {
                    "success": True,
                    "verified": True,
                    "uuid": best["uuid"],
                    "name": best["name"],
                    "confidence": {
                        "match_ratio": round(best["match_ratio"], 4),
                        "avg_distance": round(best["avg_distance"], 4),
                    },
                    "anti_spoofing": antispoof_log,
                }
            else:
                logger.info(
                    "Login failed: best ratio=%.2f below threshold %.2f",
                    best["match_ratio"],
                    MIN_MATCH_RATIO,
                )
                resp.media = {
                    "success": False,
                    "verified": False,
                    "reason": (
                        f"Face not recognized. "
                        f"Best match ratio: {best['match_ratio']:.1%} "
                        f"(threshold: {MIN_MATCH_RATIO:.1%})"
                    ),
                    "anti_spoofing": antispoof_log,
                }

        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ─── App wiring ───────────────────────────────────────────────────────────────

app = falcon.App(middleware=[CORSMiddleware()])
app.add_route("/health", HealthResource())
app.add_route("/users", UsersResource())
app.add_route("/register", RegisterResource())
app.add_route("/login", LoginResource())

# ─── Dev server ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from wsgiref import simple_server

    port = int(os.environ.get("PORT", 8000))
    logger.info("eKYC API listening on http://0.0.0.0:%d", port)
    logger.info("Registered faces: %s", REGISTERED_DIR)
    httpd = simple_server.make_server("0.0.0.0", port, app)
    httpd.serve_forever()
