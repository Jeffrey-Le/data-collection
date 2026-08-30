#!/usr/bin/env python3
"""Side-by-side MediaPipe vs WiLoR hand-pose comparison.

Run from the data-collection repository root. Both models receive the same
camera frame. The viewer shows:

    MediaPipe overlay       WiLoR overlay
    MP -> UmeTrack mesh     WiLoR -> UmeTrack mesh

Raw 20-DOF angles are used for all metrics. Smoothing is display-only.
"""

from __future__ import annotations

import csv
import inspect
import os
import sys
import time
import traceback
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

import emg2pose.visualization as visualization
from kinematics import landmark2angle
from recorder.wilor_backend import WiLoRInference


FINGER_SLICES = {
    "thumb": slice(0, 4),
    "index": slice(4, 8),
    "middle": slice(8, 12),
    "ring": slice(12, 16),
    "pinky": slice(16, 20),
}


def angular_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest signed angular difference, elementwise, in radians."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def set_image(label: QtWidgets.QLabel, bgr: np.ndarray) -> None:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w, channels = rgb.shape
    image = QtGui.QImage(
        rgb.data,
        w,
        h,
        channels * w,
        QtGui.QImage.Format_RGB888,
    ).copy()
    label.setPixmap(
        QtGui.QPixmap.fromImage(image).scaled(
            label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
    )


class WiLoRWorker(QtCore.QObject):
    ready = QtCore.pyqtSignal(str)
    result = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, root: Path, confidence: float, rescale: float, allow_cpu: bool):
        super().__init__()
        self.root = root
        self.confidence = confidence
        self.rescale = rescale
        self.allow_cpu = allow_cpu
        self.backend: Optional[WiLoRInference] = None

    @QtCore.pyqtSlot()
    def initialize(self) -> None:
        try:
            self.backend = WiLoRInference(
                self.root,
                confidence=self.confidence,
                rescale_factor=self.rescale,
                allow_cpu=self.allow_cpu,
            )
            self.ready.emit(str(self.backend.device))
        except Exception:
            self.failed.emit(traceback.format_exc())

    @QtCore.pyqtSlot(object)
    def infer(self, payload: Dict[str, Any]) -> None:
        try:
            if self.backend is None:
                raise RuntimeError("WiLoR inference requested before initialization")
            result = self.backend.predict(
                payload["frame"],
                preferred_side=payload["preferred_side"],
                capture_t_ns=payload["capture_t_ns"],
            )
            self.result.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ComparisonWindow(QtWidgets.QWidget):
    request_wilor = QtCore.pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MediaPipe vs WiLoR — Same-frame comparison")
        self.resize(1320, 940)

        self.camera_index = int(os.environ.get("CAMERA_INDEX", "4"))
        self.capture_fps = float(os.environ.get("CAMERA_FPS", "30"))
        self.timer_fps = float(os.environ.get("COMPARE_TIMER_FPS", "30"))
        self.frame_width = int(os.environ.get("CAMERA_WIDTH", "640"))
        self.frame_height = int(os.environ.get("CAMERA_HEIGHT", "480"))
        self.pending_limit = int(os.environ.get("COMPARE_PENDING", "30"))

        self.cap = self._open_camera()
        self.mp_hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            min_detection_confidence=float(os.environ.get("MP_DET_CONF", "0.55")),
            min_tracking_confidence=float(os.environ.get("MP_TRACK_CONF", "0.55")),
            max_num_hands=1,
            model_complexity=int(os.environ.get("MP_COMPLEXITY", "1")),
        )
        self.mp_drawer = mp.solutions.drawing_utils

        # Display-only smoothers. Metrics and CSV logging always use raw angles.
        self.mp_display_smoother = landmark2angle.RobustAngleSmoother(
            alpha=float(os.environ.get("MP_DISPLAY_ALPHA", "0.45")),
            max_jump=float(os.environ.get("MP_DISPLAY_MAX_JUMP", "0.25")),
        )
        self.wilor_display_smoother = landmark2angle.RobustAngleSmoother(
            alpha=float(os.environ.get("WILOR_DISPLAY_ALPHA", "0.35")),
            max_jump=float(os.environ.get("WILOR_DISPLAY_MAX_JUMP", "0.35")),
        )

        right_profile = visualization.load_default_hand_model()
        self.mesh_profiles = {
            "right": right_profile,
            "left": visualization.mirror_profile(right_profile),
        }
        self.mesh_faces = {
            side: np.ascontiguousarray(
                to_numpy(profile.mesh_triangles), dtype=np.int32
            )
            for side, profile in self.mesh_profiles.items()
        }

        self.pending: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        self.wilor_ready = False
        self.wilor_busy = False
        self.wilor_device = "loading"
        self.wilor_error = ""

        self.mp_detect_hist = deque(maxlen=150)
        self.wilor_detect_hist = deque(maxlen=150)
        self.mp_latency_hist = deque(maxlen=150)
        self.wilor_latency_hist = deque(maxlen=150)
        self.e2e_latency_hist = deque(maxlen=150)
        self.mae_hist = deque(maxlen=150)
        self.result_wall_times = deque(maxlen=60)
        self.last_finger_mae: Dict[str, float] = {}
        self.matched_count = 0

        self.rest_active = False
        self.rest_deadline = 0.0
        self.rest_mp: list[np.ndarray] = []
        self.rest_wilor: list[np.ndarray] = []
        self.rest_result = "Not measured"

        self.logging_active = False
        self.log_rows: list[Dict[str, Any]] = []
        self.last_log_path = ""

        self._build_ui()
        self._start_wilor()

        self.camera_timer = QtCore.QTimer(self)
        self.camera_timer.timeout.connect(self.on_frame)
        self.camera_timer.start(max(1, int(round(1000.0 / self.timer_fps))))

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _open_camera(self):
        if sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        elif sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        elif sys.platform.startswith("win"):
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY

        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        fourcc = os.environ.get("CAMERA_FOURCC", "YUYV")
        if len(fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.capture_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(
                f"Camera {self.camera_index} opened but returned no frame. "
                "Verify that the RealSense is connected over USB 3.x."
            )
        print(
            f"[VISION] Camera {self.camera_index}: "
            f"{frame.shape[1]}x{frame.shape[0]}"
        )
        return cap

    def _start_wilor(self) -> None:
        default_root = Path(__file__).resolve().parent.parent / "WiLoR"
        root = Path(os.environ.get("WILOR_ROOT", str(default_root))).expanduser().resolve()
        confidence = float(os.environ.get("WILOR_CONF", "0.30"))
        rescale = float(os.environ.get("WILOR_RESCALE", "2.0"))
        allow_cpu = os.environ.get("WILOR_ALLOW_CPU", "0") == "1"

        self.wilor_thread = QtCore.QThread(self)
        self.wilor_worker = WiLoRWorker(root, confidence, rescale, allow_cpu)
        self.wilor_worker.moveToThread(self.wilor_thread)
        self.wilor_thread.started.connect(self.wilor_worker.initialize)
        self.request_wilor.connect(self.wilor_worker.infer)
        self.wilor_worker.ready.connect(self._on_wilor_ready)
        self.wilor_worker.result.connect(self._on_wilor_result)
        self.wilor_worker.failed.connect(self._on_wilor_failed)
        self.wilor_thread.start()

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Label side:"))
        self.side_combo = QtWidgets.QComboBox()
        self.side_combo.addItems(["left", "right"])
        self.side_combo.currentTextChanged.connect(self._reset_filters)
        controls.addWidget(self.side_combo)

        self.rest_button = QtWidgets.QPushButton("Measure 5 s rest stability")
        self.rest_button.clicked.connect(self._start_rest_measurement)
        controls.addWidget(self.rest_button)

        self.log_button = QtWidgets.QPushButton("Start CSV log")
        self.log_button.clicked.connect(self._toggle_logging)
        controls.addWidget(self.log_button)

        controls.addStretch(1)
        self.status_label = QtWidgets.QLabel("WiLoR loading...")
        controls.addWidget(self.status_label)
        outer.addLayout(controls)

        grid = QtWidgets.QGridLayout()
        self.mp_camera = self._panel("MediaPipe — same captured frame")
        self.wilor_camera = self._panel("WiLoR — same captured frame")
        self.mp_mesh = self._panel("MediaPipe angles → UmeTrack mesh")
        self.wilor_mesh = self._panel("WiLoR angles → UmeTrack mesh")
        grid.addWidget(self.mp_camera[0], 0, 0)
        grid.addWidget(self.wilor_camera[0], 0, 1)
        grid.addWidget(self.mp_mesh[0], 1, 0)
        grid.addWidget(self.wilor_mesh[0], 1, 1)
        outer.addLayout(grid, 1)

        self.metrics_label = QtWidgets.QLabel()
        self.metrics_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.metrics_label.setStyleSheet(
            "font-family: monospace; padding: 8px; background: #111; color: #ddd;"
        )
        self.metrics_label.setMinimumHeight(150)
        outer.addWidget(self.metrics_label)
        self._update_metrics()

    @staticmethod
    def _panel(title: str):
        box = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout(box)
        label = QtWidgets.QLabel("Waiting...")
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setMinimumSize(480, 300)
        label.setStyleSheet("background: #111; color: #bbb;")
        layout.addWidget(label)
        return box, label

    # ------------------------------------------------------------------
    # MediaPipe
    # ------------------------------------------------------------------

    def _selected_side(self) -> str:
        return self.side_combo.currentText().strip().lower()

    def _compute_mp_angles(self, results, width: int, height: int):
        if not results.multi_hand_landmarks:
            return None

        if results.multi_hand_world_landmarks:
            landmarks = results.multi_hand_world_landmarks[0].landmark
            points = np.asarray(
                [[p.x, p.y, p.z] for p in landmarks], dtype=np.float64
            )
        else:
            landmarks = results.multi_hand_landmarks[0].landmark
            points = np.asarray(
                [[p.x, p.y, p.z] for p in landmarks], dtype=np.float64
            )
            points[:, 1] *= height / max(width, 1)

        if hasattr(landmark2angle, "normalize_hand_landmarks"):
            points = landmark2angle.normalize_hand_landmarks(points)

        kwargs: Dict[str, Any] = {"smoother": None}
        try:
            parameters = inspect.signature(
                landmark2angle.compute_hand_angles
            ).parameters
            if "is_right_hand" in parameters:
                kwargs["is_right_hand"] = self._selected_side() == "right"
        except (TypeError, ValueError):
            pass

        angles = landmark2angle.compute_hand_angles(points, **kwargs)
        angles = np.asarray(angles, dtype=np.float32)
        if angles.shape != (20,) or not np.isfinite(angles).all():
            raise ValueError(f"Invalid MediaPipe angle output: {angles.shape}")
        return angles

    # ------------------------------------------------------------------
    # Frame synchronization
    # ------------------------------------------------------------------

    @QtCore.pyqtSlot()
    def on_frame(self) -> None:
        ok, raw_frame = self.cap.read()
        if not ok or raw_frame is None:
            self.status_label.setText("Camera frame read failed")
            return

        # Do not queue stale WiLoR jobs. Every submitted WiLoR frame gets exactly
        # one MediaPipe result from the same image and capture timestamp.
        if not self.wilor_ready or self.wilor_busy:
            return

        capture_t_ns = time.perf_counter_ns()
        display_frame = cv2.flip(raw_frame, 1)
        mp_overlay = display_frame.copy()
        h, w = display_frame.shape[:2]

        start = time.perf_counter()
        results = self.mp_hands.process(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
        mp_latency_ms = (time.perf_counter() - start) * 1000.0

        mp_angles = None
        mp_error = ""
        try:
            mp_angles = self._compute_mp_angles(results, w, h)
        except Exception as exc:
            mp_error = str(exc)

        if results.multi_hand_landmarks:
            self.mp_drawer.draw_landmarks(
                mp_overlay,
                results.multi_hand_landmarks[0],
                mp.solutions.hands.HAND_CONNECTIONS,
            )

        mp_status = (
            f"MP detected | {mp_latency_ms:.1f} ms"
            if mp_angles is not None
            else f"MP no valid pose | {mp_latency_ms:.1f} ms"
        )
        if mp_error:
            mp_status += f" | {mp_error[:70]}"
        cv2.putText(
            mp_overlay,
            mp_status,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if mp_angles is not None else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        self.pending[capture_t_ns] = {
            "base": display_frame,
            "mp_overlay": mp_overlay,
            "mp_angles": mp_angles,
            "mp_latency_ms": mp_latency_ms,
        }
        while len(self.pending) > self.pending_limit:
            self.pending.popitem(last=False)

        self.wilor_busy = True
        self.request_wilor.emit(
            {
                "frame": raw_frame.copy(),
                "preferred_side": self._selected_side(),
                "capture_t_ns": int(capture_t_ns),
            }
        )

    @QtCore.pyqtSlot(str)
    def _on_wilor_ready(self, device: str) -> None:
        self.wilor_ready = True
        self.wilor_busy = False
        self.wilor_device = device
        self.wilor_error = ""
        self.status_label.setText(f"WiLoR ready on {device}")
        print(f"[WiLoR] Ready on {device}")

    @QtCore.pyqtSlot(str)
    def _on_wilor_failed(self, details: str) -> None:
        self.wilor_busy = False
        self.wilor_ready = False
        self.wilor_error = details.strip().splitlines()[-1] if details.strip() else "Unknown error"
        Path("wilor_compare_error.log").write_text(details)
        self.status_label.setText(f"WiLoR error: {self.wilor_error}")
        print("[WiLoR] ERROR\n" + details)

    @QtCore.pyqtSlot(object)
    def _on_wilor_result(self, result: Dict[str, Any]) -> None:
        self.wilor_busy = False
        capture_t_ns = int(result.get("capture_t_ns", -1))
        record = self.pending.pop(capture_t_ns, None)
        if record is None:
            return

        mp_angles = record["mp_angles"]
        wilor_angles = None
        if result.get("detected", False):
            candidate = np.asarray(result.get("angles20"), dtype=np.float32)
            if candidate.shape == (20,) and np.isfinite(candidate).all():
                wilor_angles = candidate

        wilor_overlay = record["base"].copy()
        self._draw_wilor_overlay(wilor_overlay, result)
        wilor_latency_ms = float(result.get("inference_ms", np.nan))
        e2e_latency_ms = (time.perf_counter_ns() - capture_t_ns) / 1e6
        wilor_status = (
            f"WiLoR detected | infer={wilor_latency_ms:.1f} ms | e2e={e2e_latency_ms:.1f} ms"
            if wilor_angles is not None
            else f"WiLoR no valid pose | e2e={e2e_latency_ms:.1f} ms"
        )
        cv2.putText(
            wilor_overlay,
            wilor_status,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if wilor_angles is not None else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # Update both camera panels together, using the exact same frame.
        set_image(self.mp_camera[1], record["mp_overlay"])
        set_image(self.wilor_camera[1], wilor_overlay)

        if mp_angles is not None:
            mp_display = np.asarray(self.mp_display_smoother(mp_angles), dtype=np.float32)
            mp_mesh = self._render_mesh(mp_display, self._selected_side(), "MP -> UmeTrack", (235, 190, 90))
            set_image(self.mp_mesh[1], mp_mesh)
        else:
            self.mp_mesh[1].setText("No valid MediaPipe pose")

        if wilor_angles is not None:
            wi_display = np.asarray(self.wilor_display_smoother(wilor_angles), dtype=np.float32)
            wi_mesh = self._render_mesh(wi_display, self._selected_side(), "WiLoR -> UmeTrack", (193, 182, 255))
            set_image(self.wilor_mesh[1], wi_mesh)
        else:
            self.wilor_mesh[1].setText("No valid WiLoR pose")

        mp_detected = mp_angles is not None
        wi_detected = wilor_angles is not None
        self.mp_detect_hist.append(mp_detected)
        self.wilor_detect_hist.append(wi_detected)
        self.mp_latency_hist.append(float(record["mp_latency_ms"]))
        if np.isfinite(wilor_latency_ms):
            self.wilor_latency_hist.append(wilor_latency_ms)
        self.e2e_latency_hist.append(e2e_latency_ms)
        self.result_wall_times.append(time.perf_counter())

        pair_mae_deg = np.nan
        if mp_detected and wi_detected:
            diff_deg = np.degrees(np.abs(angular_difference(mp_angles, wilor_angles)))
            pair_mae_deg = float(np.mean(diff_deg))
            self.mae_hist.append(pair_mae_deg)
            self.last_finger_mae = {
                finger: float(np.mean(diff_deg[indexes]))
                for finger, indexes in FINGER_SLICES.items()
            }
            self.matched_count += 1

        self._collect_rest(mp_angles, wilor_angles)
        self._append_log(
            capture_t_ns=capture_t_ns,
            mp_angles=mp_angles,
            wilor_angles=wilor_angles,
            mp_latency_ms=float(record["mp_latency_ms"]),
            wilor_latency_ms=wilor_latency_ms,
            e2e_latency_ms=e2e_latency_ms,
            pair_mae_deg=pair_mae_deg,
        )
        self._update_metrics()

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_wilor_overlay(frame: np.ndarray, result: Dict[str, Any]) -> None:
        if not result.get("detected", False):
            return
        height, width = frame.shape[:2]

        bbox = np.asarray(result.get("bbox", []), dtype=np.float32)
        if bbox.shape == (4,):
            x1, y1, x2, y2 = bbox
            p1 = (int(width - 1 - x2), int(y1))
            p2 = (int(width - 1 - x1), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)

        points = np.asarray(result.get("keypoints2d", []), dtype=np.float32)
        if points.shape != (21, 2):
            return
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        mirrored = points.copy()
        mirrored[:, 0] = width - 1 - mirrored[:, 0]
        for a, b in connections:
            pa = tuple(np.round(mirrored[a]).astype(int))
            pb = tuple(np.round(mirrored[b]).astype(int))
            cv2.line(frame, pa, pb, (255, 190, 0), 2, cv2.LINE_AA)
        for point in mirrored:
            cv2.circle(
                frame,
                tuple(np.round(point).astype(int)),
                3,
                (0, 255, 255),
                -1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _view_rotation(elevation_deg=24.0, azimuth_deg=42.0, roll_deg=0.0):
        ex, az, rl = np.deg2rad([elevation_deg, azimuth_deg, roll_deg])
        cx, sx = np.cos(ex), np.sin(ex)
        cz, sz = np.cos(az), np.sin(az)
        cy, sy = np.cos(rl), np.sin(rl)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        return rz @ rx @ ry

    def _render_mesh(
        self,
        angles: np.ndarray,
        side: str,
        title: str,
        base_color_bgr,
    ) -> np.ndarray:
        width, height = 640, 400
        image = np.full((height, width, 3), 17, dtype=np.uint8)
        profile = self.mesh_profiles[side]
        faces = self.mesh_faces[side]
        vertices = np.ascontiguousarray(
            visualization.skin_vertices_np(profile, np.asarray(angles, dtype=np.float32)),
            dtype=np.float32,
        )

        centered = vertices - vertices.mean(axis=0, keepdims=True)
        rotated = centered @ self._view_rotation().T
        xy = rotated[:, :2]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        margin = 30.0
        scale = min(
            (width - 2 * margin) / float(span[0]),
            (height - 2 * margin) / float(span[1]),
        )
        projected = (xy - (lo + hi) / 2.0) * scale
        projected[:, 0] += width / 2.0
        projected[:, 1] = height / 2.0 - projected[:, 1]

        triangles_3d = rotated[faces]
        order = np.argsort(triangles_3d[:, :, 2].mean(axis=1))
        light = np.array([0.25, -0.35, 0.90], dtype=np.float32)
        light /= np.linalg.norm(light)
        base = np.asarray(base_color_bgr, dtype=np.float32)

        for index in order:
            triangle = triangles_3d[index]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            norm = float(np.linalg.norm(normal))
            if norm < 1e-9:
                continue
            normal /= norm
            intensity = 0.45 + 0.55 * abs(float(np.dot(normal, light)))
            color = tuple(int(x) for x in np.clip(base * intensity, 0, 255))
            polygon = np.round(projected[faces[index]]).astype(np.int32)
            cv2.fillConvexPoly(image, polygon, color, lineType=cv2.LINE_AA)

        for face in faces:
            polygon = np.round(projected[face]).astype(np.int32)
            cv2.polylines(image, [polygon], True, (80, 72, 102), 1, cv2.LINE_AA)

        cv2.putText(
            image,
            title,
            (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        return image

    # ------------------------------------------------------------------
    # Metrics and logging
    # ------------------------------------------------------------------

    def _start_rest_measurement(self) -> None:
        self.rest_mp.clear()
        self.rest_wilor.clear()
        self.rest_active = True
        self.rest_deadline = time.perf_counter() + 5.0
        self.rest_result = "Measuring — hold the hand still..."
        self.rest_button.setEnabled(False)
        self._update_metrics()

    def _collect_rest(
        self,
        mp_angles: Optional[np.ndarray],
        wilor_angles: Optional[np.ndarray],
    ) -> None:
        if not self.rest_active:
            return
        if mp_angles is not None:
            self.rest_mp.append(mp_angles.copy())
        if wilor_angles is not None:
            self.rest_wilor.append(wilor_angles.copy())

        if time.perf_counter() < self.rest_deadline:
            return

        self.rest_active = False
        self.rest_button.setEnabled(True)

        def stability(samples: list[np.ndarray]) -> float:
            if len(samples) < 3:
                return float("nan")
            values = np.unwrap(np.stack(samples, axis=0), axis=0)
            per_joint_std_deg = np.degrees(np.std(values, axis=0))
            return float(np.mean(per_joint_std_deg))

        mp_std = stability(self.rest_mp)
        wi_std = stability(self.rest_wilor)
        self.rest_result = (
            f"mean joint σ: MP={mp_std:.2f}°, WiLoR={wi_std:.2f}° "
            f"(samples {len(self.rest_mp)}/{len(self.rest_wilor)})"
        )

    def _toggle_logging(self) -> None:
        if not self.logging_active:
            self.log_rows.clear()
            self.logging_active = True
            self.log_button.setText("Stop & save CSV")
            self.last_log_path = ""
        else:
            self.logging_active = False
            self.log_button.setText("Start CSV log")
            self._save_log()
        self._update_metrics()

    def _append_log(
        self,
        capture_t_ns: int,
        mp_angles: Optional[np.ndarray],
        wilor_angles: Optional[np.ndarray],
        mp_latency_ms: float,
        wilor_latency_ms: float,
        e2e_latency_ms: float,
        pair_mae_deg: float,
    ) -> None:
        if not self.logging_active:
            return

        row: Dict[str, Any] = {
            "capture_t_ns": capture_t_ns,
            "side": self._selected_side(),
            "mp_detected": int(mp_angles is not None),
            "wilor_detected": int(wilor_angles is not None),
            "mp_latency_ms": mp_latency_ms,
            "wilor_inference_ms": wilor_latency_ms,
            "wilor_e2e_ms": e2e_latency_ms,
            "angle_mae_deg": pair_mae_deg,
        }
        for model, angles in (("mp", mp_angles), ("wilor", wilor_angles)):
            for index in range(20):
                row[f"{model}_angle_{index:02d}_rad"] = (
                    float(angles[index]) if angles is not None else ""
                )
        self.log_rows.append(row)

    def _save_log(self) -> None:
        if not self.log_rows:
            self.last_log_path = "No rows captured"
            return
        directory = Path("comparison_runs")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"mp_wilor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.log_rows)
        self.last_log_path = str(path.resolve())
        print(f"[LOG] Saved {len(self.log_rows)} rows to {self.last_log_path}")

    def _reset_filters(self) -> None:
        for smoother in (self.mp_display_smoother, self.wilor_display_smoother):
            if hasattr(smoother, "prev"):
                smoother.prev = None
        self.pending.clear()

    @staticmethod
    def _mean(values) -> float:
        return float(np.mean(values)) if values else float("nan")

    def _update_metrics(self) -> None:
        mp_coverage = 100.0 * self._mean(self.mp_detect_hist)
        wi_coverage = 100.0 * self._mean(self.wilor_detect_hist)
        mp_ms = self._mean(self.mp_latency_hist)
        wi_ms = self._mean(self.wilor_latency_hist)
        e2e_ms = self._mean(self.e2e_latency_hist)
        mae = self._mean(self.mae_hist)

        if len(self.result_wall_times) >= 2:
            elapsed = self.result_wall_times[-1] - self.result_wall_times[0]
            compare_hz = (len(self.result_wall_times) - 1) / max(elapsed, 1e-6)
        else:
            compare_hz = float("nan")

        finger_text = "  ".join(
            f"{name}={value:.1f}°"
            for name, value in self.last_finger_mae.items()
        ) or "n/a"
        log_text = (
            f"recording {len(self.log_rows)} rows"
            if self.logging_active
            else (self.last_log_path or "off")
        )
        metrics = (
            f"same-frame matched pairs: {self.matched_count}     comparison rate: {compare_hz:.2f} Hz\n"
            f"detection coverage (rolling): MP={mp_coverage:.1f}%   WiLoR={wi_coverage:.1f}%\n"
            f"latency mean: MP={mp_ms:.1f} ms   WiLoR inference={wi_ms:.1f} ms   WiLoR end-to-end={e2e_ms:.1f} ms\n"
            f"raw 20-DOF disagreement: mean MAE={mae:.2f}°   latest per finger: {finger_text}\n"
            f"5 s rest stability: {self.rest_result}\n"
            f"CSV log: {log_text}\n"
            "Interpretation: disagreement measures consistency, not ground-truth accuracy. "
            "Rest σ measures raw label stability; lower is better."
        )
        self.metrics_label.setText(metrics)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        try:
            if self.logging_active:
                self.logging_active = False
                self._save_log()
            self.camera_timer.stop()
            self.mp_hands.close()
            if self.cap is not None:
                self.cap.release()
            self.wilor_thread.requestInterruption()
            self.wilor_thread.quit()
            if not self.wilor_thread.wait(5000):
                self.wilor_thread.terminate()
                self.wilor_thread.wait()
        finally:
            super().closeEvent(event)


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    try:
        window = ComparisonWindow()
    except Exception:
        details = traceback.format_exc()
        print(details)
        QtWidgets.QMessageBox.critical(None, "Comparison startup failed", details)
        return 1
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
