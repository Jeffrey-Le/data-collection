#!/usr/bin/env python3
"""
Fair legacy-vs-local-frame WiLoR -> UmeTrack comparison.

Shows:
    Camera                    Native WiLoR MANO (smoothed)
    Legacy UmeTrack           Local-frame UmeTrack (smoothed)

Top-right metric uses the SAME normalized UmeTrack-vs-WiLoR geometric
objective used by compare_wilor_ik.py.

Run from the data-collection repo root:
    WILOR_ROOT=../WiLoR \
    WILOR_DEVICE=cuda \
    WILOR_IK_DEVICE=cuda \
    CAMERA_INDEX=4 \
    CAMERA_FOURCC=YUYV \
    WILOR_MANO_DISPLAY_ALPHA=0.45 \
    WILOR_UMETRACK_DISPLAY_ALPHA=0.45 \
    python compare_wilor_local_metric.py
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import emg2pose.visualization as visualization
from emg2pose.kinematics import (
    _batched_forward_kinematics,
    load_default_hand_model as load_fk_hand_model,
    apply_to_hand_model,
)
from recorder.wilor_backend import (
    WiLoRInference,
    _joints_to_umetrack_angles_legacy,
    joints_to_umetrack_angles_local_frame,
)


UME_IDX = torch.tensor(
    [0, 1, 2, 3, 4, 5,
     8, 9, 10,
     11, 12, 13,
     14, 15, 16,
     17, 18, 19],
    dtype=torch.long,
)

WILOR_IDX = torch.tensor(
    [4, 8, 12, 16, 20, 0,
     5, 6, 7,
     9, 10, 11,
     13, 14, 15,
     17, 18, 19],
    dtype=torch.long,
)

SELECTED_TIP_IDX = [0, 1, 2, 3, 4]


def profile_to_device(profile, device: torch.device):
    return apply_to_hand_model(
        profile,
        lambda value: value.to(device=device),
    )


def mesh_arrays(angles: np.ndarray, is_right: bool):
    profile = visualization.load_default_hand_model()
    if not is_right:
        profile = visualization.mirror_profile(profile)

    vertices = visualization.skin_vertices_np(
        profile,
        np.asarray(angles, dtype=np.float32),
    )
    faces = np.asarray(profile.mesh_triangles, dtype=np.int32)

    return (
        np.ascontiguousarray(vertices, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.int32),
    )


class GeometryFit:
    def __init__(self):
        requested = os.environ.get(
            "WILOR_IK_DEVICE", "cuda"
        ).strip().lower()
        if requested.startswith("cuda") and not torch.cuda.is_available():
            requested = "cpu"

        self.device = torch.device(requested)

        right = load_fk_hand_model()
        left = visualization.mirror_profile(right)

        # mirror_profile preserves the HandModel namedtuple structure.
        self.profiles = {
            True: profile_to_device(right, self.device),
            False: profile_to_device(left, self.device),
        }

        self.ume_idx = UME_IDX.to(self.device)
        self.wilor_idx = WILOR_IDX.to(self.device)

        n = len(UME_IDX)
        weight = torch.ones((n, n), dtype=torch.float32)

        for i in SELECTED_TIP_IDX:
            weight[i, :] *= 2.0
            weight[:, i] *= 2.0

        weight.fill_diagonal_(0.0)
        self.pair_weight = weight.to(self.device)

        print(f"[FIT] geometry metric device={self.device}")

    @staticmethod
    def normalized_pairwise(points: torch.Tensor) -> torch.Tensor:
        wrist = points[5]
        mcp_ids = [6, 9, 12, 15]

        palm_scale = torch.stack(
            [torch.linalg.norm(points[i] - wrist) for i in mcp_ids]
        ).mean()
        palm_scale = torch.clamp(palm_scale, min=1e-6)

        return torch.cdist(points, points) / palm_scale

    def fk(self, angles20: torch.Tensor, is_right: bool) -> torch.Tensor:
        zeros = torch.zeros(
            2,
            dtype=angles20.dtype,
            device=angles20.device,
        )
        angles22 = torch.cat([angles20, zeros], dim=0)

        landmarks = _batched_forward_kinematics(
            angles22,
            self.profiles[bool(is_right)],
            degrees=False,
        )

        return landmarks.reshape(21, 3)

    @torch.no_grad()
    def score(
        self,
        wilor_joints: np.ndarray,
        angles: np.ndarray,
        is_right: bool,
    ) -> float:
        target = torch.as_tensor(
            np.asarray(wilor_joints, dtype=np.float32),
            device=self.device,
        )
        theta = torch.as_tensor(
            np.asarray(angles, dtype=np.float32),
            device=self.device,
        )

        target_sel = target.index_select(0, self.wilor_idx)
        pred_sel = self.fk(theta, is_right).index_select(
            0, self.ume_idx
        )

        target_dist = self.normalized_pairwise(target_sel)
        pred_dist = self.normalized_pairwise(pred_sel)

        loss = (
            self.pair_weight
            * (pred_dist - target_dist).square()
        ).sum() / torch.clamp(self.pair_weight.sum(), min=1.0)

        return float(loss.cpu())


class Worker(QtCore.QObject):
    result = QtCore.pyqtSignal(object)
    ready = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.backend = None

    @QtCore.pyqtSlot()
    def initialize(self):
        try:
            self.backend = WiLoRInference(
                os.environ.get("WILOR_ROOT", "../WiLoR"),
                confidence=float(os.environ.get("WILOR_CONF", "0.30")),
                rescale_factor=float(
                    os.environ.get("WILOR_RESCALE", "2.0")
                ),
                allow_cpu=(
                    os.environ.get("WILOR_ALLOW_CPU", "0") == "1"
                ),
            )
            self.ready.emit(str(self.backend.device))
        except Exception:
            self.failed.emit(traceback.format_exc())

    @QtCore.pyqtSlot(object)
    def infer(self, payload):
        try:
            result = self.backend.predict(
                payload["frame"],
                preferred_side=payload["side"],
                capture_t_ns=payload["t_ns"],
            )
            result["_display_frame"] = payload["display_frame"]
            self.result.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class Window(QtWidgets.QMainWindow):
    request = QtCore.pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "WiLoR: MANO vs legacy UmeTrack vs local-frame UmeTrack"
        )
        self.resize(1500, 900)

        self.side = os.environ.get(
            "WILOR_SIDE", "right"
        ).strip().lower()

        self.busy = False
        self.backend_ready = False

        self.mano_prev = None
        self.legacy_prev = None
        self.local_prev = None

        self.mano_item = None
        self.legacy_item = None
        self.local_item = None

        self.mano_faces = None
        self.legacy_faces = None
        self.local_faces = None

        self.fit = GeometryFit()
        self.cap = self.open_camera()
        self.build_ui()

        self.thread = QtCore.QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.initialize)
        self.request.connect(self.worker.infer)
        self.worker.ready.connect(self.on_ready)
        self.worker.failed.connect(self.on_failed)
        self.worker.result.connect(self.on_result)
        self.thread.start()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(15)

    def open_camera(self):
        idx = int(os.environ.get("CAMERA_INDEX", "4"))
        backend = (
            cv2.CAP_V4L2
            if sys.platform.startswith("linux")
            else cv2.CAP_ANY
        )

        cap = cv2.VideoCapture(idx, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fourcc = os.environ.get("CAMERA_FOURCC", "YUYV")
        if len(fourcc) == 4:
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*fourcc),
            )

        ok, _ = cap.read()
        if not ok:
            raise RuntimeError(
                f"Could not read CAMERA_INDEX={idx}"
            )

        return cap

    def new_view(self, title):
        holder = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)

        label = QtWidgets.QLabel(title)
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setStyleSheet("font-weight:bold;")

        view = gl.GLViewWidget()
        view.opts["distance"] = 300.0

        grid = gl.GLGridItem()
        grid.scale(20, 20, 1)
        view.addItem(grid)

        layout.addWidget(label)
        layout.addWidget(view, 1)

        return holder, view

    def build_ui(self):
        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)

        top = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("Loading WiLoR...")
        self.metrics = QtWidgets.QLabel("")
        top.addWidget(self.status)
        top.addStretch(1)
        top.addWidget(self.metrics)
        root.addLayout(top)

        grid = QtWidgets.QGridLayout()

        self.camera = QtWidgets.QLabel("Camera")
        self.camera.setAlignment(QtCore.Qt.AlignCenter)
        self.camera.setStyleSheet(
            "background:#111; color:#bbb;"
        )
        self.camera.setMinimumSize(500, 320)

        mano_holder, self.mano_view = self.new_view(
            "Native WiLoR MANO — smoothed"
        )
        legacy_holder, self.legacy_view = self.new_view(
            "Legacy WiLoR → UmeTrack — smoothed"
        )
        local_holder, self.local_view = self.new_view(
            "Local-frame WiLoR → UmeTrack — smoothed"
        )

        grid.addWidget(self.camera, 0, 0)
        grid.addWidget(mano_holder, 0, 1)
        grid.addWidget(legacy_holder, 1, 0)
        grid.addWidget(local_holder, 1, 1)

        root.addLayout(grid, 1)

        note = QtWidgets.QLabel(
            "The top-right percentage is local-frame geometric-fit "
            "improvement over legacy using the same metric as the IK test."
        )
        note.setAlignment(QtCore.Qt.AlignCenter)
        note.setWordWrap(True)
        root.addWidget(note)

        self.setCentralWidget(central)

    @staticmethod
    def smooth_angles(current, previous):
        current = np.asarray(current, dtype=np.float32)

        alpha = float(
            os.environ.get(
                "WILOR_UMETRACK_DISPLAY_ALPHA",
                "0.45",
            )
        )
        alpha = float(np.clip(alpha, 0.0, 1.0))

        if previous is None or np.shape(previous) != np.shape(current):
            return current.copy()

        previous = np.asarray(previous, dtype=np.float32)

        delta = np.arctan2(
            np.sin(current - previous),
            np.cos(current - previous),
        )

        max_jump = float(
            os.environ.get(
                "WILOR_UMETRACK_DISPLAY_MAX_JUMP",
                "0.50",
            )
        )
        if max_jump > 0:
            delta = np.clip(delta, -max_jump, max_jump)

        return (
            previous + alpha * delta
        ).astype(np.float32)

    def on_ready(self, device):
        self.backend_ready = True
        self.status.setText(
            f"WiLoR ready on {device} | side={self.side}"
        )

    def on_failed(self, text):
        self.busy = False
        print(text)
        self.status.setText("ERROR — see terminal")

    def tick(self):
        ok, raw = self.cap.read()
        if not ok:
            return

        display = cv2.flip(raw, 1)
        self.set_camera(display)

        if not self.backend_ready or self.busy:
            return

        self.busy = True
        self.request.emit(
            {
                "frame": raw.copy(),
                "display_frame": display.copy(),
                "side": self.side,
                "t_ns": time.perf_counter_ns(),
            }
        )

    def on_result(self, result):
        self.busy = False

        if not result.get("detected", False):
            self.status.setText("No hand detected")
            return

        joints = np.asarray(
            result["joints3d"],
            dtype=np.float32,
        )
        right = bool(result["is_right"])

        try:
            legacy = _joints_to_umetrack_angles_legacy(
                joints,
                is_right_hand=right,
            )
            local = joints_to_umetrack_angles_local_frame(
                joints,
                is_right_hand=right,
            )

            legacy_fit = self.fit.score(
                joints, legacy, right
            )
            local_fit = self.fit.score(
                joints, local, right
            )
        except Exception:
            traceback.print_exc()
            self.status.setText(
                "FIT ERROR — see terminal"
            )
            return

        legacy_display = self.smooth_angles(
            legacy,
            self.legacy_prev,
        )
        local_display = self.smooth_angles(
            local,
            self.local_prev,
        )

        self.legacy_prev = legacy_display.copy()
        self.local_prev = local_display.copy()

        lv, lf = mesh_arrays(
            legacy_display,
            right,
        )
        nv, nf = mesh_arrays(
            local_display,
            right,
        )

        self.legacy_item, self.legacy_faces = self.update_gl(
            self.legacy_view,
            self.legacy_item,
            self.legacy_faces,
            lv,
            lf,
            QtGui.QColor(255, 182, 193, 210),
        )
        self.local_item, self.local_faces = self.update_gl(
            self.local_view,
            self.local_item,
            self.local_faces,
            nv,
            nf,
            QtGui.QColor(180, 255, 200, 210),
        )

        if (
            "mano_vertices" in result
            and "mano_faces" in result
        ):
            mv = np.asarray(
                result["mano_vertices"],
                dtype=np.float32,
            )
            mf = np.asarray(
                result["mano_faces"],
                dtype=np.int32,
            )

            mv = mv - mv.mean(
                axis=0,
                keepdims=True,
            )

            span = float(
                np.max(np.ptp(mv, axis=0))
            )
            if span > 1e-8:
                mv *= (
                    float(
                        os.environ.get(
                            "WILOR_MANO_DISPLAY_SPAN",
                            "160",
                        )
                    )
                    / span
                )

            alpha = float(
                os.environ.get(
                    "WILOR_MANO_DISPLAY_ALPHA",
                    "0.45",
                )
            )
            alpha = float(
                np.clip(alpha, 0.0, 1.0)
            )

            if (
                self.mano_prev is None
                or self.mano_prev.shape != mv.shape
            ):
                shown = mv
            else:
                shown = (
                    alpha * mv
                    + (1.0 - alpha) * self.mano_prev
                )

            self.mano_prev = np.asarray(
                shown,
                dtype=np.float32,
            )

            self.mano_item, self.mano_faces = self.update_gl(
                self.mano_view,
                self.mano_item,
                self.mano_faces,
                self.mano_prev,
                mf,
                QtGui.QColor(182, 210, 255, 210),
            )

        improvement = (
            100.0
            * (legacy_fit - local_fit)
            / max(legacy_fit, 1e-8)
        )

        self.metrics.setText(
            f"WiLoR "
            f"{result.get('inference_ms', float('nan')):.1f} ms | "
            f"fit legacy={legacy_fit:.4f}, "
            f"local={local_fit:.4f} "
            f"({improvement:+.0f}%)"
        )

    def update_gl(
        self,
        view,
        item,
        saved_faces,
        vertices,
        faces,
        color,
    ):
        vertices = np.ascontiguousarray(
            vertices,
            dtype=np.float32,
        )
        faces = np.ascontiguousarray(
            faces,
            dtype=np.int32,
        )

        if item is None:
            saved_faces = faces.copy()
            item = gl.GLMeshItem(
                vertexes=vertices,
                faces=saved_faces,
                smooth=True,
                drawEdges=True,
                color=color,
            )
            view.addItem(item)
        else:
            item.setMeshData(
                vertexes=vertices,
                faces=saved_faces,
            )

        return item, saved_faces

    def set_camera(self, bgr):
        rgb = np.ascontiguousarray(
            cv2.cvtColor(
                bgr,
                cv2.COLOR_BGR2RGB,
            )
        )
        h, w, c = rgb.shape

        image = QtGui.QImage(
            rgb.data,
            w,
            h,
            c * w,
            QtGui.QImage.Format_RGB888,
        ).copy()

        self.camera.setPixmap(
            QtGui.QPixmap.fromImage(image).scaled(
                self.camera.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
        )

    def closeEvent(self, event):
        self.timer.stop()

        if self.cap is not None:
            self.cap.release()

        self.thread.quit()
        self.thread.wait(3000)

        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec_())
