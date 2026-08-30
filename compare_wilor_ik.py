#!/usr/bin/env python3
"""
Same-frame WiLoR diagnostic:
    Camera / overlay        Native WiLoR MANO (smoothed)
    Legacy UmeTrack         IK-fitted UmeTrack

The IK solver uses emg2pose/UmeTrack forward kinematics and fits the 20
articulation angles to WiLoR's 3D joints.  It does NOT change recorder data.

Run from the data-collection repo root:
    WILOR_ROOT=../WiLoR \
    WILOR_DEVICE=cuda \
    CAMERA_INDEX=4 \
    CAMERA_FOURCC=YUYV \
    WILOR_MANO_DISPLAY_ALPHA=0.45 \
    WILOR_IK_DEVICE=cuda \
    python compare_wilor_ik.py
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
)


# UmeTrack's generic model landmark order is not MediaPipe/WiLoR order.
#
# UmeTrack:
#   0..4   = thumb/index/middle/ring/pinky tips
#   5      = wrist
#   8..10  = index MCP/PIP/DIP
#   11..13 = middle MCP/PIP/DIP
#   14..16 = ring MCP/PIP/DIP
#   17..19 = pinky MCP/PIP/DIP
#
# WiLoR follows the common 21-joint order:
#   0 wrist, 4 thumb tip,
#   5..8 index, 9..12 middle, 13..16 ring, 17..20 pinky.
#
# We deliberately omit UmeTrack landmarks 6,7,20 from the IK objective:
# thumb intermediates / extra palm landmark do not map one-to-one cleanly
# to WiLoR's 21 landmarks.  Thumb tip is still strongly constrained.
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

# Indices inside the selected 18-point list that are fingertips.
SELECTED_TIP_IDX = [0, 1, 2, 3, 4]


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


def profile_to_device(profile, device: torch.device):
    # Preserve the exact HandModel class expected by kinematics FK.
    return apply_to_hand_model(
        profile,
        lambda value: value.to(device=device),
    )



class UmeTrackIK:
    def __init__(self):
        requested = os.environ.get("WILOR_IK_DEVICE", "cuda").strip().lower()
        if requested.startswith("cuda") and not torch.cuda.is_available():
            print("[IK] CUDA requested but unavailable; using CPU")
            requested = "cpu"
        self.device = torch.device(requested)

        right = load_fk_hand_model()
        left = visualization.mirror_profile(right)
        self.profiles = {
            True: profile_to_device(right, self.device),
            False: profile_to_device(left, self.device),
        }

        self.prev = {True: None, False: None}

        self.steps = int(os.environ.get("WILOR_IK_STEPS", "14"))
        self.lr = float(os.environ.get("WILOR_IK_LR", "0.08"))
        self.lambda_temporal = float(
            os.environ.get("WILOR_IK_TEMPORAL", "0.025")
        )
        self.lambda_legacy = float(
            os.environ.get("WILOR_IK_LEGACY_PRIOR", "0.004")
        )

        self.ume_idx = UME_IDX.to(self.device)
        self.wilor_idx = WILOR_IDX.to(self.device)

        # Pairwise-distance weights.  Fingertip relationships matter more
        # because curl trajectory / pinch geometry is what we care about.
        n = len(UME_IDX)
        weight = torch.ones((n, n), dtype=torch.float32)
        for i in SELECTED_TIP_IDX:
            weight[i, :] *= 2.0
            weight[:, i] *= 2.0
        weight.fill_diagonal_(0.0)
        self.pair_weight = weight.to(self.device)

        # Conservative channel bounds based on the existing 20-DOF layout.
        low = np.full(20, -1.5, dtype=np.float32)
        high = np.full(20, 2.4, dtype=np.float32)

        # Non-thumb: [abduction, MCP flex, PIP flex, DIP flex] x 4.
        for base in (4, 8, 12, 16):
            low[base] = -1.2
            high[base] = 1.2
            low[base + 1:base + 4] = 0.0
            high[base + 1:base + 4] = 2.3

        # Thumb MCP/IP are bend channels; keep CMC axes broad.
        low[2:4] = 0.0
        high[2:4] = 2.3

        self.low = torch.tensor(low, device=self.device)
        self.high = torch.tensor(high, device=self.device)

        print(
            f"[IK] device={self.device}, steps={self.steps}, lr={self.lr}, "
            f"temporal={self.lambda_temporal}, legacy={self.lambda_legacy}"
        )

    @staticmethod
    def _normalized_pairwise(points: torch.Tensor) -> torch.Tensor:
        """Rotation/translation-invariant normalized pairwise distances."""
        # Selected list layout: wrist is selected index 5.
        wrist = points[5]

        # MCPs inside selected list:
        # index=6, middle=9, ring=12, pinky=15.
        mcp_ids = [6, 9, 12, 15]
        palm_scale = torch.stack(
            [torch.linalg.norm(points[i] - wrist) for i in mcp_ids]
        ).mean()
        palm_scale = torch.clamp(palm_scale, min=1e-6)

        return torch.cdist(points, points) / palm_scale

    def _fk(self, angles20: torch.Tensor, is_right: bool) -> torch.Tensor:
        # emg2pose's internal FK consumes the full UmeTrack 22-angle vector.
        # The recorder's representation is the first 20 articulation angles;
        # the last two are wrist channels and remain zero here.
        zeros = torch.zeros(
            2, dtype=angles20.dtype, device=angles20.device
        )
        angles22 = torch.cat([angles20, zeros], dim=0)
        landmarks = _batched_forward_kinematics(
            angles22,
            self.profiles[bool(is_right)],
            degrees=False,
        )
        return landmarks.reshape(21, 3)

    def solve(
        self,
        wilor_joints: np.ndarray,
        legacy_angles: np.ndarray,
        is_right: bool,
    ):
        target = torch.as_tensor(
            np.asarray(wilor_joints, dtype=np.float32),
            device=self.device,
        )
        legacy = torch.as_tensor(
            np.asarray(legacy_angles, dtype=np.float32),
            device=self.device,
        )

        target_sel = target.index_select(0, self.wilor_idx)
        target_dist = self._normalized_pairwise(target_sel).detach()

        previous = self.prev[bool(is_right)]
        if previous is None:
            initial = legacy.detach().clone()
            temporal_reference = legacy.detach()
        else:
            initial = previous.detach().clone()
            temporal_reference = previous.detach()

        theta = initial.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([theta], lr=self.lr)

        best_loss = float("inf")
        best_theta = initial.detach().clone()

        start = time.perf_counter()

        for _ in range(self.steps):
            optimizer.zero_grad(set_to_none=True)

            predicted = self._fk(theta, is_right)
            pred_sel = predicted.index_select(0, self.ume_idx)
            pred_dist = self._normalized_pairwise(pred_sel)

            diff = pred_dist - target_dist
            geom_loss = (
                self.pair_weight * diff.square()
            ).sum() / torch.clamp(self.pair_weight.sum(), min=1.0)

            temporal_loss = (theta - temporal_reference).square().mean()
            legacy_loss = (theta - legacy).square().mean()

            loss = (
                geom_loss
                + self.lambda_temporal * temporal_loss
                + self.lambda_legacy * legacy_loss
            )

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                theta.clamp_(self.low, self.high)

                scalar_loss = float(loss.detach().cpu())
                if scalar_loss < best_loss:
                    best_loss = scalar_loss
                    best_theta = theta.detach().clone()

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        self.prev[bool(is_right)] = best_theta.detach().clone()

        # Quantify geometry fit for legacy and IK using the exact same objective.
        with torch.no_grad():
            legacy_pred = self._fk(legacy, is_right).index_select(
                0, self.ume_idx
            )
            ik_pred = self._fk(best_theta, is_right).index_select(
                0, self.ume_idx
            )

            legacy_dist = self._normalized_pairwise(legacy_pred)
            ik_dist = self._normalized_pairwise(ik_pred)

            legacy_geom = float(
                (
                    self.pair_weight
                    * (legacy_dist - target_dist).square()
                ).sum()
                / torch.clamp(self.pair_weight.sum(), min=1.0)
            )
            ik_geom = float(
                (
                    self.pair_weight
                    * (ik_dist - target_dist).square()
                ).sum()
                / torch.clamp(self.pair_weight.sum(), min=1.0)
            )

        return (
            best_theta.detach().cpu().numpy().astype(np.float32),
            elapsed_ms,
            legacy_geom,
            ik_geom,
        )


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
                rescale_factor=float(os.environ.get("WILOR_RESCALE", "2.0")),
                allow_cpu=os.environ.get("WILOR_ALLOW_CPU", "0") == "1",
            )
            self.ready.emit(str(self.backend.device))
        except Exception as exc:
            self.failed.emit(repr(exc))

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
        except Exception as exc:
            self.failed.emit(repr(exc))


class Window(QtWidgets.QMainWindow):
    request = QtCore.pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("WiLoR: native MANO vs legacy UmeTrack vs IK UmeTrack")
        self.resize(1500, 900)

        self.side = os.environ.get("WILOR_SIDE", "right").strip().lower()
        self.busy = False
        self.backend_ready = False

        self.mano_prev = None
        self.legacy_display_prev = None
        self.ik_display_prev = None
        self.legacy_item = None
        self.ik_item = None
        self.mano_item = None
        self.legacy_faces = None
        self.ik_faces = None
        self.mano_faces = None

        self.ik = UmeTrackIK()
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
            cv2.CAP_V4L2 if sys.platform.startswith("linux")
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
        self.camera.setStyleSheet("background:#111; color:#bbb;")
        self.camera.setMinimumSize(500, 320)

        mano_holder, self.mano_view = self.new_view(
            "Native WiLoR MANO — smoothed display"
        )
        legacy_holder, self.legacy_view = self.new_view(
            "Legacy WiLoR → UmeTrack"
        )
        ik_holder, self.ik_view = self.new_view(
            "IK-fitted WiLoR → UmeTrack"
        )

        grid.addWidget(self.camera, 0, 0)
        grid.addWidget(mano_holder, 0, 1)
        grid.addWidget(legacy_holder, 1, 0)
        grid.addWidget(ik_holder, 1, 1)
        root.addLayout(grid, 1)

        note = QtWidgets.QLabel(
            "All poses come from the same WiLoR inference. "
            "IK fits UmeTrack's own forward-kinematic landmarks to WiLoR. "
            "Rotate/zoom each 3D panel independently."
        )
        note.setWordWrap(True)
        note.setAlignment(QtCore.Qt.AlignCenter)
        root.addWidget(note)

        # IK v1 diagnostics only: does not change the optimizer or its loss.
        self.detail = QtWidgets.QLabel("")
        self.detail.setAlignment(QtCore.Qt.AlignCenter)
        self.detail.setWordWrap(True)
        root.addWidget(self.detail)

        self.setCentralWidget(central)

    def on_ready(self, device):
        self.backend_ready = True
        self.status.setText(
            f"WiLoR ready on {device} | side={self.side}"
        )

    def on_failed(self, text):
        self.busy = False
        self.status.setText("ERROR: " + text)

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

    def smooth_umetrack_angles(self, current, previous):
        # Display-only wrapped EMA. Raw legacy/IK angles and fit metrics are unchanged.
        current = np.asarray(current, dtype=np.float32)

        alpha = float(
            os.environ.get("WILOR_UMETRACK_DISPLAY_ALPHA", "0.45")
        )
        alpha = float(np.clip(alpha, 0.0, 1.0))

        if previous is None or np.shape(previous) != np.shape(current):
            return current.copy()

        previous = np.asarray(previous, dtype=np.float32)

        # Shortest angular difference avoids bad averaging around +/-pi.
        delta = np.arctan2(
            np.sin(current - previous),
            np.cos(current - previous),
        )

        max_jump = float(
            os.environ.get("WILOR_UMETRACK_DISPLAY_MAX_JUMP", "0.50")
        )
        if max_jump > 0:
            delta = np.clip(delta, -max_jump, max_jump)

        return (previous + alpha * delta).astype(np.float32)

    def on_result(self, result):
        self.busy = False

        if not result.get("detected", False):
            self.status.setText("No hand detected")
            return

        joints = np.asarray(result["joints3d"], dtype=np.float32)
        right = bool(result["is_right"])

        legacy = _joints_to_umetrack_angles_legacy(
            joints,
            is_right_hand=right,
        )

        try:
            ik_angles, ik_ms, legacy_fit, ik_fit = self.ik.solve(
                joints,
                legacy,
                right,
            )

            # IK v1 diagnostics only. These values are measured AFTER the
            # optimizer has solved; they do not feed back into the loss.
            with torch.no_grad():
                target_t = torch.as_tensor(
                    np.asarray(joints, dtype=np.float32),
                    device=self.ik.device,
                )
                ik_t = torch.as_tensor(
                    np.asarray(ik_angles, dtype=np.float32),
                    device=self.ik.device,
                )

                target_sel = target_t.index_select(
                    0, self.ik.wilor_idx
                )
                ik_sel = self.ik._fk(
                    ik_t, right
                ).index_select(
                    0, self.ik.ume_idx
                )

                target_dist = self.ik._normalized_pairwise(target_sel)
                ik_dist = self.ik._normalized_pairwise(ik_sel)

                # Selected point 0 is thumb tip, points 1..4 are
                # index/middle/ring/pinky tips.
                target_tip = target_dist[0, 1:5].detach().cpu().numpy()
                ik_tip = ik_dist[0, 1:5].detach().cpu().numpy()

                # UmeTrack non-thumb abduction channels.
                abd_deg = np.rad2deg(
                    np.asarray(ik_angles, dtype=np.float32)[[4, 8, 12, 16]]
                )
        except Exception as exc:
            traceback.print_exc()
            self.status.setText("IK ERROR: " + repr(exc))
            return

        legacy_display = self.smooth_umetrack_angles(
            legacy,
            self.legacy_display_prev,
        )
        ik_display = self.smooth_umetrack_angles(
            ik_angles,
            self.ik_display_prev,
        )
        self.legacy_display_prev = legacy_display.copy()
        self.ik_display_prev = ik_display.copy()

        lv, lf = mesh_arrays(legacy_display, right)
        iv, inf = mesh_arrays(ik_display, right)

        self.legacy_item, self.legacy_faces = self.update_gl(
            self.legacy_view,
            self.legacy_item,
            self.legacy_faces,
            lv,
            lf,
            QtGui.QColor(255, 182, 193, 210),
        )
        self.ik_item, self.ik_faces = self.update_gl(
            self.ik_view,
            self.ik_item,
            self.ik_faces,
            iv,
            inf,
            QtGui.QColor(180, 255, 200, 210),
        )

        if "mano_vertices" in result and "mano_faces" in result:
            mv = np.asarray(result["mano_vertices"], dtype=np.float32)
            mf = np.asarray(result["mano_faces"], dtype=np.int32)

            mv = mv - mv.mean(axis=0, keepdims=True)
            span = float(np.max(np.ptp(mv, axis=0)))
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
            alpha = float(np.clip(alpha, 0.0, 1.0))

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
            100.0 * (legacy_fit - ik_fit) / max(legacy_fit, 1e-8)
        )

        self.metrics.setText(
            f"WiLoR {result.get('inference_ms', float('nan')):.1f} ms | "
            f"IK {ik_ms:.1f} ms | "
            f"fit legacy={legacy_fit:.4f}, IK={ik_fit:.4f} "
            f"({improvement:+.0f}%)"
        )

        finger_names = ["index", "middle", "ring", "pinky"]
        nearest = int(np.argmin(target_tip))
        self.detail.setText(
            "IK v1 diagnostics only — "
            f"closest thumb target={finger_names[nearest]} | "
            f"WiLoR tip distance={target_tip[nearest]:.3f}, "
            f"IK tip distance={ik_tip[nearest]:.3f} | "
            f"abduction I={abd_deg[0]:+.1f}°, "
            f"M={abd_deg[1]:+.1f}°, "
            f"R={abd_deg[2]:+.1f}°, "
            f"P={abd_deg[3]:+.1f}°"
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
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
