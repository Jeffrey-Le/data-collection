"""WiLoR-powered recorder with a CPU-rendered UmeTrack preview.

This is a drop-in RecordingPage for the original data-collection UI. It avoids
all instantiated PyQtGraph OpenGL widgets, keeps raw WiLoR-derived labels for
EMG supervision, and smooths only the on-screen UmeTrack preview.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

import emg2pose.visualization as visualization
from kinematics import landmark2angle
from recorder.app import RecordingPage as BaseRecordingPage
from recorder.wilor_backend import WiLoRInference


class _WiLoRWorker(QtCore.QObject):
    ready = QtCore.pyqtSignal(str)
    result = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, root: Path, confidence: float, rescale: float, allow_cpu: bool):
        super().__init__()
        self.root = root
        self.confidence = confidence
        self.rescale = rescale
        self.allow_cpu = allow_cpu
        self.backend = None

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
                raise RuntimeError('WiLoR inference requested before initialization')
            result = self.backend.predict(
                payload['frame'],
                preferred_side=payload['preferred_side'],
                capture_t_ns=payload['capture_t_ns'],
            )
            result['recording_requested'] = bool(payload['recording_requested'])
            result['session_requested'] = str(payload['session_requested'])
            self.result.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RecordingPage(BaseRecordingPage):
    """Existing recording UI with WiLoR replacing MediaPipe pose estimation."""

    request_wilor = QtCore.pyqtSignal(object)

    def _init_camera(self, cam_index):
        """Cross-platform camera discovery, including macOS AVFoundation."""
        preferred = int(os.environ.get('CAMERA_INDEX', cam_index))
        candidates = [preferred] + [i for i in range(10) if i != preferred]

        if sys.platform == 'darwin':
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        elif sys.platform.startswith('linux'):
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        elif sys.platform.startswith('win'):
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        self.cap = None
        self.cam_index = None
        errors = []
        for backend in backends:
            for index in candidates:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                frame = None
                ok = False
                for _ in range(12):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        break
                if ok and frame is not None and frame.size:
                    self.cap = cap
                    self.cam_index = index
                    print(
                        f'[VISION] Camera {index} opened with backend '
                        f'{int(backend)}: {frame.shape[1]}x{frame.shape[0]}'
                    )
                    break

                errors.append(f'index={index}, backend={int(backend)}')
                cap.release()
            if self.cap is not None:
                break

        if self.cap is None:
            extra = (
                ' On macOS, allow camera access for Terminal/Python in '
                'System Settings > Privacy & Security > Camera.'
                if sys.platform == 'darwin'
                else ''
            )
            raise RuntimeError(
                'No usable webcam found at indices 0-9.' + extra
                + (' Attempts: ' + ', '.join(errors) if errors else '')
            )

        self.video_writer = None
        self.video_path = None
        self.video_file = ''
        self.video_writer_annotated = None
        self.video_path_annotated = None
        self.video_file_annotated = ''
        self.video_frame_count = 0
        self.video_start_time = None

    def _init_mediapipe(self) -> None:
        # Base __init__ calls this hook before building the UI.
        default_root = Path(__file__).resolve().parents[2] / 'WiLoR'
        self._wilor_root = Path(
            os.environ.get('WILOR_ROOT', str(default_root))
        ).expanduser().resolve()
        self._wilor_confidence = float(os.environ.get('WILOR_CONF', '0.30'))
        self._wilor_rescale = float(os.environ.get('WILOR_RESCALE', '2.0'))
        self._wilor_allow_cpu = os.environ.get('WILOR_ALLOW_CPU', '0') == '1'

        self._wilor_ready = False
        self._wilor_busy = False
        self._wilor_device = 'loading'
        self._wilor_error = ''
        self._latest_wilor_result: Dict[str, Any] | None = None

        # Display-only smoothing. Raw angles are saved without EMA delay.
        self.smoother = landmark2angle.RobustAngleSmoother(
            alpha=float(os.environ.get('WILOR_DISPLAY_ALPHA', '0.35')),
            max_jump=float(os.environ.get('WILOR_DISPLAY_MAX_JUMP', '0.35')),
        )
        self.lm_smoother = None
        self.hands = None
        self.drawer = None

        self._wilor_thread = QtCore.QThread(self)
        self._wilor_worker = _WiLoRWorker(
            self._wilor_root,
            self._wilor_confidence,
            self._wilor_rescale,
            self._wilor_allow_cpu,
        )
        self._wilor_worker.moveToThread(self._wilor_thread)
        self._wilor_thread.started.connect(self._wilor_worker.initialize)
        self.request_wilor.connect(self._wilor_worker.infer)
        self._wilor_worker.ready.connect(self._on_wilor_ready)
        self._wilor_worker.result.connect(self._on_wilor_result)
        self._wilor_worker.failed.connect(self._on_wilor_failed)
        self._wilor_thread.start()

    def _start_emg(self):
        if os.environ.get('WILOR_DISABLE_EMG', '0') == '1':
            self.emg_available = False
            self.emg_proc = None
            print('[EMG] Disabled by WILOR_DISABLE_EMG=1')
            return
        super()._start_emg()

    def _build_mesh_panel(self):
        # Dual interactive OpenGL MANO diagnostic.
        self._show_native_mano = (
            os.environ.get('WILOR_SHOW_NATIVE_MANO', '0') == '1'
        )

        if self._show_native_mano:
            print('[UI] Dual interactive OpenGL MANO diagnostic: UmeTrack + native MANO')
            self._use_opengl_mesh = True
            self._mano_mesh_item = None
            self._mano_faces_gl = None

            panel = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)

            def make_gl_preview(title: str, distance: float = 300.0):
                holder = QtWidgets.QWidget()
                column = QtWidgets.QVBoxLayout(holder)
                column.setContentsMargins(0, 0, 0, 0)

                heading = QtWidgets.QLabel(title)
                heading.setAlignment(QtCore.Qt.AlignCenter)
                heading.setStyleSheet('font-weight:bold; color:#bbb;')

                view = gl.GLViewWidget()
                view.setMinimumSize(300, 240)
                view.setSizePolicy(
                    QtWidgets.QSizePolicy.Expanding,
                    QtWidgets.QSizePolicy.Expanding,
                )
                view.opts['distance'] = float(distance)

                grid = gl.GLGridItem()
                grid.scale(20, 20, 1)
                view.addItem(grid)

                column.addWidget(heading)
                column.addWidget(view, 1)
                return holder, view

            umetrack_holder, self.glview = make_gl_preview(
                'WiLoR -> 20 DOF -> UmeTrack'
            )
            mano_holder, self.mano_glview = make_gl_preview(
                'WiLoR native MANO (pre-adapter)'
            )

            layout.addWidget(umetrack_holder, 1)
            layout.addWidget(mano_holder, 1)
            return panel

        default_opengl = '0' if sys.platform == 'darwin' else '1'
        self._use_opengl_mesh = (
            os.environ.get('WILOR_USE_OPENGL', default_opengl) == '1'
        )

        if self._use_opengl_mesh:
            print('[UI] Using interactive OpenGL UmeTrack mesh viewer')
            return super()._build_mesh_panel()

        print('[UI] Using CPU UmeTrack mesh preview')
        self.glview = None
        self.mesh_preview = QtWidgets.QLabel()
        self.mesh_preview.setMinimumSize(320, 240)
        self.mesh_preview.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        self.mesh_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.mesh_preview.setStyleSheet(
            'background:#111; color:#bbb; border:1px solid #333;'
        )
        self.mesh_preview.setText('Waiting for WiLoR...')
        self._cpu_profile = None
        self._cpu_faces = None
        self._cpu_profiles = None
        return self.mesh_preview

    @QtCore.pyqtSlot(str)
    def _on_wilor_ready(self, device: str) -> None:
        self._wilor_ready = True
        self._wilor_busy = False
        self._wilor_device = device
        self._wilor_error = ''
        print(f'[WiLoR] Ready on {device}; root={self._wilor_root}')

    @QtCore.pyqtSlot(str)
    def _on_wilor_failed(self, details: str) -> None:
        self._wilor_busy = False
        self._wilor_ready = False
        self._wilor_error = (
            details.strip().splitlines()[-1]
            if details.strip()
            else 'Unknown WiLoR error'
        )
        log_path = Path.cwd() / 'wilor_error.log'
        try:
            log_path.write_text(details)
            print(f'[WiLoR] Full traceback saved to {log_path}')
        except Exception as exc:
            print(f'[WiLoR] Could not write error log: {exc}')
        print('[WiLoR] ERROR\n' + details)

    @QtCore.pyqtSlot(object)
    def _on_wilor_result(self, result: Dict[str, Any]) -> None:
        self._wilor_busy = False
        self._latest_wilor_result = result
        if not result.get('detected', False):
            return

        raw_angles = np.asarray(result['angles20'], dtype=np.float32)
        display_angles = np.asarray(self.smoother(raw_angles), dtype=np.float32)
        self._update_hand_mesh(
            display_angles,
            is_right=bool(result['is_right']),
        )

        if getattr(self, '_show_native_mano', False):
            if 'mano_vertices' in result and 'mano_faces' in result:
                self._update_mano_mesh(
                    result['mano_vertices'],
                    result['mano_faces'],
                )
        same_recording = (
            result.get('recording_requested', False)
            and self.is_recording
            and result.get('session_requested', '') == self.session
        )
        if same_recording:
            self.angles_t_ns.append(int(result['capture_t_ns']))
            self.angles_x.append(raw_angles)

    @staticmethod
    def _to_numpy(value):
        if hasattr(value, 'detach'):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _view_rotation(elevation_deg=24.0, azimuth_deg=42.0, roll_deg=0.0):
        ex = np.deg2rad(float(elevation_deg))
        az = np.deg2rad(float(azimuth_deg))
        rl = np.deg2rad(float(roll_deg))

        cx, sx = np.cos(ex), np.sin(ex)
        cz, sz = np.cos(az), np.sin(az)
        cy, sy = np.cos(rl), np.sin(rl)

        rx = np.array(
            [[1, 0, 0], [0, cx, -sx], [0, sx, cx]],
            dtype=np.float32,
        )
        rz = np.array(
            [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        ry = np.array(
            [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]],
            dtype=np.float32,
        )
        return rz @ rx @ ry

    def _render_mesh_cpu(self, vertices, faces, title='WiLoR -> UmeTrack (CPU preview)'):
        width = max(int(self.mesh_preview.width()), 480)
        height = max(int(self.mesh_preview.height()), 360)
        image = np.full((height, width, 3), 17, dtype=np.uint8)

        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f'Invalid UmeTrack vertices: {vertices.shape}')
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f'Invalid UmeTrack faces: {faces.shape}')
        if not np.isfinite(vertices).all():
            raise ValueError('UmeTrack vertices contain NaN or infinity')

        centered = vertices - vertices.mean(axis=0, keepdims=True)
        rotation = self._view_rotation(
            os.environ.get('UMETRACK_VIEW_ELEVATION', '24'),
            os.environ.get('UMETRACK_VIEW_AZIMUTH', '42'),
            os.environ.get('UMETRACK_VIEW_ROLL', '0'),
        )
        rotated = centered @ rotation.T

        xy = rotated[:, :2]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        margin = 28.0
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

        for idx in order:
            tri = triangles_3d[idx]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = float(np.linalg.norm(normal))
            if norm < 1e-9:
                continue
            normal /= norm
            intensity = 0.45 + 0.55 * abs(float(np.dot(normal, light)))
            base = np.array([193.0, 182.0, 255.0], dtype=np.float32)
            color = tuple(int(x) for x in np.clip(base * intensity, 0, 255))
            polygon = np.round(projected[faces[idx]]).astype(np.int32)
            cv2.fillConvexPoly(image, polygon, color, lineType=cv2.LINE_AA)

        for face in faces:
            polygon = np.round(projected[face]).astype(np.int32)
            cv2.polylines(
                image,
                [polygon],
                True,
                (80, 72, 102),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            image,
            title,
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        if os.environ.get('WILOR_PREVIEW_MIRROR', '0') == '1':
            image = cv2.flip(image, 1)
        return image

    def _update_mano_mesh(self, vertices, faces):
        # Native WiLoR/MANO geometry with display-only temporal smoothing.
        if not getattr(self, '_show_native_mano', False):
            return
        if not hasattr(self, 'mano_glview') or self.mano_glview is None:
            return

        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32)

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f'Invalid MANO vertices: {vertices.shape}')
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f'Invalid MANO faces: {faces.shape}')
        if not np.isfinite(vertices).all():
            raise ValueError('MANO vertices contain NaN or infinity')

        # Remove global translation before smoothing. This comparison is about
        # articulation, not camera-space translation jitter.
        centered = vertices - vertices.mean(axis=0, keepdims=True)

        span = float(np.max(np.ptp(centered, axis=0)))
        if span > 1e-8:
            target_span = float(
                os.environ.get('WILOR_MANO_DISPLAY_SPAN', '160.0')
            )
            centered = centered * (target_span / span)

        # Display-only EMA on corresponding MANO vertices.
        # alpha=1 -> raw; alpha=0.45 -> balanced; alpha=0.25 -> smoother.
        alpha = float(os.environ.get('WILOR_MANO_DISPLAY_ALPHA', '0.45'))
        alpha = float(np.clip(alpha, 0.0, 1.0))

        previous = getattr(self, '_mano_display_vertices', None)
        if previous is None or previous.shape != centered.shape:
            display = centered.copy()
        else:
            max_step = float(
                os.environ.get('WILOR_MANO_DISPLAY_MAX_STEP', '35.0')
            )
            delta = centered - previous
            lengths = np.linalg.norm(delta, axis=1, keepdims=True)

            if max_step > 0:
                step_scale = np.minimum(
                    1.0,
                    max_step / np.maximum(lengths, 1e-8),
                )
                candidate = previous + delta * step_scale
            else:
                candidate = centered

            display = (
                alpha * candidate
                + (1.0 - alpha) * previous
            ).astype(np.float32)

        self._mano_display_vertices = np.ascontiguousarray(
            display,
            dtype=np.float32,
        )

        if os.environ.get('WILOR_MANO_VIEW_FLIP_X', '0') == '1':
            display = display.copy()
            display[:, 0] *= -1.0
        if os.environ.get('WILOR_MANO_VIEW_FLIP_Y', '0') == '1':
            display = display.copy()
            display[:, 1] *= -1.0
        if os.environ.get('WILOR_MANO_VIEW_FLIP_Z', '0') == '1':
            display = display.copy()
            display[:, 2] *= -1.0

        if self._mano_mesh_item is None:
            self._mano_faces_gl = faces.copy()
            self._mano_mesh_item = gl.GLMeshItem(
                vertexes=display,
                faces=self._mano_faces_gl,
                smooth=True,
                drawEdges=True,
                color=QtGui.QColor(182, 210, 255, 210),
            )
            self.mano_glview.addItem(self._mano_mesh_item)
        else:
            self._mano_mesh_item.setMeshData(
                vertexes=display,
                faces=self._mano_faces_gl,
            )

    def _get_display_profile(self, is_right: bool | None):
        # Default keeps the exact profile behavior that was tested. Enable
        # UMETRACK_PROFILE_BY_SIDE=1 to use distinct right/left profiles.
        if os.environ.get('UMETRACK_PROFILE_BY_SIDE', '0') == '1':
            if self._cpu_profiles is None:
                base = visualization.load_default_hand_model()
                self._cpu_profiles = {
                    True: base,
                    False: visualization.mirror_profile(base),
                }
            return self._cpu_profiles[bool(is_right)]

        if self._cpu_profile is None:
            profile = visualization.load_default_hand_model()
            if os.environ.get('UMETRACK_FLIP', '1') == '1':
                profile = visualization.mirror_profile(profile)
            self._cpu_profile = profile
        return self._cpu_profile

    def _update_hand_mesh(self, ja20, is_right=None):
        if getattr(self, '_use_opengl_mesh', False):
            # The original GLViewWidget supports drag-to-rotate, wheel zoom,
            # and pan. It consumes the same 20-angle UmeTrack representation.
            return super()._update_hand_mesh(
                np.asarray(ja20, dtype=np.float32)
            )

        profile = self._get_display_profile(is_right)
        faces = np.ascontiguousarray(
            self._to_numpy(profile.mesh_triangles),
            dtype=np.int32,
        )
        vertices = np.ascontiguousarray(
            visualization.skin_vertices_np(
                profile,
                np.asarray(ja20, dtype=np.float32),
            ),
            dtype=np.float32,
        )

        bgr = self._render_mesh_cpu(vertices, faces)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, channels = rgb.shape
        image = QtGui.QImage(
            rgb.data,
            w,
            h,
            channels * w,
            QtGui.QImage.Format_RGB888,
        ).copy()
        pixmap = QtGui.QPixmap.fromImage(image)
        self.mesh_preview.setPixmap(
            pixmap.scaled(
                self.mesh_preview.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
        )

    def _selected_side(self) -> str:
        if hasattr(self, 'radio_rec_left'):
            return 'left' if self.radio_rec_left.isChecked() else 'right'
        return getattr(self, 'side', 'left')

    @staticmethod
    def _draw_wilor_overlay(frame: np.ndarray, result: Dict[str, Any] | None):
        if not result or not result.get('detected', False):
            return
        _, width = frame.shape[:2]
        x1, y1, x2, y2 = np.asarray(result['bbox'], dtype=np.float32)
        p1 = (int(width - 1 - x2), int(y1))
        p2 = (int(width - 1 - x1), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)

        points = np.asarray(result.get('keypoints2d', []), dtype=np.float32)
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

    def on_frame(self):
        capture_t_ns = time.perf_counter_ns()
        ok, raw_frame = self.cap.read()
        if not ok or raw_frame is None:
            print(f'[VISION] Camera {self.cam_index} frame could not be read.')
            return

        h, w = raw_frame.shape[:2]
        display_frame = cv2.flip(raw_frame, 1)
        clean_video_frame = display_frame.copy()

        if self._wilor_ready and not self._wilor_busy:
            self._wilor_busy = True
            self.request_wilor.emit(
                {
                    'frame': raw_frame.copy(),
                    'preferred_side': self._selected_side(),
                    'capture_t_ns': int(capture_t_ns),
                    'recording_requested': bool(self.is_recording),
                    'session_requested': str(getattr(self, 'session', '')),
                }
            )

        self._draw_wilor_overlay(display_frame, self._latest_wilor_result)

        if self._wilor_error:
            status = f'WiLoR ERROR: {self._wilor_error}'
            color = (0, 0, 255)
        elif not self._wilor_ready:
            status = f'WiLoR loading | {self._wilor_root}'
            color = (0, 215, 255)
        elif (
            not self._latest_wilor_result
            or not self._latest_wilor_result.get('detected', False)
        ):
            status = f'WiLoR ready ({self._wilor_device}) | NO HAND'
            color = (0, 0, 255)
        else:
            result = self._latest_wilor_result
            detected_side = 'right' if result['is_right'] else 'left'
            mismatch = ' | SIDE MISMATCH' if result.get('side_mismatch') else ''
            status = (
                f"WiLoR {detected_side} | conf={result['confidence']:.2f} | "
                f"{result['inference_ms']:.0f} ms | labels={len(self.angles_x)}"
                f'{mismatch}'
            )
            color = (0, 255, 0) if not mismatch else (0, 165, 255)
            thumb = np.asarray(result['angles20'], dtype=np.float32)[:4]
            cv2.putText(
                display_frame,
                'thumb rad: ' + ' '.join(f'{value:+.2f}' for value in thumb),
                (16, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            display_frame,
            status,
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

        if self.is_recording:
            if self.video_writer is None:
                self._init_video_writer(w, h)
            self.video_writer.write(clean_video_frame)
            self.video_frame_count += 1
            if self.video_writer_annotated:
                self.video_writer_annotated.write(display_frame)

        self._display_frame(display_frame)

    def _start_recording(self):
        if hasattr(self.smoother, 'prev'):
            self.smoother.prev = None
        super()._start_recording()

    def closeEvent(self, event):
        try:
            if hasattr(self, '_wilor_thread'):
                self._wilor_thread.requestInterruption()
                self._wilor_thread.quit()
                if not self._wilor_thread.wait(5000):
                    self._wilor_thread.terminate()
                    self._wilor_thread.wait()
        finally:
            super().closeEvent(event)
