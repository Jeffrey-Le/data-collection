import numpy as np
import cv2
import h5py
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl
import emg2pose.visualization as visualization

MESH_UPDATE_EVERY = 3
TICK_MS = 33


class ReviewPage(QtWidgets.QWidget):
    back_requested = QtCore.pyqtSignal()

    def __init__(self, sessions_dir: Path, parent=None):
        super().__init__(parent)
        self._sessions_dir = sessions_dir

        self._cap          = None
        self._hdf5_time    = None
        self._hdf5_angles  = None
        self._hdf5_emg_raw = None
        self._video_fps    = 30.0
        self._duration     = 0.0
        self._t            = 0.0
        self._playing      = False
        self._mesh_tick    = 0
        self._mesh_item    = None
        self._mesh_faces   = None

        self._build_ui()

        self._play_timer = QtCore.QTimer(self)
        self._play_timer.setInterval(TICK_MS)
        self._play_timer.timeout.connect(self._on_tick)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def showEvent(self, event):
        self._scan_sessions()
        super().showEvent(event)

    def _build_ui(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # top bar
        top_bar = QtWidgets.QWidget()
        top_bar.setStyleSheet("background:#f5f5f5; border-bottom:1px solid #ddd;")
        top_layout = QtWidgets.QHBoxLayout(top_bar)
        top_layout.setContentsMargins(8, 6, 8, 6)

        btn_back = QtWidgets.QPushButton("← Back")
        btn_back.setFixedWidth(90)
        btn_back.clicked.connect(self._on_back)
        top_layout.addWidget(btn_back)

        lbl_title = QtWidgets.QLabel("Session Review")
        lbl_title.setStyleSheet("font-size:14px; font-weight:bold; background:transparent;")
        top_layout.addWidget(lbl_title)
        top_layout.addStretch()

        outer.addWidget(top_bar)

        body = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(body)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        outer.addWidget(body, 1)

        # left: session list
        left = QtWidgets.QFrame()
        left.setFrameShape(QtWidgets.QFrame.StyledPanel)
        left.setFixedWidth(220)
        lv = QtWidgets.QVBoxLayout(left)
        lbl = QtWidgets.QLabel("Sessions")
        lbl.setStyleSheet("font-weight:bold; font-size:14px;")
        lv.addWidget(lbl)
        self.session_tree = QtWidgets.QTreeWidget()
        self.session_tree.setHeaderHidden(True)
        self.session_tree.currentItemChanged.connect(self._on_session_selected)
        lv.addWidget(self.session_tree)
        root.addWidget(left)

        # right
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(6)

        self.lbl_header = QtWidgets.QLabel("Select a session")
        self.lbl_header.setStyleSheet("font-size:13px; color:#555;")
        right.addWidget(self.lbl_header)

        # video + mesh
        vis_row = QtWidgets.QHBoxLayout()
        vis_row.setSpacing(6)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(480, 360)
        self.video_label.setStyleSheet("background:#111;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        vis_row.addWidget(self.video_label)

        self.glview = gl.GLViewWidget()
        self.glview.setFixedSize(480, 360)
        self.glview.opts["distance"] = 300
        grid = gl.GLGridItem()
        grid.scale(20, 20, 1)
        self.glview.addItem(grid)
        vis_row.addWidget(self.glview)

        right.addLayout(vis_row)

        # EMG plot
        self.emg_plot = pg.PlotWidget(title="EMG (full session)")
        self.emg_plot.setFixedHeight(180)
        self.emg_plot.showGrid(x=True, y=True, alpha=0.3)
        self.emg_plot.setLabel("bottom", "Time", units="s")
        self._emg_curves = [
            self.emg_plot.plot(pen=pg.intColor(ch, hues=8)) for ch in range(8)
        ]
        self._playhead = pg.InfiniteLine(
            pos=0, angle=90, movable=False, pen=pg.mkPen("w", width=2)
        )
        self.emg_plot.addItem(self._playhead)
        self.emg_plot.scene().sigMouseClicked.connect(self._on_emg_click)
        right.addWidget(self.emg_plot)

        # playback controls
        ctrl = QtWidgets.QHBoxLayout()
        ctrl.setSpacing(8)

        self.btn_skip_back = QtWidgets.QPushButton("◀◀")
        self.btn_skip_back.setFixedWidth(50)
        self.btn_skip_back.clicked.connect(lambda: self._seek(self._t - 5.0))
        ctrl.addWidget(self.btn_skip_back)

        self.btn_play = QtWidgets.QPushButton("▶")
        self.btn_play.setFixedWidth(50)
        self.btn_play.clicked.connect(self._on_play_pause)
        ctrl.addWidget(self.btn_play)

        self.btn_fwd = QtWidgets.QPushButton("▶▶")
        self.btn_fwd.setFixedWidth(50)
        self.btn_fwd.clicked.connect(lambda: self._seek(self._t + 5.0))
        ctrl.addWidget(self.btn_fwd)

        self.scrub = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.scrub.setRange(0, 10000)
        self.scrub.sliderMoved.connect(self._on_scrub)
        ctrl.addWidget(self.scrub)

        self.lbl_time = QtWidgets.QLabel("0:00 / 0:00")
        self.lbl_time.setFixedWidth(110)
        ctrl.addWidget(self.lbl_time)

        right.addLayout(ctrl)
        root.addLayout(right)

    # ------------------------------------------------------------------
    # Session list
    # ------------------------------------------------------------------

    def _scan_sessions(self):
        self.session_tree.clear()
        if not self._sessions_dir.exists():
            return
        participant_dirs = sorted(
            [d for d in self._sessions_dir.iterdir() if d.is_dir()],
            key=lambda d: d.name.lower(),
        )
        for p_dir in participant_dirs:
            gesture_dirs = sorted(
                [d for d in p_dir.iterdir() if d.is_dir()],
                key=lambda d: d.name.lower(),
            )
            if not gesture_dirs:
                continue
            p_node = QtWidgets.QTreeWidgetItem(self.session_tree, [p_dir.name])
            p_node.setExpanded(True)
            font = p_node.font(0)
            font.setBold(True)
            p_node.setFont(0, font)
            for g_dir in gesture_dirs:
                session_dirs = sorted(
                    [d for d in g_dir.iterdir() if d.is_dir()],
                    key=lambda d: d.stat().st_mtime,
                    reverse=True,
                )
                if not session_dirs:
                    continue
                g_node = QtWidgets.QTreeWidgetItem(p_node, [g_dir.name])
                g_node.setExpanded(True)
                for s_dir in session_dirs:
                    hdf5 = next(s_dir.glob("*.hdf5"), None)
                    if hdf5 is None:
                        continue
                    child = QtWidgets.QTreeWidgetItem(g_node, [s_dir.name])
                    child.setData(0, QtCore.Qt.UserRole, str(hdf5))

    def refresh(self):
        current = self.session_tree.currentItem()
        current_path = current.data(0, QtCore.Qt.UserRole) if current else None
        self._scan_sessions()
        if current_path:
            it = self.session_tree.findItems("", QtCore.Qt.MatchContains | QtCore.Qt.MatchRecursive)
            for item in it:
                if item.data(0, QtCore.Qt.UserRole) == current_path:
                    self.session_tree.setCurrentItem(item)
                    break

    # ------------------------------------------------------------------
    # Session loading
    # ------------------------------------------------------------------

    def _on_session_selected(self, current, _previous):
        if current is None:
            return
        path = current.data(0, QtCore.Qt.UserRole)
        if path is None:
            return  # participant header node
        self._load_session(Path(path))

    def _load_session(self, hdf5_path: Path):
        self._play_timer.stop()
        self._playing = False
        self.btn_play.setText("▶")

        if self._cap:
            self._cap.release()
            self._cap = None

        try:
            with h5py.File(str(hdf5_path), "r") as f:
                g = f["emg2pose"]
                ts         = g["timeseries"][:]
                user       = g.attrs.get("user", "?")
                side       = g.attrs.get("side", "?")
                stage      = g.attrs.get("stage", "?")
                video_file            = g.attrs.get("video_file", "")
                video_file_annotated  = g.attrs.get("video_file_annotated", "")
                self._video_fps       = float(g.attrs.get("video_fps", 30.0))
        except Exception as e:
            self.lbl_header.setText(f"Error loading {hdf5_path.name}: {e}")
            return

        t_abs = ts["time"].astype(np.float64)
        self._hdf5_time   = t_abs - t_abs[0]
        self._hdf5_angles = ts["joint_angles"].astype(np.float32)
        emg_raw           = ts["emg"].astype(np.float32)
        n_samples, n_ch   = emg_raw.shape
        self._duration    = float(self._hdf5_time[-1])

        self.lbl_header.setText(
            f"{hdf5_path.stem}  ·  {user} · {side} · {stage}"
            f" · {int(self._duration)}s · {n_samples:,} samples"
        )

        # plot raw EMG with per-channel offset
        ch_range = float(np.percentile(np.abs(emg_raw), 95)) if emg_raw.size else 1.0
        offset_step = ch_range * 2.0 + 1e-4
        offsets = np.arange(n_ch, dtype=np.float32) * offset_step
        for ch in range(min(n_ch, 8)):
            self._emg_curves[ch].setData(self._hdf5_time, emg_raw[:, ch] + offsets[ch])
        for ch in range(n_ch, 8):
            self._emg_curves[ch].setData([], [])
        self.emg_plot.setXRange(0, self._duration, padding=0.01)

        # companion video — prefer annotated, fall back to raw
        for fname in [video_file_annotated, video_file]:
            if fname:
                vid_path = hdf5_path.parent / fname
                if vid_path.exists():
                    self._cap = cv2.VideoCapture(str(vid_path))
                    break

        # reset mesh
        if self._mesh_item is not None:
            self.glview.removeItem(self._mesh_item)
            self._mesh_item = None
            self._mesh_faces = None

        self._seek(0.0)

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def _on_play_pause(self):
        if self._hdf5_time is None:
            return
        self._playing = not self._playing
        if self._playing:
            self.btn_play.setText("⏸")
            self._play_timer.start()
        else:
            self.btn_play.setText("▶")
            self._play_timer.stop()

    def _on_tick(self):
        self._t += TICK_MS / 1000.0
        if self._t >= self._duration:
            self._t = self._duration
            self._playing = False
            self.btn_play.setText("▶")
            self._play_timer.stop()
        self._refresh_frame()

    def _seek(self, t: float):
        self._t = float(np.clip(t, 0.0, max(self._duration, 0.0)))
        self._refresh_frame()

    def _refresh_frame(self):
        t = self._t

        # video
        if self._cap is not None:
            frame_idx = int(t * self._video_fps)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = self._cap.read()
            if ok:
                rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
                pix  = QtGui.QPixmap.fromImage(qimg).scaled(
                    self.video_label.size(),
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                self.video_label.setPixmap(pix)

        # hand mesh (throttled)
        self._mesh_tick += 1
        if self._hdf5_time is not None and self._mesh_tick % MESH_UPDATE_EVERY == 0:
            row = int(np.clip(np.searchsorted(self._hdf5_time, t), 0, len(self._hdf5_time) - 1))
            self._update_hand_mesh(self._hdf5_angles[row])

        # playhead line
        self._playhead.setValue(t)

        # scrub bar
        if self._duration > 0:
            self.scrub.setValue(int(t / self._duration * 10000))

        # time label
        def fmt(s):
            return f"{int(s) // 60}:{int(s) % 60:02d}"
        self.lbl_time.setText(f"{fmt(t)} / {fmt(self._duration)}")

    def _on_scrub(self, val: int):
        self._seek(val / 10000.0 * self._duration)

    def _on_emg_click(self, event):
        if self._duration <= 0 or self._hdf5_time is None:
            return
        pos = self.emg_plot.plotItem.vb.mapSceneToView(event.scenePos())
        self._seek(pos.x())

    # ------------------------------------------------------------------
    # Hand mesh
    # ------------------------------------------------------------------

    def _update_hand_mesh(self, ja20: np.ndarray):
        hand_mesh = visualization.generate_hand_mesh_from_joint_angles(
            joint_angles=ja20, color="lightpink", flip=True, opacity=0.5,
        )
        verts = np.stack([
            np.asarray(hand_mesh.x, dtype=np.float32),
            np.asarray(hand_mesh.y, dtype=np.float32),
            np.asarray(hand_mesh.z, dtype=np.float32),
        ], axis=1)

        if self._mesh_faces is None:
            self._mesh_faces = np.stack([
                np.asarray(hand_mesh.i, dtype=np.int32),
                np.asarray(hand_mesh.j, dtype=np.int32),
                np.asarray(hand_mesh.k, dtype=np.int32),
            ], axis=1)

        if self._mesh_item is None:
            self._mesh_item = gl.GLMeshItem(
                vertexes=verts, faces=self._mesh_faces,
                smooth=True, drawEdges=True,
                color=QtGui.QColor(255, 182, 193, 200),
            )
            self.glview.addItem(self._mesh_item)
        else:
            self._mesh_item.setMeshData(vertexes=verts, faces=self._mesh_faces)

    # ------------------------------------------------------------------
    # Navigation / cleanup
    # ------------------------------------------------------------------

    def _on_back(self):
        self._play_timer.stop()
        self._playing = False
        self.btn_play.setText("▶")
        self.back_requested.emit()

    def hideEvent(self, event):
        self._play_timer.stop()
        self._playing = False
        self.btn_play.setText("▶")
        super().hideEvent(event)

    def closeEvent(self, event):
        self._play_timer.stop()
        if self._cap:
            self._cap.release()
        super().closeEvent(event)
