import os
import time
import multiprocessing as mp
import numpy as np
import cv2

from pathlib import Path
from PyQt5 import QtCore, QtGui, QtWidgets
import mediapipe as mp_hands_lib
import pyqtgraph.opengl as gl
import pyqtgraph as pg
import emg2pose.visualization as visualization

from kinematics import landmark2angle
from recorder.emg_worker import myo_worker
from recorder.protocol import Protocol
from recorder.session import save_session, remux_video, SESSIONS_DIR

ASSETS_DIR = Path(__file__).parent.parent / "assets"


GESTURE_SETS = [
    "Grasp",
    "Index Pick",
    "Index Press",
]

# (background, text, progress-bar chunk) per phase
PHASE_COLORS = {
    "REST0": ("#e8f5e9", "#2e7d32", "#4caf50"),
    "REST1": ("#e8f5e9", "#2e7d32", "#4caf50"),
    "OPEN":  ("#e3f2fd", "#1565c0", "#2196f3"),
    "GRASP": ("#fff3e0", "#bf360c", "#ff9800"),
    "STOP":  ("#f5f5f5", "#616161", "#9e9e9e"),
}



class RecordingPage(QtWidgets.QWidget):
    session_finished = QtCore.pyqtSignal()
    recording_saved  = QtCore.pyqtSignal()
    review_requested = QtCore.pyqtSignal()

    def __init__(self, cam_index=4, fps=21.1):
        super().__init__()
        self.fps = fps

        self.participant_info  = {}
        self.recording_count   = 0

        self.stage       = GESTURE_SETS[0]
        self.side        = "left"
        self._protocol   = None
        self.session     = ""
        self.dataset     = "custom"
        self.sample_rate = 200.0

        self._init_camera(cam_index)
        self._init_mediapipe()
        self._init_state()
        self._build_ui()
        self._start_emg()

    # ------------------------------------------------------------------
    # Public API (called from MainWindow)
    # ------------------------------------------------------------------

    def set_participant(self, info: dict):
        self.participant_info = info
        self.recording_count  = 0
        self._update_progress_label()
        self._refresh_session_label()

    def reset_for_new_session(self):
        self.participant_info = {}
        self.recording_count  = 0
        self._update_progress_label()
        self._refresh_session_label()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_camera(self, cam_index=4):
        index = int(os.environ.get("CAMERA_INDEX", cam_index))

        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open RGB camera /dev/video{index}")

        # RealSense RGB endpoint /dev/video4 supports YUYV at 640x480, 30 FPS.
        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"YUYV"),
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cam_index = index

        # Warm up the RealSense color stream.
        frame = None
        for _ in range(30):
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                break

        if frame is None:
            self.cap.release()
            self.cap = None
            raise RuntimeError(
                f"/dev/video{index} opened but did not return RGB frames"
            )

        print(
            f"[VISION] RealSense RGB camera /dev/video{index}: "
            f"{frame.shape[1]}x{frame.shape[0]}"
        )

        self.video_writer = None
        self.video_path = None
        self.video_file = ""
        self.video_writer_annotated = None
        self.video_path_annotated = None
        self.video_file_annotated = ""
        self.video_frame_count = 0
        self.video_start_time = None

    def _init_mediapipe(self):
        self.hands = mp_hands_lib.solutions.hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
            max_num_hands=1,
            model_complexity=1,
        )
        self.drawer      = mp_hands_lib.solutions.drawing_utils
        self.smoother    = landmark2angle.RobustAngleSmoother(alpha=0.8, max_jump=0.1)
        self.lm_smoother = landmark2angle.LandmarkEMASmootherRobust(alpha=0.2, max_step=0.2)

    def _init_state(self):
        self.is_recording      = False
        self.record_start_time = None
        self._last_phase_key   = None

        self.angles_x    = []
        self.angles_t_ns = []
        self.emg_x       = []
        self.emg_t_ns    = []

        self.emg_fs              = 200
        self.emg_window_s        = 5.0
        self.emg_plot_fps        = 30
        self.emg_plot_downsample = 2
        self.emg_offsets         = np.arange(8, dtype=np.float32) * 300.0
        self.emg_gain            = 1.0

        buf_len = int(self.emg_window_s * self.emg_fs)
        self._emg_buf       = np.zeros((buf_len, 8), dtype=np.float32)
        self._emg_buf_len   = buf_len
        self._emg_buf_n     = 0
        self._emg_buf_write = 0

        self._mesh_item         = None
        self._mesh_faces        = None
        self._mesh_tick         = 0
        self._mesh_update_every = 2

        self.emg_q         = mp.Queue()
        self.emg_proc      = None
        self.emg_available = True

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        step_bar = QtWidgets.QLabel("Step 2 of 2 — Recording")
        step_bar.setStyleSheet(
            "font-size:12px; color:#888; padding:6px 16px;"
            "background:#f5f5f5; border-bottom:1px solid #ddd;"
        )
        outer.addWidget(step_bar)

        grid_w = QtWidgets.QWidget()
        root   = QtWidgets.QGridLayout(grid_w)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)

        root.addWidget(self._build_camera_panel(),   0, 0)
        root.addWidget(self._build_mesh_panel(),     0, 1)
        root.addWidget(self._build_emg_panel(),      1, 0)
        root.addWidget(self._build_controls_panel(), 1, 1)

        for i in range(2):
            root.setColumnStretch(i, 1)
            root.setRowStretch(i, 1)

        # centre the grid horizontally with proportional side margins
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.addStretch(1)
        body.addWidget(grid_w, 8)
        body.addStretch(1)
        outer.addLayout(body, 1)

        self._camera_timer = QtCore.QTimer()
        self._camera_timer.timeout.connect(self.on_frame)
        self._camera_timer.start(int(1000 / self.fps))

        self._record_timer = QtCore.QTimer()
        self._record_timer.setInterval(100)
        self._record_timer.timeout.connect(self._update_timer)

        self._emg_drain_timer = QtCore.QTimer()
        self._emg_drain_timer.setInterval(5)
        self._emg_drain_timer.timeout.connect(self._drain_emg_queue)

        self._emg_plot_timer = QtCore.QTimer()
        self._emg_plot_timer.timeout.connect(self._update_emg_plot)
        self._emg_plot_timer.start(int(1000 / self.emg_plot_fps))

    def _build_camera_panel(self):
        self.camera_view = QtWidgets.QLabel()
        self.camera_view.setMinimumSize(320, 240)
        self.camera_view.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.camera_view.setAlignment(QtCore.Qt.AlignCenter)
        self.camera_view.setStyleSheet("background:#111;")
        return self.camera_view

    def _build_mesh_panel(self):
        self.glview = gl.GLViewWidget()
        self.glview.setMinimumSize(320, 240)
        self.glview.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.glview.opts["distance"] = 300
        grid = gl.GLGridItem()
        grid.scale(20, 20, 1)
        self.glview.addItem(grid)
        return self.glview

    def _build_emg_panel(self):
        self.emg_plot = pg.PlotWidget(title="Live sEMG (RAW) — 8 channels")
        self.emg_plot.setMinimumSize(320, 240)
        self.emg_plot.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.emg_plot.showGrid(x=True, y=True, alpha=0.3)
        self.emg_plot.setLabel("bottom", "Time", units="s")
        self.emg_plot.setLabel("left", "Amplitude (offset per channel)")
        self.emg_plot.addLegend()

        self._emg_raw_curves = []
        for ch in range(8):
            self._emg_raw_curves.append(
                self.emg_plot.plot(pen=pg.mkPen(width=1), name=f"Ch {ch+1}")
            )
        return self.emg_plot

    def _build_controls_panel(self):
        frame = QtWidgets.QFrame()
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        frame.setMinimumSize(320, 240)
        frame.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )

        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # session progress
        self.lbl_progress = QtWidgets.QLabel("Recording 0 of 18")
        self.lbl_progress.setStyleSheet("font-size:10px; color:#aaa;")
        layout.addWidget(self.lbl_progress)

        self.setup_body = QtWidgets.QWidget()
        rec_form = QtWidgets.QFormLayout(self.setup_body)
        rec_form.setContentsMargins(4, 8, 4, 8)
        rec_form.setSpacing(16)
        rec_form.setLabelAlignment(QtCore.Qt.AlignRight)

        label_style = "font-size:16px;"
        widget_style = "font-size:16px;"

        self.combo_gesture = QtWidgets.QComboBox()
        self.combo_gesture.addItems(GESTURE_SETS)
        self.combo_gesture.setFixedHeight(40)
        self.combo_gesture.setStyleSheet(widget_style)
        self.combo_gesture.currentIndexChanged.connect(self._refresh_session_label)
        lbl_gesture = QtWidgets.QLabel("Gesture set")
        lbl_gesture.setStyleSheet(label_style)
        rec_form.addRow(lbl_gesture, self.combo_gesture)

        side_w = QtWidgets.QWidget()
        side_l = QtWidgets.QHBoxLayout(side_w)
        side_l.setContentsMargins(0, 0, 0, 0)
        side_l.setSpacing(16)
        self.radio_rec_left  = QtWidgets.QRadioButton("Left")
        self.radio_rec_right = QtWidgets.QRadioButton("Right")
        self.radio_rec_left.setStyleSheet(widget_style)
        self.radio_rec_right.setStyleSheet(widget_style)
        self.radio_rec_left.setChecked(True)
        side_l.addWidget(self.radio_rec_left)
        side_l.addWidget(self.radio_rec_right)
        side_l.addStretch()
        self.radio_rec_left.toggled.connect(self._refresh_session_label)
        lbl_side = QtWidgets.QLabel("Hand side")
        lbl_side.setStyleSheet(label_style)
        rec_form.addRow(lbl_side, side_w)

        self.field_session_label = QtWidgets.QLineEdit()
        self.field_session_label.setPlaceholderText("auto-generated")
        self.field_session_label.setFixedHeight(40)
        self.field_session_label.setStyleSheet(widget_style)
        lbl_session = QtWidgets.QLabel("Session label")
        lbl_session.setStyleSheet(label_style)
        rec_form.addRow(lbl_session, self.field_session_label)

        self.btn_start = QtWidgets.QPushButton("Start Recording")
        self.btn_start.setFixedHeight(56)
        self.btn_start.setStyleSheet("font-weight:bold; font-size:18px;")
        self.btn_start.clicked.connect(self.toggle_recording)
        layout.addWidget(self.setup_body)
        layout.addWidget(self.btn_start)
        self._refresh_session_label()

        # status + timer


        self.lbl_timer = QtWidgets.QLabel("00:00.0")
        self.lbl_timer.setStyleSheet("font-size:11px; color:#aaa;")
        layout.addWidget(self.lbl_timer)

        # phase card — expands to fill available height
        self.phase_card = QtWidgets.QFrame()
        self.phase_card.setStyleSheet(
            "QFrame { background:#f5f5f5; border-radius:8px; border:none; }"
        )
        self.phase_card.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        card_l = QtWidgets.QVBoxLayout(self.phase_card)
        card_l.setContentsMargins(16, 16, 16, 16)
        card_l.setSpacing(8)

        card_l.addStretch(1)

        self.lbl_phase_instruction = QtWidgets.QLabel("")
        self.lbl_phase_instruction.setStyleSheet("font-size:60px; font-weight:bold; color:#333;")
        self.lbl_phase_instruction.setWordWrap(True)
        self.lbl_phase_instruction.setAlignment(QtCore.Qt.AlignCenter)
        card_l.addWidget(self.lbl_phase_instruction)

        self.lbl_phase_image = QtWidgets.QLabel()
        self.lbl_phase_image.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_phase_image.setMaximumHeight(200)
        self.lbl_phase_image.setVisible(False)
        card_l.addWidget(self.lbl_phase_image)

        card_l.addStretch(1)

        self.bar_row_widget = QtWidgets.QWidget()
        bar_row = QtWidgets.QHBoxLayout(self.bar_row_widget)
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.setSpacing(8)

        self.phase_bar = QtWidgets.QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)
        self.phase_bar.setTextVisible(False)
        self.phase_bar.setFixedHeight(6)
        self.phase_bar.setStyleSheet(
            "QProgressBar { background:rgba(0,0,0,0.1); border:none; border-radius:3px; }"
            "QProgressBar::chunk { background:#9e9e9e; border-radius:3px; }"
        )
        bar_row.addWidget(self.phase_bar)

        self.lbl_phase_time = QtWidgets.QLabel("")
        self.lbl_phase_time.setStyleSheet("font-size:11px; color:#888;")
        self.lbl_phase_time.setFixedWidth(36)
        self.lbl_phase_time.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        bar_row.addWidget(self.lbl_phase_time)

        card_l.addWidget(self.bar_row_widget)
        layout.addWidget(self.phase_card)

        # start/stop below the phase card
        rec_btn_row = QtWidgets.QHBoxLayout()
        rec_btn_row.setSpacing(6)

        self.btn_record = QtWidgets.QPushButton("Stop & Save")
        self.btn_record.setFixedHeight(44)
        self.btn_record.clicked.connect(self.toggle_recording)
        rec_btn_row.addWidget(self.btn_record)

        self.btn_discard = QtWidgets.QPushButton("Discard")
        self.btn_discard.setFixedHeight(44)
        self.btn_discard.setStyleSheet("color:#d32f2f; font-size:12px;")
        self.btn_discard.setVisible(False)
        self.btn_discard.clicked.connect(self._discard_recording)
        rec_btn_row.addWidget(self.btn_discard)

        layout.addLayout(rec_btn_row)

        layout.addStretch(1)

        # tips — visible only when not recording
        self.lbl_tips = QtWidgets.QLabel(
            "Tips:\n"
            "• Keep forearm still for cleaner EMG"
        )
        self.lbl_tips.setWordWrap(True)
        self.lbl_tips.setStyleSheet("font-size:12px; color:#888;")
        layout.addWidget(self.lbl_tips)

        # small secondary buttons side by side
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)

        self.btn_review = QtWidgets.QPushButton("Review")
        self.btn_review.setFixedHeight(44)
        self.btn_review.setStyleSheet("font-size:16px;")
        self.btn_review.clicked.connect(self.review_requested)
        btn_row.addWidget(self.btn_review)

        self.btn_finish = QtWidgets.QPushButton("Finish Session")
        self.btn_finish.setFixedHeight(44)
        self.btn_finish.setStyleSheet("font-size:16px;")
        self.btn_finish.clicked.connect(self._on_finish_session)
        btn_row.addWidget(self.btn_finish)

        layout.addLayout(btn_row)

        self._set_recording_ui(False)  # initial idle state
        return frame

    # ------------------------------------------------------------------
    # Session label helpers
    # ------------------------------------------------------------------

    def _make_session_label(self) -> str:
        pid     = self.participant_info.get("participant_id", "p")
        gesture = self.combo_gesture.currentText()
        side    = "L" if self.radio_rec_left.isChecked() else "R"
        num     = self.recording_count + 1
        return f"{pid}_{gesture}_{side}_r{num:02d}_{int(time.time())}"

    def _refresh_session_label(self):
        self.field_session_label.setText(self._make_session_label())

    def _update_progress_label(self):
        self.lbl_progress.setText(f"Recording {self.recording_count} of 18")

    def _set_recording_ui(self, recording: bool):
        # shown only while recording
        self.phase_card.setVisible(recording)
        self.lbl_timer.setVisible(recording)
        self.btn_record.setVisible(recording)
        # shown only while not recording
        self.setup_body.setVisible(not recording)
        self.btn_start.setVisible(not recording)
        self.btn_review.setVisible(not recording)
        self.btn_finish.setVisible(not recording)
        # always hidden
        self.lbl_progress.setVisible(False)
        self.lbl_tips.setVisible(False)

    def _load_phase_image(self, phase_key: str):
        gesture = getattr(self, "stage", "")
        if phase_key in ("REST0", "REST1"):
            candidates = [ASSETS_DIR / "relax.png"]
        elif phase_key == "OPEN":
            candidates = [ASSETS_DIR / "open.png"]
        elif phase_key == "GRASP":
            candidates = [ASSETS_DIR / f"{gesture}.png"]
        else:
            self.lbl_phase_image.setVisible(False)
            return
        for path in candidates:
            if path.exists():
                pix = QtGui.QPixmap(str(path))
                self.lbl_phase_image.setPixmap(
                    pix.scaledToHeight(
                        min(200, pix.height()),
                        QtCore.Qt.SmoothTransformation,
                    )
                )
                self.lbl_phase_image.setVisible(True)
                return
        self.lbl_phase_image.setVisible(False)

    def _reset_phase_card(self):
        self.phase_card.setStyleSheet(
            "QFrame { background:#f5f5f5; border-radius:8px; border:none; }"
        )
        self.lbl_phase_instruction.setText("")
        self.lbl_phase_instruction.setStyleSheet("font-size:60px; font-weight:bold; color:#aaa;")
        self.lbl_phase_image.setVisible(False)
        self.phase_bar.setValue(0)
        self.phase_bar.setStyleSheet(
            "QProgressBar { background:rgba(0,0,0,0.1); border:none; border-radius:3px; }"
            "QProgressBar::chunk { background:#ccc; border-radius:3px; }"
        )
        self.lbl_phase_time.setText("")

    def _update_phase_card(self, phase_key: str, action: str, hint: str, t_next: float, duration: float):
        bg, text, bar_color = PHASE_COLORS.get(phase_key, ("#f5f5f5", "#333", "#9e9e9e"))
        self.phase_card.setStyleSheet(
            f"QFrame {{ background:{bg}; border-radius:8px; border:none; }}"
        )
        if phase_key == "GRASP":
            hint = f"{self.stage} and hold"
        self.lbl_phase_instruction.setText(hint)
        self.lbl_phase_instruction.setStyleSheet(
            f"font-size:60px; font-weight:bold; color:{text};"
        )
        if phase_key != getattr(self, "_last_phase_key", None):
            self._load_phase_image(phase_key)
        self.phase_bar.setValue(int(t_next / max(duration, 1e-6) * 1000))
        self.phase_bar.setStyleSheet(
            "QProgressBar { background:rgba(0,0,0,0.1); border:none; border-radius:3px; }"
            f"QProgressBar::chunk {{ background:{bar_color}; border-radius:3px; }}"
        )
        self.lbl_phase_time.setText(f"{t_next:.1f}s")

    # ------------------------------------------------------------------
    # EMG subprocess
    # ------------------------------------------------------------------

    def _start_emg(self):
        if os.environ.get("WILOR_DISABLE_EMG", "0") == "1":
            self.emg_proc = None
            print("[EMG] Disabled — MediaPipe vision-only mode")
            return

        self.emg_proc = mp.Process(
            target=myo_worker,
            args=(self.emg_q,),
        )
        self.emg_proc.start()
        self._emg_drain_timer.start()
        

    def _stop_emg(self):
        self._emg_drain_timer.stop()
        if self.emg_proc is not None:
            self.emg_proc.terminate()
            self.emg_proc.join()
            self.emg_proc = None

    def _drain_emg_queue(self):
        while not self.emg_q.empty():
            item = self.emg_q.get()

            if item is None:  # sentinel: dongle not found
                if self.emg_available:
                    self.emg_available = False
                    QtWidgets.QMessageBox.warning(
                        self, "Myo Dongle Not Found",
                        "The Myo dongle was not detected.\n\n"
                        "Recording will continue without sEMG data.\n"
                        "Plug in the dongle and restart to enable EMG.",
                    )
                continue

            t_ns, emg = item
            if self.is_recording:
                self.emg_t_ns.append(t_ns)
                self.emg_x.append(emg)

            emg_arr = np.asarray(emg, dtype=np.float32)
            if emg_arr.shape[0] != 8:
                continue

            self._emg_buf[self._emg_buf_write] = emg_arr
            self._emg_buf_write = (self._emg_buf_write + 1) % self._emg_buf_len
            self._emg_buf_n = min(self._emg_buf_n + 1, self._emg_buf_len)


    # ------------------------------------------------------------------
    # EMG live plot
    # ------------------------------------------------------------------

    def _update_emg_plot(self):
        if self._emg_buf_n < 2:
            return

        n, end = self._emg_buf_n, self._emg_buf_write
        start  = (end - n) % self._emg_buf_len
        y = (
            self._emg_buf[start:end]
            if start < end
            else np.vstack([self._emg_buf[start:], self._emg_buf[:end]])
        )

        ds = max(1, self.emg_plot_downsample)
        y  = y[::ds]
        t  = np.arange(len(y), dtype=np.float32) * (ds / self.emg_fs)
        if t[-1] > self.emg_window_s:
            t = t - (t[-1] - self.emg_window_s)

        y_raw = y * self.emg_gain + self.emg_offsets[None, :]

        for ch in range(8):
            self._emg_raw_curves[ch].setData(t, y_raw[:, ch])

        self.emg_plot.setXRange(max(0, t[-1] - self.emg_window_s), t[-1], padding=0)

    # ------------------------------------------------------------------
    # 3D hand mesh
    # ------------------------------------------------------------------

    def _update_hand_mesh(self, ja20: np.ndarray):
        self._mesh_tick += 1
        if self._mesh_tick % self._mesh_update_every != 0:
            return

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
    # Camera loop
    # ------------------------------------------------------------------

    def on_frame(self):
        ok, frame = self.cap.read()

        if not ok or frame is None:
            print(
                f"[VISION] MediaPipe camera "
                f"{getattr(self, 'cam_index', '?')} frame read failed"
            )
            return

        frame   = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        angles20 = None
        if results.multi_hand_landmarks:
            lm  = results.multi_hand_landmarks[0]
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            angles20 = np.asarray(
                landmark2angle.compute_hand_angles(pts, smoother=None),
                dtype=np.float32,
            )

            display_angles20 = np.asarray(
                self.smoother(angles20),
                dtype=np.float32,
            )

            self._update_hand_mesh(display_angles20)

        if self.is_recording:
            if self.video_writer is None:
                self._init_video_writer(w, h)
            self.video_writer.write(frame)  # raw frame, no overlay
            self.video_frame_count += 1

        # draw landmarks after saving raw frame
        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            self.drawer.draw_landmarks(frame, lm, mp_hands_lib.solutions.hands.HAND_CONNECTIONS)

        if self.is_recording and self.video_writer_annotated:
            self.video_writer_annotated.write(frame)  # annotated frame

        if self.is_recording and angles20 is not None:
            self.angles_t_ns.append(time.perf_counter_ns())
            self.angles_x.append(angles20)

        self._display_frame(frame)

    def _init_video_writer(self, w: int, h: int):
        pid = self.participant_info.get("participant_id", "unknown")
        session_dir = SESSIONS_DIR / pid / self.stage / self.session
        session_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.video_file  = f"capture.mp4"
        self.video_path  = str(session_dir / self.video_file)
        self.video_writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, (w, h))

        self.video_file_annotated = f"capture_annotated.mp4"
        self.video_path_annotated = str(session_dir / self.video_file_annotated)
        self.video_writer_annotated = cv2.VideoWriter(self.video_path_annotated, fourcc, self.fps, (w, h))

    def _display_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        pix  = QtGui.QPixmap.fromImage(qimg).scaled(
            self.camera_view.size(), QtCore.Qt.KeepAspectRatio
        )
        self.camera_view.setPixmap(pix)

    # ------------------------------------------------------------------
    # Recording control
    # ------------------------------------------------------------------

    def toggle_recording(self):
        if not self.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        self.stage   = self.combo_gesture.currentText()
        self.side    = "left" if self.radio_rec_left.isChecked() else "right"
        self.session = self.field_session_label.text().strip() or self._make_session_label()
        self.video_file = ""

        self.is_recording      = True
        self.record_start_time = time.perf_counter()
        self.video_start_time  = time.perf_counter()
        self.video_frame_count = 0
        self.video_path        = None
        self._last_phase_key   = None

        self.angles_x.clear();  self.angles_t_ns.clear()
        self.emg_x.clear();     self.emg_t_ns.clear()

        self._protocol = Protocol()
        self._set_recording_ui(True)
        self.combo_gesture.setEnabled(False)
        self.radio_rec_left.setEnabled(False)
        self.radio_rec_right.setEnabled(False)
        self.field_session_label.setEnabled(False)

        self.btn_record.setStyleSheet("background-color:#d32f2f; color:white; font-weight:bold;")
        self.btn_discard.setVisible(True)
        self._update_phase_card("REST0", "REST BASELINE", "Relax", 5.0, 5.0)
        self._record_timer.start()

    def _stop_recording(self):
        self._record_timer.stop()
        self._drain_emg_queue()  # final drain while is_recording=True
        self.is_recording = False

        self.btn_record.setText("Start Recording")
        self.btn_record.setStyleSheet("")
        self.btn_discard.setVisible(False)
        self._set_recording_ui(False)

        self.combo_gesture.setEnabled(True)
        self.radio_rec_left.setEnabled(True)
        self.radio_rec_right.setEnabled(True)
        self.field_session_label.setEnabled(True)
        self.btn_finish.setEnabled(True)

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        if self.video_writer_annotated:
            self.video_writer_annotated.release()
            self.video_writer_annotated = None

        eff_fps = 0.0
        if self.video_path and self.video_start_time is not None:
            dur     = time.perf_counter() - self.video_start_time
            eff_fps = self.video_frame_count / max(dur, 1e-6)
            print(f"[VIDEO] {self.video_frame_count} frames, {dur:.1f}s, {eff_fps:.2f} fps")
            for path in [self.video_path, self.video_path_annotated]:
                if path and os.path.exists(path):
                    remux_path = path.replace(".mp4", "_remux.mp4")
                    if remux_video(path, remux_path, eff_fps):
                        os.replace(remux_path, path)

        save_session(
            emg_x=self.emg_x,
            emg_t_ns=self.emg_t_ns,
            angles_x=self.angles_x,
            angles_t_ns=self.angles_t_ns,
            user=self.participant_info.get("participant_id", "unknown"),
            session=self.session,
            side=self.side,
            stage=self.stage,
            dataset=self.dataset,
            sample_rate=self.sample_rate,
            video_file=self.video_file,
            video_file_annotated=self.video_file_annotated,
            video_fps=eff_fps,
            handedness=self.participant_info.get("handedness", ""),
            age=self.participant_info.get("age", 0),
            gender=self.participant_info.get("gender", ""),
        )

        self.recording_count += 1
        self._update_progress_label()
        self._refresh_session_label()
        self.record_start_time = None
        self.lbl_timer.setText("00:00.0")
        self._reset_phase_card()
        self.recording_saved.emit()

    def _discard_recording(self):
        self._record_timer.stop()
        self._drain_emg_queue()
        self.is_recording = False

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        if self.video_writer_annotated:
            self.video_writer_annotated.release()
            self.video_writer_annotated = None
        for path in [self.video_path, self.video_path_annotated]:
            if path and os.path.exists(path):
                os.remove(path)

        self.emg_x.clear();     self.emg_t_ns.clear()
        self.angles_x.clear();  self.angles_t_ns.clear()

        self.btn_record.setText("Start Recording")
        self.btn_record.setStyleSheet("")
        self.btn_discard.setVisible(False)
        self._set_recording_ui(False)
        self.combo_gesture.setEnabled(True)
        self.radio_rec_left.setEnabled(True)
        self.radio_rec_right.setEnabled(True)
        self.field_session_label.setEnabled(True)
        self.btn_finish.setEnabled(True)
        self.record_start_time = None
        self.lbl_timer.setText("00:00.0")
        self._reset_phase_card()

    # ------------------------------------------------------------------
    # Finish session
    # ------------------------------------------------------------------

    def _on_finish_session(self):
        pid   = self.participant_info.get("participant_id", "participant")
        reply = QtWidgets.QMessageBox.question(
            self,
            "Finish Session",
            f"End session for {pid}?\n{self.recording_count} recording(s) saved.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if reply == QtWidgets.QMessageBox.Yes:
            self.session_finished.emit()

    # ------------------------------------------------------------------
    # Timer / phase
    # ------------------------------------------------------------------

    def _update_timer(self):
        if self.record_start_time is None:
            return

        elapsed = time.perf_counter() - self.record_start_time
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        tenths  = int((elapsed % 1) * 10)
        self.lbl_timer.setText(f"{minutes:02d}:{seconds:02d}.{tenths}")

        phase_key, action, hint, t_next, duration = self._protocol.phase_at(elapsed)
        self._update_phase_card(phase_key, action, hint, t_next, duration)

        if phase_key != self._last_phase_key:
            self._last_phase_key = phase_key
            QtWidgets.QApplication.beep()

        if phase_key == "STOP" and self.is_recording:
            QtCore.QTimer.singleShot(0, self.toggle_recording)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        try:
            self.is_recording = False
            self._stop_emg()
            if self.cap:
                self.cap.release()
        finally:
            super().closeEvent(event)
