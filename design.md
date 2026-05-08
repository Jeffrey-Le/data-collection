# Design: sEMG + Hand-Angle Data Collection Tool

## 1. Purpose

A desktop application for collecting synchronised forearm sEMG signals (8-channel Myo armband) and hand joint-angle estimates (webcam + MediaPipe) during structured gesture protocols. Each recording session is saved as a single HDF5 file alongside a companion video for later review and model training.

---

## 2. Package Structure

```
collect.py                  ← entry point (launch only)
recorder/
    app.py                  ← main window (RecorderApp)
    dialogs.py              ← SessionSetupDialog
    review.py               ← ReviewWindow
    session.py              ← HDF5 save + video remux
    emg_worker.py           ← Myo subprocess
    protocol.py             ← gesture phase schedule
kinematics/
    landmark2angle.py       ← MediaPipe → 20 DOF angles
    angles.py               ← angle computation primitives
emg2pose/                   ← vendored Meta package
    visualization.py        ← hand mesh generation (UmeTrack)
sessions/                   ← output folder (created at runtime)
```

---

## 3. Component Roles

| Component | Responsibility |
|-----------|---------------|
| `RecorderApp` | Top-level Qt widget; owns camera loop, mesh display, live EMG plot, controls panel |
| `SessionSetupDialog` | Modal form shown before each recording; collects participant metadata |
| `ReviewWindow` | Non-modal browser for all saved sessions; video + mesh + EMG playback |
| `myo_worker` | Separate OS process; streams raw 8-ch EMG samples into a `multiprocessing.Queue` |
| `phase_from_elapsed` | Stateless function; maps elapsed seconds → current gesture phase and hint text |
| `save_session` | Aligns EMG and angle timelines, writes compound-dtype HDF5 |
| `remux_video` | Re-encodes the raw capture at the measured effective FPS so video duration matches real time |
| `landmark2angle` | Converts 21 MediaPipe landmarks → 20 joint angles with EMA smoothing |
| `visualization` | Runs UmeTrack forward kinematics to produce a triangle mesh from joint angles |

---

## 4. Data Pipeline

### 4.1 EMG stream

```
Myo armband (Bluetooth)
  └─ pyomyo (RAW mode, 200 Hz, 8 channels)
       └─ myo_worker  [separate OS process]
            └─ mp.Queue  →  RecorderApp._drain_emg_queue  (5 ms timer)
                 ├─ live ring buffer  →  EMG plot (30 fps update)
                 └─ recording buffers  (emg_x, emg_t_ns)
```

### 4.2 Vision stream

```
Webcam
  └─ cv2.VideoCapture  (target ~21 fps)
       └─ RecorderApp.on_frame  (QTimer)
            ├─ MediaPipe Hands  →  21 landmarks
            │    └─ landmark2angle  →  20 DOF joint angles
            │         ├─ _update_hand_mesh  (throttled, every 2 frames)
            │         └─ recording buffer  (angles_x, angles_t_ns)
            ├─ draw landmarks on frame
            ├─ cv2.VideoWriter  (raw capture, while recording)
            └─ display frame in camera panel
```

### 4.3 Save pipeline (on stop)

```
Stop recording
  ├─ drain remaining EMG queue
  ├─ release cv2.VideoWriter
  ├─ measure effective FPS  =  frame_count / elapsed_wall_time
  ├─ remux_video  →  re-encode MP4 at effective FPS  (overwrites raw file)
  └─ save_session
       ├─ sort both buffers by timestamp
       ├─ convert ns timestamps → seconds
       ├─ nearest-neighbour align: map angle frames onto EMG timeline
       └─ write HDF5  (see §6)
```

---

## 5. Gesture Protocol

Each recording session runs a fixed 70-second schedule. The phase engine is stateless — it maps elapsed time to the current instruction with no mutable state.

```
 0 s ──────────── 10 s    REST BASELINE   (hand relaxed, no movement)
10 s ──┐
       │  repeating 7-second cycle (× ~7 until 60 s):
       │    0–2 s   OPEN HAND      (spread fingers wide)
       │    2–4 s   CLOSE TO GRASP (curl to loose fist)
       │    4–5 s   HOLD GRASP     (maintain)
       │    5–7 s   OPEN HAND      (spread again)
       └──────────── 60 s
60 s ──────────── 70 s    REST BASELINE   (hand flat, relaxed)
70 s              STOP    (auto-stops recording)
```

- A system beep fires on every phase transition.
- The controls panel shows the current phase name, instruction text, and countdown to next transition.
- Auto-stop at 70 s triggers `toggle_recording()` on the Qt main thread.

---

## 6. HDF5 Schema

```
/emg2pose  (group)
│
├── attrs
│     session        string   session label (e.g. "session_1746_left")
│     user           string   participant ID
│     side           string   "left" | "right"
│     stage          string   gesture set name
│     start          float64  Unix time of first EMG sample (seconds)
│     end            float64  Unix time of last EMG sample
│     num_channels   int      8
│     sample_rate    float64  200.0
│     dataset        string   "custom"
│     video_file     string   companion MP4 basename
│     video_fps      float64  effective FPS after remux
│
└── timeseries  (N,) compound dtype
      time          float64        wall-clock seconds (EMG timeline)
      joint_angles  float32 (20,)  angle per DOF, aligned to EMG timeline
      emg           float32 (8,)   raw sEMG sample
```

N equals the number of EMG samples (~14 000 for a 70 s session at 200 Hz). Joint angles are nearest-neighbour interpolated from the vision timeline onto the EMG timeline at save time.

---

## 7. Main Window Layout

```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│   Camera feed       │   3D hand mesh      │
│   (landmarks drawn) │   (live, ~10 fps)   │
│   640 × 480         │   640 × 480         │
│                     │                     │
├─────────────────────┼─────────────────────┤
│                     │  Controls           │
│   Live sEMG plot    │  ─────────────────  │
│   8 ch raw + env    │  [ Start Recording ]│
│   5-second window   │  Status: Idle       │
│   640 × 480         │  00:00.0            │
│                     │  Phase: —           │
│                     │  (phase hint)       │
│                     │                     │
│                     │  [ Review Sessions ]│
│                     │                     │
│                     │  Tips               │
└─────────────────────┴─────────────────────┘
```

The EMG panel shows both the raw waveform and an EMA envelope for each channel, offset vertically by channel index.

---

## 8. Recording Workflow

```
User clicks "Start Recording"
  └─ SessionSetupDialog (modal)
       ├─ Cancel  →  nothing happens
       └─ Start   →  metadata stored on RecorderApp
                       └─ _start_recording()
                            ├─ clear all buffers
                            ├─ start record timer (100 ms → phase updates)
                            └─ button becomes "Stop & Save" (red)

Recording in progress
  ├─ Camera loop: capture frames, detect hand, append to angle buffer, write to video
  ├─ EMG drain: pull samples from queue, append to EMG buffer
  ├─ Phase timer: update UI labels, beep on transitions, auto-stop at 70 s
  └─ Plot timer: refresh live EMG display at 30 fps

User clicks "Stop & Save"  (or auto-stop at 70 s)
  └─ _stop_recording()
       ├─ stop timers
       ├─ drain remaining EMG samples
       ├─ release video writer
       ├─ remux video at effective FPS
       ├─ save HDF5
       ├─ status → "Saved. Idle."
       └─ if Review window is open → refresh session list
```

---

## 9. Session Setup Dialog

A modal dialog that blocks the start of recording until the user confirms or cancels.

```
┌─────────────────────────────────────────┐
│         New Recording Session           │
├─────────────────────────────────────────┤
│  Participant ID   [ kaich             ] │
│  Hand side        ● Left   ○ Right      │
│  Session label    [ session_1746_left ] │
│  Gesture set      [ OpenClose        ▾] │
│                                         │
│         [ Cancel ]       [ Start ]      │
└─────────────────────────────────────────┘
```

- Session label auto-updates when the hand-side selection changes.
- Gesture set options: OpenClose, PinchGrasp, ThumbsUpDownThumbRotationSCWCWP, FingerIndividuation.
- Cancel leaves the app in Idle state with no buffers cleared.

---

## 10. Session Review Window

A non-modal window (camera and live EMG keep running). Scans `sessions/*.hdf5` on open and after each new save.

```
┌────────────────┬─────────────────────────────────────────────────────┐
│ Sessions       │  session_1746_left                                   │
│ ─────────────  │  kaich · left · OpenClose · 70s · 14 000 samples    │
│ session_1746…  ├───────────────────────┬─────────────────────────────┤
│ session_1743…  │  Video (480×360)      │  3D Hand Mesh (480×360)     │
│ session_1740…  │  (frame at playhead,  │  (mesh at playhead,         │
│ session_1738…  │   landmarks drawn)    │   ~10 fps update)           │
│                ├───────────────────────┴─────────────────────────────┤
│                │  EMG envelope — full session, 8 channels             │
│                │  ┌──────────────────────────────────────────────┐   │
│                │  │                       |  ← playhead          │   │
│                │  └──────────────────────────────────────────────┘   │
│                ├──────────────────────────────────────────────────────┤
│                │  ◀◀   ▶ / ⏸   ▶▶     [══════|═══════]   0:23       │
└────────────────┴──────────────────────────────────────────────────────┘
```

### Playback synchronisation

Both the video and the HDF5 timeseries share a common zero point (start of recording). At any playhead position `t`:

- **Video frame** — derived from `t × video_fps` (stored in HDF5 attrs after remux)
- **HDF5 row** — binary search on the relative time array
- **Hand mesh** — rendered from the joint angles at the found HDF5 row

### Controls

| Control | Behaviour |
|---------|-----------|
| ▶ / ⏸ | Toggle playback at ~30 fps |
| ◀◀ / ▶▶ | Jump ±5 seconds |
| Scrub slider | Seek to any position (0 → full duration) |
| Click on EMG plot | Seek to clicked time |
| Session list click | Load selected session |

---

## 11. Threading Model

| Thread / Process | What runs there |
|------------------|----------------|
| Qt main thread | UI, camera loop, EMG drain timer, plot updates, mesh updates |
| EMG worker process | Myo USB polling loop; puts `(timestamp_ns, [8 floats])` into `mp.Queue` |

The EMG worker is a separate OS process (not a thread) because pyomyo uses a blocking loop. The queue is drained on the main thread every 5 ms, keeping UI responsiveness while guaranteeing no sample is dropped. No locks are needed — `mp.Queue` is thread/process safe.

---

## 12. Output Files

For each session two files are written to `sessions/`:

| File | Contents |
|------|----------|
| `{session_label}.hdf5` | Aligned timeseries (EMG + joint angles), all session metadata |
| `capture_{timestamp}.mp4` | Webcam video with MediaPipe landmarks drawn, at effective FPS |

The HDF5 `video_file` attribute stores the MP4 basename so the review window can locate it without hardcoded paths.
