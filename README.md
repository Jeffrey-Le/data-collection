# data-collection

Records synchronised **sEMG** (Myo armband, 8 channels, 200 Hz) and **hand joint angles** (webcam + MediaPipe, 20 DOF) and saves them as HDF5 files in the `emg2pose` dataset format, with a companion MP4 video.

## Requirements

- Myo armband + USB Bluetooth dongle
- Webcam (index 0 by default)
- Conda

## Setup

**1. Create the environment**

```bash
conda env create -f environment.yml
conda activate data-collection
```

**2. Install emg2pose and UmeTrack** (vendored in this repo)

```bash
pip install -e ./emg2pose
pip install -e ./emg2pose/emg2pose/UmeTrack
```

## Running

Plug in the Myo dongle first, then launch:

```bash
conda activate data-collection
python collect.py
```

The app opens fullscreen. The Myo connects automatically on startup — if it fails, restart with the dongle plugged in.

---

## Workflow

### 1. Landing page

Two buttons:

- **Start New Session** — begins the participant intake flow.
- **Review Old Sessions** — opens the session browser without starting a new recording.

### 2. Participant Information

Fill in the participant's details before any recording begins:

| Field | Notes |
|-------|-------|
| Participant ID | Short identifier, e.g. `P001`. Used in all filenames for this session. |
| Age | Integer, 18–99. |
| Dominant hand | Left or Right. |
| Consent | Must be checked before proceeding. |

Click **Begin Session →** to continue.

### 3. Recording

This is the main data collection page. It is split into two halves:

- **Left** — live webcam feed showing the participant's hand.
- **Right** — controls panel and real-time phase display.

#### Before recording

Use the **Recording Setup** section (collapsible) to configure each trial:

| Setting | Options |
|---------|---------|
| Routine | Short Hold (5 s grasp) or Long Hold (10 s grasp) |
| Gesture | Grasp · Index Pick · Index Press |
| Hand | Left or Right |
| Rep # | Trial number within this gesture/session |

#### During recording

Click **Start Recording**. The app runs a fixed 70-second protocol automatically — no interaction needed during the trial:

| Time | Phase | What to do |
|------|-------|------------|
| 0–5 s | REST BASELINE | Hand relaxed on table, no movement |
| 5–65 s | OPEN / GRASP cycle | Follow the on-screen instruction (see routines below) |
| 65–70 s | REST BASELINE | Hand flat on table, relaxed |
| 70 s | AUTO-STOP | Recording saves automatically |

The phase card in the control panel shows the current instruction, a colour-coded background, and a countdown bar. You can also click **Stop & Save** at any time to end early.

#### Routines

| Routine | Cycle length | OPEN phase | GRASP AND HOLD phase |
|---------|-------------|------------|----------------------|
| Short Hold | 10 s | 5 s — spread fingers wide | 5 s — curl and hold |
| Long Hold | 15 s | 5 s — spread fingers wide | 10 s — curl and hold |

#### After each recording

Two small buttons appear once the recording is saved:

- **Review Sessions** — jump to the session browser to check the just-saved file, then return.
- **Finish Session** — ends the session for this participant and returns to the landing page.

To record another repetition or a different gesture, simply change the settings in Recording Setup and click **Start Recording** again.

### 4. Review

Browse all saved sessions from the left-hand list (most recent first). Selecting a session loads:

- **Video** — webcam recording, playable in sync.
- **3D hand mesh** — joint angles rendered as a skinned hand model.
- **EMG envelope** — all 8 channels plotted for the full session.

Use the playback controls to play/pause, skip ±5 s, scrub the timeline, or click directly on the EMG plot to jump to a time point. Press **← Back** to return to wherever you came from (landing or recording page).

---

## Gesture sets

| Gesture | Description |
|---------|-------------|
| Grasp | Full-hand power grasp — curl all fingers and thumb around an imaginary object |
| Index Pick | Precision pinch — bring index fingertip to thumb tip and lift |
| Index Press | Index fingertip press — extend index finger and press down as if pushing a button |

---

## Output

Sessions are saved to `sessions/` as:

```
<participant>_<gesture>_<routine>_<side>_r<nn>_<timestamp>.hdf5
<participant>_<gesture>_<routine>_<side>_r<nn>_<timestamp>.mp4
```

Each HDF5 file follows the `Emg2PoseSessionData` schema:

```
/emg2pose          (group)
    attrs: session, user, side, stage, start, end,
           num_channels, sample_rate, dataset,
           video_file, video_fps, handedness, age
    /timeseries    (compound dtype, N rows at EMG rate)
        time          float64
        joint_angles  float32 (20,)
        emg           float32 (8,)
```

Joint angles are aligned to the EMG timeline via nearest-neighbour interpolation.

---

## File structure

```
data-collection/
├── collect.py              # entry point — MainWindow (QStackedWidget)
├── environment.yml
├── recorder/
│   ├── app.py              # RecordingPage
│   ├── protocol.py         # phase_from_elapsed(), ROUTINES
│   ├── session.py          # save_session() → HDF5 + MP4
│   ├── review.py           # ReviewPage
│   ├── emg_worker.py       # Myo EMG subprocess
│   └── pages/
│       ├── landing.py      # LandingPage
│       └── participant.py  # ParticipantInfoPage
├── kinematics/
│   ├── landmark2angle.py   # MediaPipe landmarks → 20-DOF joint angles
│   └── angles.py           # angle primitives
├── emg2pose/               # vendored emg2pose (Meta) + UmeTrack
└── sessions/               # recorded data (gitignored)
```

## Dependencies note

| Package | Version | Reason pinned |
|---------|---------|---------------|
| mediapipe | 0.10.21 | Newer versions removed the `solutions` API |
| opencv-python | 4.10.0.84 | Must stay below 4.13 (numpy < 2 constraint from mediapipe) |
| torch | CPU build | Only needed for `emg2pose.visualization` forward kinematics |
