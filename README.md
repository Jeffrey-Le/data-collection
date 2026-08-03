# data-collection

Records synchronised **sEMG** (Myo armband, 8 channels, 200 Hz) and **hand joint angles** (webcam, 20 DOF) and saves them as HDF5 files in the `emg2pose` dataset format, with a companion MP4 video.

This branch provides two vision backends:

- **MediaPipe** — the original pipeline, launched with `python collect.py`.
- **WiLoR** — MANO-based 3D hand joints converted to the same 20-dimensional UmeTrack joint-angle representation, launched with `python collect_wilor.py`.

The WiLoR outputs are monocular, model-derived **pseudo-labels**. The saved target format remains the same as the original repository, but the pose-estimation method is different.

## Requirements

### Common

- Myo armband + USB Bluetooth dongle
- Webcam (index 0 by default; WiLoR mode can auto-discover other indices)
- Conda

### WiLoR backend

- A local checkout of [WiLoR](https://github.com/rolpotamias/WiLoR)
- WiLoR detector checkpoint: `detector.pt`
- WiLoR model checkpoint: `wilor_final.ckpt`
- MANO right-hand model: `MANO_RIGHT.pkl`

The model files are not included in this repository. `MANO_RIGHT.pkl` must be obtained under the MANO license.

Recommended layout:

```text
rob_emg/
├── data-collection/
└── WiLoR/
    ├── pretrained_models/
    │   ├── detector.pt
    │   └── wilor_final.ckpt
    └── mano_data/
        └── MANO_RIGHT.pkl
```

## Setup

The repository keeps the original MediaPipe environment and provides two WiLoR environment variants:

| File | Environment | Use case |
|------|-------------|----------|
| `environment.yml` | `data-collection` | Original MediaPipe pipeline |
| `environment-wilor.yml` | `data-collection-wilor` | Standard WiLoR setup on Linux or Windows with an NVIDIA GPU |
| `environment-wilor-mac.yml` | `data-collection-wilor-mac` | macOS WiLoR setup using the tested CPU path |

Create environments from the repository root so Conda can install the vendored `emg2pose` and UmeTrack packages.

### Original MediaPipe environment

```bash
conda env create -f environment.yml
conda activate data-collection
```

### Standard WiLoR environment

Use this environment on Linux or Windows systems with an NVIDIA GPU and compatible NVIDIA driver:

```bash
conda env create -f environment-wilor.yml
conda activate data-collection-wilor
```

Verify CUDA before launching:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

The expected result is `True` followed by the NVIDIA GPU name. CUDA is NVIDIA-only; systems with AMD graphics will not use this environment for GPU acceleration.

Run the WiLoR setup check:

```bash
WILOR_ROOT="../WiLoR" python check_wilor_setup.py
```

On Windows PowerShell, set environment variables with `$env:`:

```powershell
$env:WILOR_ROOT = "..\WiLoR"
python .\check_wilor_setup.py
```

### WiLoR environment on macOS

The macOS environment remains separate so the original MediaPipe setup and the standard CUDA setup are unaffected:

```bash
conda env create -f environment-wilor-mac.yml
conda activate data-collection-wilor-mac
```

Run the setup check before launching:

```bash
WILOR_ROOT="../WiLoR" python check_wilor_setup.py
```

On macOS, allow camera access for Terminal, iTerm, or the Python host under **System Settings → Privacy & Security → Camera**.

If an environment already exists, update it instead of recreating it:

```bash
conda env update -n data-collection-wilor-mac -f environment-wilor-mac.yml --prune
```

## Running

### Original MediaPipe backend

Plug in the Myo dongle first, then launch:

```bash
conda activate data-collection
python collect.py
```

### WiLoR backend on Linux or Windows

Use the standard WiLoR environment on a system with an NVIDIA GPU. Both platforms run the same `collect_wilor.py` application and save the same WiLoR-derived 20-angle UmeTrack labels.

Linux:

```bash
conda activate data-collection-wilor
WILOR_ROOT="../WiLoR" WILOR_DEVICE=cuda python collect_wilor.py
```

Windows PowerShell:

```powershell
conda activate data-collection-wilor
$env:WILOR_ROOT = "..\WiLoR"
$env:WILOR_DEVICE = "cuda"
python .\collect_wilor.py
```

For a vision-only test without a Myo armband, add `WILOR_DISABLE_EMG=1` on Linux or set `$env:WILOR_DISABLE_EMG = "1"` in PowerShell. Remove that variable before collecting training data.

The CUDA environment requires an NVIDIA GPU and a compatible NVIDIA driver. AMD graphics cannot run CUDA; on an AMD-only Windows or Linux system, use CPU mode or process the recordings on another supported machine.

### WiLoR backend on macOS

CPU mode is currently the reliable macOS path:

```bash
conda activate data-collection-wilor-mac
WILOR_ROOT="../WiLoR" WILOR_DEVICE=cpu python collect_wilor.py
```

Apple MPS is not currently recommended for this pipeline because the WiLoR/MANO path can terminate inside native PyTorch MPS operations rather than returning a recoverable Python exception.

For a camera and pose test without a Myo armband:

```bash
WILOR_ROOT="../WiLoR" \
WILOR_DEVICE=cpu \
WILOR_DISABLE_EMG=1 \
python collect_wilor.py
```

`WILOR_DISABLE_EMG=1` is for vision testing only. Do not use recordings from this mode as EMG training data.

The built-in Mac camera is sufficient. A RealSense camera is not required.

### WiLoR options

```bash
# Force a camera index
CAMERA_INDEX=0 python collect_wilor.py

# Corrected WiLoR → UmeTrack thumb convention (default)
WILOR_THUMB_CONVENTION=umetrack python collect_wilor.py

# Mirror the on-screen preview only; saved labels are unchanged
WILOR_PREVIEW_MIRROR=1 python collect_wilor.py

# Adjust the CPU-rendered mesh viewpoint
UMETRACK_VIEW_ELEVATION=24 \
UMETRACK_VIEW_AZIMUTH=42 \
python collect_wilor.py

# Adjust detection confidence or crop rescaling
WILOR_CONF=0.30 WILOR_RESCALE=2.0 python collect_wilor.py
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

This is the main data collection page. It includes:

- **Live webcam feed** — the participant's hand and the selected vision backend.
- **Hand mesh preview** — UmeTrack mesh reconstructed from the current 20-angle estimate.
- **Controls panel** — recording setup and real-time phase display.

In WiLoR mode, inference runs in a worker thread so the camera and user interface remain responsive. The raw WiLoR-derived angles are saved; smoothing is applied only to the on-screen mesh preview.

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

The current macOS-safe WiLoR viewer is CPU-rendered to avoid PyQtGraph and `pyrender` OpenGL-context failures. Its viewpoint can be configured through the `UMETRACK_VIEW_*` environment variables above.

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

Both backends save the same 20-dimensional target shape:

```text
MediaPipe: RGB → landmarks → 20 UmeTrack angles
WiLoR:     RGB → hand detection → MANO 3D joints → 20 UmeTrack angles
```

The WiLoR conversion uses a corrected thumb CMC convention. Validate handedness and thumb motion before collecting final training data.

---

## File structure

```
data-collection/
├── collect.py              # original MediaPipe entry point
├── collect_wilor.py        # WiLoR entry point; reuses the original MainWindow
├── check_wilor_setup.py    # validates WiLoR paths, checkpoints, MANO, and device
├── environment.yml             # original MediaPipe environment
├── environment-wilor.yml       # standard NVIDIA/CUDA WiLoR environment
├── environment-wilor-mac.yml   # macOS CPU WiLoR environment
├── recorder/
│   ├── app.py              # original MediaPipe RecordingPage
│   ├── app_wilor.py        # WiLoR RecordingPage and CPU mesh preview
│   ├── wilor_backend.py    # WiLoR inference and 20-angle conversion
│   ├── protocol.py         # phase_from_elapsed(), ROUTINES
│   ├── session.py          # save_session() → HDF5 + MP4
│   ├── review.py           # original ReviewPage
│   ├── review_wilor.py     # macOS-safe no-OpenGL ReviewPage
│   ├── emg_worker.py       # Myo EMG subprocess
│   └── pages/
│       ├── landing.py      # LandingPage
│       └── participant.py  # ParticipantInfoPage
├── kinematics/
│   ├── landmark2angle.py   # original MediaPipe angle conversion + smoothing helpers
│   └── angles.py           # angle primitives
├── emg2pose/               # vendored emg2pose (Meta) + UmeTrack
└── sessions/               # recorded data (gitignored)
```

## WiLoR implementation notes

- `collect.py` and `recorder/app.py` remain available for the original MediaPipe path.
- `collect_wilor.py` substitutes `RecordingPage` and `ReviewPage` at launch without changing the original entry point.
- WiLoR loads with `init_renderer=False`; its internal `pyrender` renderer is not created.
- The live and review meshes are CPU-rendered to avoid OpenGL-context crashes seen on macOS.
- Raw angles are stored without display smoothing.
- Camera discovery supports macOS AVFoundation, Linux V4L2, and Windows DirectShow/MSMF.
- WiLoR failures are written to `wilor_error.log`.

## Validation before data collection

Before collecting training data, verify:

1. The Myo connects and the saved HDF5 contains nonzero 8-channel EMG.
2. `joint_angles` has shape `(N, 20)`.
3. Pose and EMG timestamps are monotonic and correctly aligned.
4. Thumb opposition/abduction, MCP flexion, and IP flexion move in the expected directions.
5. The selected left/right hand agrees with the detected hand.
6. The MP4 and HDF5 filenames refer to the same recording.
7. Vision-only sessions created with `WILOR_DISABLE_EMG=1` are not used for EMG training.

## Dependencies note

| Package | Version | Reason pinned |
|---------|---------|---------------|
| mediapipe | 0.10.21 | Original backend; newer versions removed the `solutions` API |
| opencv-contrib-python-headless | 4.10.0.84 | Avoids loading a second Qt plugin stack into the PyQt application |
| numpy | 1.26.4 | Compatible with the tested PyTorch 2.0 and MediaPipe stack |
| torch | 2.0.1 | Matches the tested WiLoR checkpoint and Lightning stack |
| torchvision | 0.15.2 | Compatible with PyTorch 2.0.1 |
| pytorch-lightning | 2.0.9 | Compatible with the tested WiLoR checkpoint loader |
| ultralytics | 8.1.34 | Hand detector used before WiLoR inference |

## Known limitations

- The standard WiLoR environment requires an NVIDIA GPU for CUDA acceleration.
- WiLoR inference is slow on a Mac CPU.
- Apple MPS currently crashes in the WiLoR/MANO path on the tested setup.
- The macOS-safe CPU mesh preview does not currently provide the original PyQtGraph drag-to-rotate interaction.
- WiLoR, MANO, and detector checkpoint files are not distributed with this repository.
- WiLoR labels are monocular pseudo-labels and should be validated before use as EMG supervision.
