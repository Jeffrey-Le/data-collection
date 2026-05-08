# data-collection

Records synchronised **sEMG** (Myo dongle, 8 channels, 200 Hz) and **hand joint angles** (webcam + MediaPipe, 20 DOF) and saves them as HDF5 files in the `emg2pose` dataset format.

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

**2. Install emg2pose and UmeTrack** (vendored in this repo, installed as editable so UmeTrack's internal imports resolve correctly)

```bash
pip install -e ./emg2pose
pip install -e ./emg2pose/emg2pose/UmeTrack
```

## Running

```bash
conda activate data-collection
python collect.py
```

Plug in the Myo dongle before launching. The app connects to the dongle on startup — if it fails to connect, restart with the dongle plugged in.

## Recording protocol

Once you click **Start Recording**, the session runs automatically for 70 seconds:

| Time | Phase | Instruction |
|------|-------|-------------|
| 0–10 s | REST | Hand relaxed, no movement |
| 10–60 s | OPEN / CLOSE cycle | Repeating 7 s cycle: open (2 s) → close to grasp (2 s) → hold (1 s) → open (2 s) |
| 60–70 s | REST | Hand flat, relaxed |
| 70 s | AUTO-STOP | Session saved automatically |

A beep sounds on each phase change. The current phase and countdown are shown in the control panel.

## Output

Sessions are saved to `C:\Users\kaich\Desktop\dexemg\new_data\` as `session_<timestamp>_<side>.hdf5`.

Each file follows the `Emg2PoseSessionData` schema:

```
/emg2pose          (group)
    attrs: session, user, side, stage, start, end, num_channels, sample_rate, dataset
    /timeseries    (compound dtype, N rows at EMG rate)
        time          float64
        joint_angles  float32 (20,)
        emg           float32 (8,)
```

Joint angles are aligned to the EMG timeline via nearest-neighbour interpolation. A video of the session (`<session>.mp4`) is saved alongside the HDF5.

## File structure

```
data-collection/
├── collect.py          # main app
├── landmark2angle.py   # MediaPipe landmarks → 20-DOF joint angles (with smoothing)
├── angles.py           # angle primitives used by landmark2angle
├── environment.yml     # conda environment spec
├── emg2pose/           # vendored emg2pose package (Meta, for hand mesh visualisation)
│   └── emg2pose/
│       └── UmeTrack/   # vendored UmeTrack (forward kinematics)
└── sessions/           # intended output directory (app currently writes to dexemg/new_data)
```

## Dependencies note

| Package | Version | Reason pinned |
|---------|---------|---------------|
| mediapipe | 0.10.21 | Newer versions removed the `solutions` API |
| opencv-python | 4.10.0.84 | Must stay below 4.13 to be compatible with numpy < 2 (mediapipe constraint) |
| torch | CPU build | Only needed for `emg2pose.visualization` forward kinematics; no GPU required |
