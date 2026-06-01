import os
import cv2
import h5py
import numpy as np
from pathlib import Path


SESSIONS_DIR = Path(__file__).parent.parent / "sessions"


def save_session(
    emg_x, emg_t_ns, angles_x, angles_t_ns,
    user, session, side, stage,
    dataset="custom",
    sample_rate=200.0,
    video_file="",
    video_file_annotated="",
    video_fps=0.0,
    handedness="",
    age=0,
    gender="",
) -> str | None:
    """
    Saves buffers in Emg2PoseSessionData HDF5 format.
    Returns the saved path, or None if data is insufficient.

    Schema:
      /emg2pose (group, attrs: session/user/side/stage/start/end/num_channels/sample_rate/dataset)
        /timeseries  (N,) compound dtype
            time          float64
            joint_angles  float32 (20,)
            emg           float32 (C,)
    """
    if len(angles_x) < 5:
        print("Not enough angle frames to save.")
        return None

    ang_x = np.asarray(angles_x,    dtype=np.float32)
    ang_t = np.asarray(angles_t_ns, dtype=np.int64)
    ang_x = ang_x[np.argsort(ang_t)];  ang_t = np.sort(ang_t)
    ang_t_s = ang_t.astype(np.float64) / 1e9

    if len(ang_t_s) < 2:
        print("Not enough angle timestamps to align.")
        return None

    has_emg = len(emg_x) >= 10
    if has_emg:
        emg_x = np.asarray(emg_x,    dtype=np.float32)
        emg_t = np.asarray(emg_t_ns, dtype=np.int64)
        emg_x = emg_x[np.argsort(emg_t)];  emg_t = np.sort(emg_t)
        emg_t_s = emg_t.astype(np.float64) / 1e9

        # nearest-neighbour: align angles onto EMG timeline
        idx          = np.clip(np.searchsorted(ang_t_s, emg_t_s, side="left"), 1, len(ang_t_s) - 1)
        left         = idx - 1
        choose_right = (ang_t_s[idx] - emg_t_s) < (emg_t_s - ang_t_s[left])
        angles_aligned = ang_x[np.where(choose_right, idx, left)].astype(np.float32)
    else:
        print("No sEMG data — saving with zero-filled EMG on angle timeline.")
        emg_t_s        = ang_t_s
        emg_x          = np.zeros((len(ang_t_s), 8), dtype=np.float32)
        angles_aligned  = ang_x

    N, C = emg_x.shape
    dt = np.dtype([
        ("time",         np.float64),
        ("joint_angles", np.float32, (20,)),
        ("emg",          np.float32, (C,)),
    ])
    ts = np.empty((N,), dtype=dt)
    ts["time"]         = emg_t_s
    ts["joint_angles"] = angles_aligned
    ts["emg"]          = emg_x

    session_dir = SESSIONS_DIR / str(user) / str(stage) / str(session)
    session_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(session_dir / f"{session}.hdf5")

    with h5py.File(out_path, "w") as f:
        g = f.create_group("emg2pose")
        g.create_dataset("timeseries", data=ts, compression="gzip", chunks=True, shuffle=True)
        g.attrs["session"]      = str(session)
        g.attrs["user"]         = str(user)
        g.attrs["side"]         = str(side)
        g.attrs["stage"]        = str(stage)
        g.attrs["start"]        = float(emg_t_s[0])
        g.attrs["end"]          = float(emg_t_s[-1])
        g.attrs["num_channels"] = int(C)
        g.attrs["sample_rate"]  = float(sample_rate)
        g.attrs["dataset"]      = str(dataset)
        g.attrs["video_file"]            = str(video_file)
        g.attrs["video_file_annotated"]  = str(video_file_annotated)
        g.attrs["video_fps"]             = float(video_fps)
        g.attrs["has_emg"]               = bool(has_emg)
        if handedness:
            g.attrs["handedness"] = str(handedness)
        if age:
            g.attrs["age"]        = int(age)
        if gender:
            g.attrs["gender"]     = str(gender)

    print("Saved:", out_path)
    return out_path


def remux_video(in_path: str, out_path: str, fps: float) -> bool:
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("[REMUX] Failed to open:", in_path)
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        print("[REMUX] Failed to open writer:", out_path)
        return False

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        n += 1

    cap.release()
    writer.release()
    print(f"[REMUX] {n} frames @ {fps:.2f} fps -> {out_path}")
    return True
