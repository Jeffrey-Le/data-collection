"""
Migrate sessions/ from flat gesture folders to per-session subfolders.

Before: sessions/<participant>/<gesture>/session.hdf5 + capture_<ts>.mp4
After:  sessions/<participant>/<gesture>/<session>/session.hdf5 + capture.mp4
"""

import shutil
import h5py
from pathlib import Path

SESSIONS_DIR = Path(__file__).parent / "sessions"


def migrate():
    moved = 0
    skipped = 0

    for hdf5_path in sorted(SESSIONS_DIR.glob("*/*/*.hdf5")):
        gesture_dir = hdf5_path.parent
        session_name = hdf5_path.stem
        session_dir = gesture_dir / session_name

        if session_dir.exists():
            print(f"[SKIP] already migrated: {hdf5_path.relative_to(SESSIONS_DIR)}")
            skipped += 1
            continue

        # read video filenames from HDF5 attrs
        video_file = ""
        video_file_annotated = ""
        try:
            with h5py.File(str(hdf5_path), "r") as f:
                g = f["emg2pose"]
                video_file = g.attrs.get("video_file", "")
                video_file_annotated = g.attrs.get("video_file_annotated", "")
        except Exception as e:
            print(f"[WARN] could not read {hdf5_path.name}: {e}")

        session_dir.mkdir(parents=True, exist_ok=True)

        # move HDF5
        shutil.move(str(hdf5_path), str(session_dir / hdf5_path.name))
        print(f"[MOVE] {hdf5_path.name} -> {session_dir.relative_to(SESSIONS_DIR)}/")

        # move companion videos
        for fname in [video_file, video_file_annotated]:
            if not fname:
                continue
            src = gesture_dir / fname
            if src.exists():
                # rename to canonical names
                if "annotated" in fname:
                    dst_name = "capture_annotated.mp4"
                else:
                    dst_name = "capture.mp4"
                shutil.move(str(src), str(session_dir / dst_name))
                print(f"[MOVE] {fname} -> {session_dir.relative_to(SESSIONS_DIR)}/{dst_name}")
            else:
                print(f"[WARN] video not found: {fname}")

        moved += 1

    print(f"\nDone. {moved} sessions migrated, {skipped} already up to date.")


if __name__ == "__main__":
    migrate()
