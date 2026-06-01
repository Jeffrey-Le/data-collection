# Improvement Plan — Professor Feedback

## ✅ 1. Record raw video without MediaPipe overlay

**Problem:** `self.drawer.draw_landmarks(frame, ...)` mutates `frame` in-place before it is written to the video file, so the saved MP4 contains the skeleton overlay.

**Fix:** Split into two frames — write the raw frame to disk, display the annotated frame in the UI.

**Files:** `recorder/app.py` — `_process_frame()`

---

## ✅ 2. Save both raw and annotated video

**Fix:** Two `cv2.VideoWriter` instances per recording — `capture_<ts>.mp4` (raw) and `capture_<ts>_annotated.mp4` (with landmarks). Both remuxed and stored in HDF5 attrs.

**Files:** `recorder/app.py` — `_init_video_writer()`, `_process_frame()`, `_stop_recording()`, `_discard_recording()`; `recorder/session.py`

---

## ✅ 2b. Review page shows annotated video

**Fix:** `_load_session()` reads `video_file_annotated` attr first, falls back to `video_file`.

**Files:** `recorder/review.py` — `_load_session()`

---

## ✅ 3. Correct hand mesh to right hand

**Fix:** Changed `flip=False` → `flip=True` in both recording and review pages.

**Files:** `recorder/app.py`, `recorder/review.py` — `_update_hand_mesh()`

---

## ⬜ 4. Colour EMG channels by activation threshold

**Problem:** All 8 EMG channels are plotted in the same colour with no indicator of whether the signal is active or just noise.

**Plan:**

- Define `EMG_ACTIVE_THRESHOLD = 50.0`.
- Per channel, compute rolling max over last ~10 samples.
- Above threshold → normal colour; below → grey `#aaaaaa`.

**Files:** `recorder/app.py` — `_update_emg_plot()`

---

## ✅ 5. Slow down the protocol instructions

**Previous timing:** Short 6 s (3+3), Long 9 s (3+6) → 60 s active → 70 s total

**New timing:**

| Cycle | OPEN | GRASP AND HOLD | Total |
| ----- | ---- | -------------- | ----- |
| Short | 5 s  | 5 s            | 10 s  |
| Long  | 5 s  | 10 s           | 15 s  |

4×15 + 4×10 = **100 s active** → 5 s REST + 100 s + 5 s REST = **110 s total**

**Files:** `recorder/protocol.py` — `_LONG_OPEN`, `_LONG_GRASP`, `_SHORT_OPEN`, `_SHORT_GRASP`, `_ACTIVE_END`, `_TOTAL`

---

## ✅ 6. Graceful handling when Myo dongle is not found

**Fix:** `myo_worker` catches `ValueError`, puts `None` sentinel on queue. Main process detects it, shows `QMessageBox.warning`, sets `emg_available = False` and continues.

**Files:** `recorder/emg_worker.py`, `recorder/app.py` — `_drain_emg_queue()`

---

## ✅ 7. Save video and HDF5 even without sEMG data

**Fix:** `save_session()` no longer returns early when EMG is absent — fills with zeros on the angle timeline. Writes `has_emg = False` HDF5 attribute.

**Files:** `recorder/session.py` — `save_session()`

---

## ⬜ 8. Gesture reference images in phase card

**Plan:**

- Add image panel (`QLabel`) inside the phase card below the instruction text.
- Store images in `assets/gestures/<gesture>/<phase>.png`.
- Load via `QPixmap` on phase change; hide gracefully if file missing.

**Files:** `recorder/app.py` — `_build_controls_panel()`, `_update_phase_card()`; new `assets/` folder

---

## ✅ 9. Maximise instruction text, minimise distractions

**Fix:**

- `lbl_phase_instruction` → 64 px bold, centred, expands to fill card.
- `phase_card` → `Expanding` size policy.
- `lbl_phase_name` removed entirely.
- Timer, progress label shrunk to 10–11 px grey.
- Setup section auto-collapses on recording start, re-expands on stop/discard.

**Files:** `recorder/app.py` — `_build_controls_panel()`, `_reset_phase_card()`, `_update_phase_card()`, `_start_recording()`, `_stop_recording()`, `_discard_recording()`

---

## Implementation order

| Priority | Item                                             | Status                         |
| -------- | ------------------------------------------------ | ------------------------------ |
| 1        | Raw video (no overlay)                           | ✅ Done                        |
| 2        | Save both raw and annotated video                | ✅ Done                        |
| 2b       | Review page shows annotated video                | ✅ Done                        |
| 3        | Right hand mesh                                  | ✅ Done                        |
| 6        | Graceful dongle not found error                  | ✅ Done                        |
| 7        | Save without sEMG data                           | ✅ Done                        |
| 9        | Maximise instruction text, minimise distractions | ✅ Done                        |
| 4        | Colour EMG by threshold                          | ⬜ Pending                     |
| 5        | Slow down protocol                               | ✅ Done                        |
| 8        | Gesture reference images                         | ⬜ Pending (need image assets) |
