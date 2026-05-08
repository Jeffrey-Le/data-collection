# Workflow Design: Multi-Page Application

## Proposed Page Flow

```
┌─────────────┐
│   Landing   │──── Start New Session ──────────────────────────────┐
│    Page     │                                                      │
│             │──── Review Old Sessions ──────────────────────────┐ │
└─────────────┘                                                    │ │
      ▲                                                            │ │
      │ Finish Session                                             │ │
      │                                                            ▼ │
      │                                               ┌────────────────────┐
      │                                               │   Review Window    │
      │                                               │  (session browser) │
      │                                               └────────────────────┘
      │
      │                                                            ▼
      │                                    ┌────────────────────────────────┐
      │                                    │   Participant Info + Consent   │
      │                                    │                                │
      │                                    │  Name: [              ]        │
      │                                    │  Date of birth: [     ]        │
      │                                    │  Handedness: ● Right ○ Left    │
      │                                    │                                │
      │                                    │  ☐ I consent to ...            │
      │                                    │                                │
      │                                    │         [ Begin ]              │
      │                                    └─────────────┬──────────────────┘
      │                                                  │
      │                                                  ▼
      │                                    ┌────────────────────────────────┐
      │                                    │   Recording Page               │
      │                                    │   (repeated per recording)     │
      │                                    │                                │
      │                                    │  Recording 3 of 18             │
      │                                    │  ─────────────────────         │
      │                                    │  Gesture set  [ OpenClose ▾]   │
      │                                    │  Hand side    ● Left ○ Right   │
      │                                    │  Session label [ session_... ] │
      │                                    │                                │
      │                                    │  [ camera ] [ mesh ] [ emg ]   │
      │                                    │  Phase: OPEN HAND  (1.4 s)     │
      │                                    │                                │
      │                                    │  [ Start Recording ]           │
      │                                    │                                │
      │                                    │         [ Finish Session ]     │
      └────────────────────────────────────┘                               │
                                                                            │
                                           ─────────────────────────────────┘
```

---

## Pages

### 1. Landing Page

The only page the researcher sees on launch. Minimal — just two clearly labelled buttons.

- **Start New Session** — navigates to the Participant Info page
- **Review Old Sessions** — opens the session browser (can be a separate window or a dedicated page)

No other controls. The tool should feel focused, not like a dashboard.

---

### 2. Participant Info + Consent

Collected once per participant, not per recording. Fields:

| Field | Notes |
|-------|-------|
| Participant name / ID | Free text |
| Date of birth or age | For anonymisation |
| Handedness | Default: Right |
| Dominant hand affected? | Relevant for clinical studies |
| Consent checkbox | Must be checked to proceed |

The **Begin** button is disabled until consent is checked. On confirm, this data is attached to every recording in the session as HDF5 attributes.

---

### 3. Recording Page

This page is visited once per recording (typically 18 recordings per session). It combines:

**Per-recording metadata form** (at the top or in a sidebar):
- Gesture set (dropdown)
- Hand side (left / right radio)
- Session label (auto-generated, editable)

**Live recording panels** (the 2×2 grid from the current design):
- Camera feed with landmarks
- 3D hand mesh
- Live EMG plot
- Controls + phase timer

**Session progress** (e.g. "Recording 3 of 18") is shown persistently so the researcher always knows where they are.

**Finish Session** button — always visible but styled as a secondary action to avoid accidental clicks. Navigates back to the Landing page after confirmation.

---

### 4. Review Window

Can be either a full page (navigated to from Landing) or a separate window. Full page is cleaner for the researcher's focus; separate window allows reviewing while recording is live. Current design uses a separate non-modal window — this is reasonable to keep.

---

## On Having a Navigation Bar

**Short answer: No — do not add a persistent navigation bar.**

Here is why:

**The flow is intentionally linear and sequential.** Landing → consent → record × N → finish. This is not a free-roaming application where the researcher needs to jump between arbitrary sections at will. A nav bar implies freedom of movement that does not match the actual workflow, and would add visual noise to a tool that demands focus during recording.

**The recording page needs full attention.** When a subject is performing hand gestures, the researcher should not be distracted by navigation affordances. The screen should show only what is directly relevant to the current recording.

**It would encourage the wrong use pattern.** If the researcher can freely navigate away from the recording page mid-recording, it creates ambiguity about whether a recording is in progress. The current design makes this state unambiguous through the button turning red and the phase timer running visibly.

**What to use instead:**

| Need | Better solution |
|------|----------------|
| Know where you are | Progress indicator: "Recording 3 of 18" |
| Go back to landing | "Finish Session" button (with confirmation dialog) |
| Switch to review | Open review as a separate window — it does not interrupt the recording state |
| Know which participant | Persistent small header showing participant name |

A **step indicator** at the top (Landing → Info → Recording) would add useful spatial orientation without the overhead of a full nav bar. It should be read-only — clicking steps to navigate backwards mid-session should not be allowed.

---

## Implementation Approach

`QStackedWidget` with one widget per page:

```
QStackedWidget
  ├─ index 0  LandingPage
  ├─ index 1  ParticipantInfoPage
  └─ index 2  RecordingPage
```

Each page emits signals when navigation should happen (e.g. `consent_confirmed`, `session_finished`). The top-level widget listens and calls `setCurrentIndex()`. This keeps pages decoupled — no page needs a reference to another.

The Review window stays as a separate `QDialog` launched from both the landing page and (optionally) the recording page toolbar.
