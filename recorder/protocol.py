import random

_REST_DUR   = 5.0
_ACTIVE_END = 97.0   # active phase ends at 97 s (5 + 92)
_TOTAL      = 102.0  # 97 + 5 s final rest

_LONG_OPEN  = 5.0
_LONG_GRASP = 8.0    # long cycle = 13 s
_SHORT_OPEN = 5.0
_SHORT_GRASP = 5.0   # short cycle = 10 s
# 4 long + 4 short = 4×15 + 4×10 = 100 s active


class Protocol:
    """
    One trial: 5 s REST → 8 randomised cycles (4 long + 4 short) → 5 s REST → STOP.

    Long  cycle  9 s: OPEN 4 s + GRASP AND HOLD 5 s
    Short cycle  6 s: OPEN 3 s + GRASP AND HOLD 3 s
    """

    def __init__(self):
        labels = ["long"] * 4 + ["short"] * 4
        random.shuffle(labels)
        self.cycle_sequence = labels
        self._segments = self._build_segments()

    def _build_segments(self):
        segments = []
        t = _REST_DUR
        for label in self.cycle_sequence:
            if label == "long":
                open_dur, grasp_dur = _LONG_OPEN, _LONG_GRASP
            else:
                open_dur, grasp_dur = _SHORT_OPEN, _SHORT_GRASP
            segments.append({
                "t_start":     t,
                "t_open_end":  t + open_dur,
                "t_cycle_end": t + open_dur + grasp_dur,
                "open_dur":    open_dur,
                "grasp_dur":   grasp_dur,
            })
            t += open_dur + grasp_dur
        return segments

    def phase_at(self, t: float) -> tuple:
        """
        Returns (phase_key, action_text, hint_text, seconds_to_next_change, phase_duration).
        """
        if t < _REST_DUR:
            return ("REST0", "REST BASELINE", "Relax",
                    _REST_DUR - t, _REST_DUR)

        if t >= _TOTAL:
            return ("STOP", "STOP RECORDING", "Done",  0.0, 1.0)

        if t >= _ACTIVE_END:
            return ("REST1", "REST BASELINE", "Relax",
                    _TOTAL - t, _REST_DUR)

        for seg in self._segments:
            if t < seg["t_cycle_end"]:
                if t < seg["t_open_end"]:
                    return ("OPEN", "OPEN HAND", "Open hand",
                            seg["t_open_end"] - t, seg["open_dur"])
                return ("GRASP", "GRASP AND HOLD", "Grasp and hold",
                        seg["t_cycle_end"] - t, seg["grasp_dur"])

        return ("REST1", "REST BASELINE", "Relax",
                _TOTAL - t, _REST_DUR)
