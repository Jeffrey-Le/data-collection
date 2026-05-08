ROUTINES = ["Short Hold", "Long Hold"]

_REST = 5.0       # opening and closing rest duration (same for both routines)
_OPEN = 5.0       # open-hand duration (same for both routines)
_ACTIVE_END = 60.0


def phase_from_elapsed(t: float, routine: str = "Short Hold") -> tuple:
    """
    Returns (phase_key, action_text, hint_text, seconds_to_next_change, phase_duration).

    Short Hold cycle (10 s): OPEN(5) → GRASP AND HOLD(5)
    Long Hold cycle  (15 s): OPEN(5) → GRASP AND HOLD(10)
    """
    grasp_dur = 10.0 if routine == "Long Hold" else 5.0
    cycle     = _OPEN + grasp_dur
    stop_t    = _ACTIVE_END + _REST

    if t < _REST:
        return ("REST0", "REST BASELINE",  "Hand relaxed, no movement",        _REST - t,     _REST)
    if _ACTIVE_END <= t < stop_t:
        return ("REST1", "REST BASELINE",  "Hand flat on table, relaxed",       stop_t - t,    _REST)
    if t >= stop_t:
        return ("STOP",  "STOP RECORDING", "Auto-stopping…",                    0.0,           1.0)

    cycle_t = (t - _REST) % cycle
    if cycle_t < _OPEN:
        return ("OPEN",  "OPEN HAND",      "Spread fingers wide, hold",          _OPEN - cycle_t,      _OPEN)
    return     ("GRASP", "GRASP AND HOLD", "Curl fingers and maintain grasp",    cycle - cycle_t,      grasp_dur)
