"""Play the wind with the laptop touchpad.

The mapping is a pure function, so it can be tested without a device:

    .venv/bin/python -m wind_organ.touchpad     # self-test
"""

EDGE_MARGIN = 0.05  # part of the pad, at each edge, that counts as the edge itself


def normalize_axis(value: float, lo: float, hi: float, invert: bool = False) -> float:
    """Raw axis value to 0..1. A finger can't really reach the last millimetres of
    the pad, so the margins at each edge already give 0 and 1. invert: ABS_Y grows
    downward on a touchpad, and we want 1 at the top."""
    span = hi - lo
    if span <= 0:
        return 0.0
    x = (value - lo) / span
    x = (x - EDGE_MARGIN) / (1.0 - 2.0 * EDGE_MARGIN)
    x = max(0.0, min(1.0, x))
    return 1.0 - x if invert else x


def pad_to_controls(x: float, y: float, touching: bool, floor: float) -> tuple[float, float]:
    """Finger position to (pitch, level), both 0..1 like Player.pitch and Player.level.

    x and y are 0..1, y = 1 is the top of the pad. floor is the quietest level, on
    the same scale as --floor (before LEVEL_CURVE). A lifted finger gives the same
    as the bottom of the pad. x does nothing for now: to map a knob on it later,
    use x where the controls are applied."""
    if not touching:
        return 0.0, floor
    return y, floor + (1.0 - floor) * y


if __name__ == "__main__":
    def close(a, b):
        return abs(a - b) < 1e-9

    checks = {
        "bottom of the pad is the floor, low pitch": pad_to_controls(0.5, 0.0, True, 0.4) == (0.0, 0.4),
        "top of the pad is full, high pitch": pad_to_controls(0.5, 1.0, True, 0.4) == (1.0, 1.0),
        "middle of the pad": all(map(close, pad_to_controls(0.5, 0.5, True, 0.4), (0.5, 0.7))),
        "lifted finger is the floor, wherever it was": pad_to_controls(0.9, 0.9, False, 0.4) == (0.0, 0.4),
        "x does nothing": all(pad_to_controls(x, 0.3, True, 0.4) == pad_to_controls(0.0, 0.3, True, 0.4)
                              for x in (0.0, 0.25, 1.0)),
        "axis: low end": normalize_axis(0, 0, 1000) == 0.0,
        "axis: high end": normalize_axis(1000, 0, 1000) == 1.0,
        "axis: middle": close(normalize_axis(500, 0, 1000), 0.5),
        "axis: inside the margin is the edge": normalize_axis(40, 0, 1000) == 0.0
        and normalize_axis(960, 0, 1000) == 1.0,
        "axis: out of the range clamps": normalize_axis(-50, 0, 1000) == 0.0
        and normalize_axis(1050, 0, 1000) == 1.0,
        "axis: lo above 0": close(normalize_axis(1500, 1000, 2000), 0.5),
        "axis: invert, small raw value is the top": normalize_axis(0, 0, 1000, invert=True) == 1.0
        and normalize_axis(1000, 0, 1000, invert=True) == 0.0,
        "axis: empty range does not divide by 0": normalize_axis(5, 5, 5) == 0.0,
    }
    for name, good in checks.items():
        print(f"{'ok  ' if good else 'FAIL'} {name}")
    raise SystemExit(0 if all(checks.values()) else 1)
