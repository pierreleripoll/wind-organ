"""Play the wind with the laptop touchpad.

The mapping is a pure function, so it can be tested without a device:

    .venv/bin/python -m wind_organ.touchpad     # self-test
"""

EDGE_MARGIN = 0.05  # part of the pad, at each edge, that counts as the edge itself

# Linux event codes (linux/input-event-codes.h), they never change. Written here
# so this part can run and be tested without evdev.
EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SYN_REPORT = 0
ABS_X, ABS_Y = 0, 1
BTN_TOOL_PEN, BTN_TOOL_FINGER, BTN_TOUCH = 0x140, 0x145, 0x14a
INPUT_PROP_DIRECT = 1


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


def is_touchpad(capabilities: dict, props: list) -> bool:
    """Is this device a touchpad? capabilities is evdev's capabilities(absinfo=False),
    props is its input_props(). A TrackPoint or a mouse has no absolute axes. A
    touchscreen is "direct": the finger points at the screen itself. A drawing
    tablet can have finger touch too, but it has a pen."""
    abs_axes = capabilities.get(EV_ABS, [])
    keys = capabilities.get(EV_KEY, [])
    return (ABS_X in abs_axes and ABS_Y in abs_axes
            and BTN_TOUCH in keys and BTN_TOOL_FINGER in keys
            and BTN_TOOL_PEN not in keys
            and INPUT_PROP_DIRECT not in props)


class PadState:
    """The finger, from the raw events of the device. x and y are 0..1, y = 1 is
    the top of the pad. Pure: no device, no thread.

    The events come in frames that end with SYN_REPORT, so a new touch sets its
    position and BTN_TOUCH in the same frame. feed() says when a frame is complete:
    read the state only then, or a touch starts at the old position.

    With two fingers, ABS_X and ABS_Y stay on the first one, and BTN_TOUCH stays on
    until the last one lifts. So there is no multitouch to handle here."""

    def __init__(self, x_range: tuple[int, int], y_range: tuple[int, int],
                 raw_x: int = 0, raw_y: int = 0):
        self.x_range = x_range
        self.y_range = y_range
        # The kernel only sends a value when it changes, so start from the current one.
        self.raw_x = raw_x
        self.raw_y = raw_y
        self.touching = False

    def feed(self, ev_type: int, code: int, value: int) -> bool:
        """Take one event. True when a frame just ended."""
        if ev_type == EV_ABS and code == ABS_X:
            self.raw_x = value
        elif ev_type == EV_ABS and code == ABS_Y:
            self.raw_y = value
        elif ev_type == EV_KEY and code == BTN_TOUCH:
            self.touching = value != 0
        elif ev_type == EV_SYN and code == SYN_REPORT:
            return True
        return False

    @property
    def x(self) -> float:
        return normalize_axis(self.raw_x, *self.x_range)

    @property
    def y(self) -> float:
        return normalize_axis(self.raw_y, *self.y_range, invert=True)


if __name__ == "__main__":
    def close(a, b):
        return abs(a - b) < 1e-9

    # Fake devices, in the format of capabilities(absinfo=False).
    pad_caps = {EV_KEY: [272, BTN_TOOL_FINGER, BTN_TOUCH], EV_ABS: [ABS_X, ABS_Y, 47, 53, 54]}
    trackpoint = {EV_KEY: [272, 273, 274], 2: [0, 1]}  # EV_REL only
    keyboard = {EV_KEY: list(range(1, 100))}
    tablet = {EV_KEY: [BTN_TOOL_PEN, BTN_TOOL_FINGER, BTN_TOUCH], EV_ABS: [ABS_X, ABS_Y]}
    no_finger_tool = {EV_KEY: [BTN_TOUCH], EV_ABS: [ABS_X, ABS_Y]}

    # A finger: touch at the top, move down, lift.
    pad = PadState((0, 1000), (0, 1000), raw_x=500, raw_y=900)
    mid_frame = [pad.feed(EV_KEY, BTN_TOUCH, 1), pad.feed(EV_ABS, ABS_Y, 0), pad.feed(EV_ABS, ABS_X, 100)]
    touch_ok = not any(mid_frame) and pad.feed(EV_SYN, SYN_REPORT, 0) and pad.touching and pad.y == 1.0
    pad.feed(EV_ABS, ABS_Y, 1000)
    move_ok = pad.feed(EV_SYN, SYN_REPORT, 0) and pad.touching and pad.y == 0.0
    pad.feed(EV_KEY, BTN_TOUCH, 0)
    lift_ok = pad.feed(EV_SYN, SYN_REPORT, 0) and not pad.touching
    other_ok = not pad.feed(EV_ABS, 53, 7) and not pad.feed(EV_KEY, 272, 1) and pad.raw_x == 100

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
        "finds a touchpad": is_touchpad(pad_caps, [0]),
        "not a TrackPoint": not is_touchpad(trackpoint, [0]),
        "not a keyboard": not is_touchpad(keyboard, []),
        "not a touchscreen": not is_touchpad(pad_caps, [INPUT_PROP_DIRECT]),
        "not a drawing tablet": not is_touchpad(tablet, [0]),
        "not a device with no finger tool": not is_touchpad(no_finger_tool, [0]),
        "frame: a touch counts at SYN_REPORT, at its new position, top is 1": touch_ok,
        "frame: moving to the bottom": move_ok,
        "frame: lift": lift_ok,
        "frame: other events change nothing": other_ok,
        "frame: the first touch keeps the current position when no ABS comes":
            PadState((0, 1000), (0, 1000), raw_y=0).y == 1.0,
    }
    for name, good in checks.items():
        print(f"{'ok  ' if good else 'FAIL'} {name}")
    raise SystemExit(0 if all(checks.values()) else 1)
