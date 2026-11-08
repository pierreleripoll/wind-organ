"""Play the wind with the laptop touchpad.

The mapping is a pure function, so it can be tested without a device. evdev is
only imported when we look for the real device:

    .venv/bin/python -m wind_organ.touchpad     # self-test
"""
import glob
import select
import threading
import time

EDGE_MARGIN = 0.05  # part of the pad, at each edge, that counts as the edge itself

# Linux event codes (linux/input-event-codes.h), they never change. Written here
# so this part can run and be tested without evdev.
EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SYN_REPORT, SYN_DROPPED = 0, 3
ABS_X, ABS_Y = 0, 1
BTN_TOOL_PEN, BTN_TOOL_FINGER, BTN_TOUCH = 0x140, 0x145, 0x14a
INPUT_PROP_DIRECT = 1

POLL_S = 0.05  # the thread looks at its stop flag this often
FALL_S = 1.0   # a lifted finger: time for the wind to fall to the floor
FALL_TICK_S = 0.01  # one write per audio block, or so: small steps, no roughness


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


def fall_step(current: float, target: float, dt: float, remaining: float) -> float:
    """One step of a straight glide that reaches target in `remaining` seconds. The
    Smoother alone falls in 12 ms: after a lift that's a cut, not a wind that falls."""
    if dt >= remaining:
        return target
    return current + (target - current) * dt / remaining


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


class TouchpadError(Exception):
    """The touchpad can't be used. The text says what to do."""


def find_touchpad(paths: list[str] | None = None, open_device=None):
    """Open the first touchpad, found by its capabilities (event numbers change).

    We don't use evdev.list_devices(): it hides the files we can't read, so a user
    outside the input group would only see "no touchpad"."""
    if open_device is None:
        try:
            from evdev import InputDevice as open_device
        except ImportError as e:
            raise TouchpadError(
                "--touchpad needs evdev. Install it:\n"
                "    uv pip install --python .venv/bin/python -e '.[play,touchpad]'") from e
    if paths is None:
        paths = sorted(glob.glob("/dev/input/event*"))
    refused, seen = [], []
    for path in paths:
        try:
            dev = open_device(path)
        except PermissionError:
            refused.append(path)
            continue
        except OSError:
            continue  # gone since the glob
        try:
            if is_touchpad(dev.capabilities(absinfo=False), dev.input_props()):
                return dev
            seen.append(dev.name)
        except OSError:
            pass
        dev.close()
    if refused:
        raise TouchpadError(
            f"can't read the input devices ({', '.join(refused)}), so no touchpad.\n"
            "Add your user to the input group, then log out and in:\n"
            "    sudo usermod -aG input $USER")
    if seen:
        raise TouchpadError(f"no touchpad found. Devices seen: {', '.join(seen)}")
    raise TouchpadError("no touchpad found: no input device in /dev/input")


class Touchpad:
    """Reads the device in its own thread and writes the player's pitch and level.

    Like the arrows, a finger takes over from autoplay. A lift starts a fall to the
    floor. After the fall, with no finger, it writes nothing, so the keys work like
    before and the next touch takes over.

    It grabs the device while it runs: the cursor stays still, and a tap can't click
    on another window and take the keyboard focus from the UI. stop() gives it back.
    If the process dies, the kernel closes the file and that ends the grab too.

    A read error goes in self.error: the UI must look at it and stop."""

    def __init__(self, dev, player, floor: float):
        self.dev = dev
        self.player = player
        self.floor = floor
        self.name = dev.name
        self.error: str | None = None
        ax, ay = dev.absinfo(ABS_X), dev.absinfo(ABS_Y)
        self.state = PadState((ax.min, ax.max), (ay.min, ay.max), ax.value, ay.value)
        self._down = False  # the player has a finger's values
        self._fall_left = 0.0  # seconds, 0 = no fall
        self._fall_time = 0.0  # time of the last step
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="touchpad", daemon=True)

    @property
    def touching(self) -> bool:
        return self.state.touching

    def start(self) -> None:
        try:
            self.dev.grab()
        except OSError as e:
            self.dev.close()
            raise TouchpadError(f"can't take the touchpad {self.name}: {e}. "
                                "Another program holds it?") from e
        with self.player.lock:
            if not self.player.autoplay:  # the floor sounds at once
                self.player.pitch, self.player.level = pad_to_controls(0.0, 0.0, False, self.floor)
        self._thread.start()

    def stop(self) -> None:
        """Give the device back. Safe to call twice, and when the device is gone."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        if self.dev.fd > -1:
            for release in (self.dev.ungrab, self.dev.close):
                try:
                    release()
                except OSError:
                    pass  # the device is gone, so nothing holds it

    def _run(self) -> None:
        # Any exception here must reach the UI: a dead thread with a live UI would
        # be a touchpad that stops in silence.
        try:
            while not self._stop.is_set():
                timeout = FALL_TICK_S if self._fall_left > 0.0 else POLL_S
                ready, _, _ = select.select([self.dev.fd], [], [], timeout)
                if ready:
                    self._read()
                self._fall()
        except Exception as e:
            self.error = f"lost the touchpad {self.name}: {e}"

    def _read(self) -> None:
        try:
            for ev in self.dev.read():
                if ev.type == EV_SYN and ev.code == SYN_DROPPED:
                    self._resync()  # events are lost, maybe a lift
                elif self.state.feed(ev.type, ev.code, ev.value):
                    self._apply()
        except BlockingIOError:
            pass  # nothing to read after all

    def _resync(self) -> None:
        s = self.state
        s.raw_x = self.dev.absinfo(ABS_X).value
        s.raw_y = self.dev.absinfo(ABS_Y).value
        s.touching = BTN_TOUCH in self.dev.active_keys()
        self._apply()

    def _apply(self) -> None:
        s = self.state
        if s.touching:
            pitch, level = pad_to_controls(s.x, s.y, True, self.floor)
            with self.player.lock:
                self.player.pitch, self.player.level = pitch, level
                self.player.autoplay = False
            self._down = True
            self._fall_left = 0.0
        elif self._down:
            self._down = False
            self._fall_left = FALL_S
            self._fall_time = time.monotonic()

    def _fall(self) -> None:
        if self._fall_left <= 0.0:
            return
        now = time.monotonic()
        dt, self._fall_time = now - self._fall_time, now
        pitch, level = pad_to_controls(0.0, 0.0, False, self.floor)
        p = self.player
        with p.lock:
            if p.autoplay:  # space: autoplay owns the controls now
                self._fall_left = 0.0
                return
            p.pitch = fall_step(p.pitch, pitch, dt, self._fall_left)
            p.level = fall_step(p.level, level, dt, self._fall_left)
        self._fall_left = max(0.0, self._fall_left - dt)


if __name__ == "__main__":
    import os
    import time
    from collections import deque
    from types import SimpleNamespace as NS

    def close(a, b):
        return abs(a - b) < 1e-9

    class FakeDevice:
        """Like evdev.InputDevice: a real file to select on, events from a list."""

        def __init__(self, name="Fake Touchpad", caps=None, props=(0,)):
            self.name, self.caps, self.props = name, caps, list(props)
            self.fd, self._wake = os.pipe()
            os.set_blocking(self.fd, False)
            self.queue = deque()
            self.grabbed = self.closed = False
            self.grab_error = self.read_error = None
            self.axes = {ABS_X: NS(min=0, max=1000, value=500), ABS_Y: NS(min=0, max=1000, value=500)}
            self.keys = []

        def capabilities(self, absinfo=True):
            return self.caps

        def input_props(self):
            return self.props

        def absinfo(self, axis):
            return self.axes[axis]

        def active_keys(self):
            return self.keys

        def grab(self):
            if self.grab_error:
                raise self.grab_error
            self.grabbed = True

        def ungrab(self):
            self.grabbed = False

        def close(self):
            if self.fd > -1:
                os.close(self.fd)
                os.close(self._wake)
                self.fd = -1
                self.closed = True

        def push(self, *events):
            self.queue.extend(events)
            os.write(self._wake, b"x")

        def read(self):
            os.read(self.fd, 4096)
            if self.read_error:
                raise self.read_error
            while self.queue:
                t, c, v = self.queue.popleft()
                yield NS(type=t, code=c, value=v)

    def wait_for(cond, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.002)
        return cond()

    def fake_player(autoplay=False):
        return NS(lock=threading.Lock(), pitch=0.4, level=0.0, autoplay=autoplay)

    SYN = (EV_SYN, SYN_REPORT, 0)

    def touch_at(raw_y):
        return (EV_KEY, BTN_TOUCH, 1), (EV_ABS, ABS_Y, raw_y), SYN

    LIFT = ((EV_KEY, BTN_TOUCH, 0), SYN)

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

    # Find the device: a keyboard, then the pad.
    devs = {"kbd": FakeDevice("Keyboard", keyboard), "pad": FakeDevice("Fake Touchpad", pad_caps)}
    found = find_touchpad(["kbd", "pad"], devs.__getitem__)
    find_ok = found is devs["pad"] and devs["kbd"].closed and not devs["pad"].closed
    found.close()

    def find_error(paths, opener):
        try:
            find_touchpad(paths, opener)
        except TouchpadError as e:
            return str(e)
        return ""

    def refuse(path):
        raise PermissionError(13, "denied", path)

    refused_text = find_error(["event6"], refuse)
    only_kbd = FakeDevice("Keyboard", keyboard)
    none_text = find_error(["kbd"], {"kbd": only_kbd}.__getitem__)
    empty_text = find_error([], refuse)
    mixed_kbd = FakeDevice("Keyboard", keyboard)
    mixed_text = find_error(["kbd", "pad"], lambda p: mixed_kbd if p == "kbd" else refuse(p))

    # The thread, on a fake device.
    dev = FakeDevice(caps=pad_caps)
    player = fake_player(autoplay=True)
    tp = Touchpad(dev, player, floor=0.4)
    tp.start()
    autoplay_kept = player.autoplay and player.level == 0.0 and dev.grabbed
    dev.push((EV_ABS, 53, 7), SYN)  # a frame with no finger: no write
    time.sleep(0.05)
    no_finger_ok = player.autoplay and player.level == 0.0
    dev.push(*touch_at(0))
    takeover_ok = wait_for(lambda: not player.autoplay and player.pitch == 1.0) and player.level == 1.0
    dev.push(*touch_at(1000))
    bottom_ok = wait_for(lambda: player.level == 0.4) and player.pitch == 0.0
    dev.push(*touch_at(0))
    wait_for(lambda: player.level == 1.0)
    dev.push(*LIFT)
    lift_at = time.monotonic()
    fall_mid = wait_for(lambda: player.level < 0.7) and player.level > 0.4 and player.pitch > 0.0
    lift_floor_ok = wait_for(lambda: player.level == 0.4) and player.pitch == 0.0
    fall_took = time.monotonic() - lift_at
    # A finger comes back during a fall: the fall stops.
    dev.push(*touch_at(0))
    wait_for(lambda: player.level == 1.0)
    dev.push(*LIFT)
    wait_for(lambda: player.level < 0.9)
    dev.push(*touch_at(0))
    touch_back_ok = wait_for(lambda: player.level == 1.0)
    time.sleep(0.05)
    touch_back_ok = touch_back_ok and player.level == 1.0
    # Space during a fall: the fall stops, autoplay owns the controls.
    dev.push(*LIFT)
    wait_for(lambda: player.level < 0.9)
    with player.lock:
        player.autoplay = True
    time.sleep(0.03)
    held = player.level
    time.sleep(0.1)
    space_fall_ok = player.level == held and held > 0.4
    with player.lock:
        player.autoplay = False
    with player.lock:  # an arrow, with no finger
        player.level, player.autoplay = 0.8, False
    dev.push(SYN)
    time.sleep(0.05)
    arrow_ok = player.level == 0.8
    with player.lock:  # space, with no finger
        player.autoplay = True
    dev.push(SYN)
    time.sleep(0.05)
    space_ok = player.autoplay
    # Events lost, with the lift among them.
    dev.push(*touch_at(0))
    wait_for(lambda: player.level == 1.0)
    dev.keys = []
    dev.push((EV_SYN, SYN_DROPPED, 0))
    dropped_ok = wait_for(lambda: player.level == 0.4) and tp.error is None
    tp.stop()
    stop_ok = not dev.grabbed and dev.closed and not tp._thread.is_alive()
    tp.stop()  # twice is fine

    # At start with no autoplay: the floor sounds at once.
    dev = FakeDevice(caps=pad_caps)
    player = fake_player()
    tp = Touchpad(dev, player, floor=0.4)
    tp.start()
    start_floor_ok = (player.pitch, player.level) == (0.0, 0.4)
    # The device goes away: the error must reach the UI.
    dev.read_error = OSError(19, "No such device")
    dev.push(SYN)
    read_error_ok = wait_for(lambda: tp.error is not None) and "No such device" in tp.error
    tp.stop()
    error_stop_ok = dev.closed

    # A false wake-up is not an error.
    dev = FakeDevice(caps=pad_caps)
    tp = Touchpad(dev, fake_player(), floor=0.4)
    tp.start()
    dev.read_error = BlockingIOError(11, "again")
    dev.push(SYN)
    time.sleep(0.05)
    wake_ok = tp.error is None and tp._thread.is_alive()
    tp.stop()

    # The grab fails.
    dev = FakeDevice(caps=pad_caps)
    dev.grab_error = OSError(16, "Device or resource busy")
    tp = Touchpad(dev, fake_player(), floor=0.4)
    try:
        tp.start()
        grab_error_ok = False
    except TouchpadError as e:
        grab_error_ok = "busy" in str(e) and dev.closed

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
        "find: skips the keyboard and closes it, keeps the pad open": find_ok,
        "find: refused says input group": "input group" in refused_text and "usermod" in refused_text,
        "find: refused says input group, also if another device opens": "input group" in mixed_text,
        "find: no pad names what it saw": "no touchpad" in none_text and "Keyboard" in none_text,
        "find: no device at all": "no touchpad" in empty_text,
        "thread: grabs, and autoplay plays until the first touch": autoplay_kept,
        "thread: a frame with no finger writes nothing": no_finger_ok,
        "thread: a touch takes over from autoplay, top is full": takeover_ok,
        "thread: bottom is the floor": bottom_ok,
        "fall: reaches the target": fall_step(1.0, 0.4, 0.2, 0.1) == 0.4,
        "fall: half way": close(fall_step(1.0, 0.4, 0.5, 1.0), 0.7),
        "thread: a lift is a fall, not a cut": fall_mid,
        "thread: a lift goes to the floor": lift_floor_ok,
        f"thread: the fall takes about FALL_S ({fall_took:.2f} s)": 0.8 * FALL_S < fall_took < 1.3 * FALL_S,
        "thread: a touch during a fall stops the fall": touch_back_ok,
        "thread: space during a fall stops the fall": space_fall_ok,
        "thread: after a lift the arrows are not overwritten": arrow_ok,
        "thread: after a lift space can start autoplay": space_ok,
        "thread: lost events with a lift in them": dropped_ok,
        "thread: stop ungrabs and closes": stop_ok,
        "thread: with no autoplay the floor sounds at start": start_floor_ok,
        "thread: a read error reaches the UI": read_error_ok,
        "thread: stop works after a read error": error_stop_ok,
        "thread: a false wake-up is not an error": wake_ok,
        "thread: a failed grab is a clear error": grab_error_ok,
    }
    for name, good in checks.items():
        print(f"{'ok  ' if good else 'FAIL'} {name}")
    raise SystemExit(0 if all(checks.values()) else 1)
