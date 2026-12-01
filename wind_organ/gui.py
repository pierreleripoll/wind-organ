"""A window to play the wind organ and change every knob while it plays.

    .venv/bin/python -m wind_organ --gui
    .venv/bin/python -m wind_organ --gui --preset presets/cave.json
    .venv/bin/python -m wind_organ --gui --preset presets/ruin.json --chords piece --floor 0.4

It needs the gui extra (PySide6). The other options of the CLI work the same.

The engine runs in the audio thread, like with the keyboard UI. The window
changes the Params under the lock of the Player. Self-test (no screen, no
sound, it writes screenshots in DIR):

    QT_QPA_PLATFORM=offscreen .venv/bin/python -m wind_organ.gui DIR
"""
import copy
import html
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QKeySequence, QPainter, QPainterPath, QPalette, QPen,
                           QShortcut)
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProxyStyle,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
                               QStackedLayout, QStyle, QTabWidget, QToolButton, QVBoxLayout, QWidget)

import pyqtgraph as pg  # after PySide6: it then uses the same Qt

from .chords import CHORDS, ChordPlayer, parse_chord
from .cli import BLOCK, LEVEL_CURVE, Player
from .convolver import IR_DIR, find_ir
from .engine import SR, WindOrgan, pitch_to_freq
from .explain import CHARTS, FAINT, INK, LAYER_COLOR, RED as RED_SLOT, Figure, Live, guides
from .knobs import CHOICES, SECTION_HELP, SOLO_LAYERS, Knob, layout, note_name, spec
from .params import Params

PRESETS = Path(__file__).resolve().parent.parent / "presets"
RECORDINGS = Path("recordings")  # next to where you start it
STEPS = 1000        # slider positions of a float knob
TICK_MS = 40        # screen refresh, 25 per second
FFT_N = 8192        # spectrum window: 5.9 Hz per bin at 48 kHz, enough to see a D2
SPEC_LO, SPEC_HI = 20.0, 20000.0
DB_LO, DB_HI = -110.0, -10.0
METER_DB = -60.0    # bottom of the level meters
ERROR_MUTE_S = 1.0  # after an engine error, silence for this long, then a fresh engine
OTHER_IR = "\0other"
# The categorical palette of the charts and meters (explain.LAYER_COLOR picks a
# slot per layer). A fixed order, checked for color blindness, light and dark.
PALETTE_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
PALETTE_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")


# --- audio ---

class Audio:
    """The audio callback, and what the window reads from it: the last samples,
    the peaks, the DSP load. The callback never raises. If the engine fails (a
    knob value that it does not survive), it plays silence for ERROR_MUTE_S, then
    starts a fresh engine. The message waits in self.error for the window."""

    def __init__(self, player: Player):
        self.player = player
        self.ring = np.zeros((FFT_N, 2), np.float32)  # the last samples, a new array per block
        self.peak = np.zeros(2)                       # since the window last took it
        self.load = 0.0                               # render time / block time, smoothed
        self.xruns = 0
        self.error = ""
        self.reset = False                            # the window asks for a fresh engine
        self.mute = 0                                 # blocks of silence left after an error
        self.rec: list[np.ndarray] | None = None      # blocks, while it records

    def fill(self, frames: int) -> np.ndarray:
        t0 = time.perf_counter()
        if self.reset:
            self.reset, self.mute = False, 0
            self.player.synth = WindOrgan(SR)
        if self.mute > 0:
            self.mute -= 1
            if self.mute == 0:
                self.player.synth = WindOrgan(SR)
            out = np.zeros((frames, 2), np.float32)
        else:
            try:
                out = self.player.block(frames)
                if not np.isfinite(out).all():
                    raise FloatingPointError("the engine gave NaN or inf")
                out = out.astype(np.float32)
            except Exception as e:
                self.error = f"engine: {type(e).__name__}: {e}. A fresh engine starts in 1 s."
                self.mute = max(1, int(ERROR_MUTE_S * SR / frames))
                out = np.zeros((frames, 2), np.float32)
        self.load += (((time.perf_counter() - t0) * SR / frames) - self.load) * 0.05
        self.peak = np.maximum(self.peak, np.abs(out).max(axis=0))
        self.ring = np.concatenate((self.ring[frames:], out))
        rec = self.rec
        if rec is not None:
            rec.append(out)
        return out

    def callback(self, outdata, frames, time_info, status) -> None:
        if status:
            self.xruns += 1
        out = self.fill(frames)
        if outdata.shape[1] == 2:
            outdata[:] = out
        else:
            outdata[:] = out.mean(axis=1, keepdims=True)


@dataclass
class Slot:
    """One of the two sounds to compare (A and B)."""
    params: Params
    ref: Params             # the values of the file, or the defaults: reset goes back to them
    path: Path | None = None

    def dirty(self, chords_on: bool) -> bool:
        a, b = self.params.to_dict(), self.ref.to_dict()
        if chords_on:  # the chord autoplay changes organ_chord all the time
            a.pop("organ_chord")
            b.pop("organ_chord")
        return a != b


# --- small widgets ---

def _no_wheel(cls):
    """The widget takes the mouse wheel only when it has the focus. Without
    this, scrolling a tab changes the knobs under the mouse."""
    class NoWheel(cls):
        def __init__(self, *args):
            super().__init__(*args)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def wheelEvent(self, e):
            if self.hasFocus():
                super().wheelEvent(e)
            else:
                e.ignore()
    NoWheel.__name__ = cls.__name__
    return NoWheel


SpinBox = _no_wheel(QSpinBox)
DoubleSpinBox = _no_wheel(QDoubleSpinBox)
Combo = _no_wheel(QComboBox)


class Slider(_no_wheel(QSlider)):
    """A double click calls on_double (back to the preset value)."""

    def __init__(self, on_double):
        super().__init__(Qt.Orientation.Horizontal)
        self.on_double = on_double

    def mouseDoubleClickEvent(self, e):
        self.on_double()


class Style(QProxyStyle):
    """Fusion, but a click on a slider jumps there (not one page step)."""

    def styleHint(self, hint, option=None, widget=None, data=None):
        if hint == QStyle.StyleHint.SH_Slider_AbsoluteSetButtons:
            return Qt.MouseButton.LeftButton.value
        return super().styleHint(hint, option, widget, data)


@contextmanager
def quiet(*widgets):
    """Change widgets without their signals (a value from the engine, not the user)."""
    old = [w.blockSignals(True) for w in widgets]
    try:
        yield
    finally:
        for w, o in zip(widgets, old):
            w.blockSignals(o)


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _color(widget: QWidget, role: QPalette.ColorRole) -> QColor:
    return widget.palette().color(role)


def _dark(widget: QWidget) -> bool:
    return _color(widget, QPalette.ColorRole.Base).lightness() < 128


def _ink(widget: QWidget, slot: int) -> QColor:
    """A color of the charts: a palette slot, or INK / FAINT (the text colors)."""
    if slot == INK:
        return _color(widget, QPalette.ColorRole.Text)
    if slot == FAINT:
        return _color(widget, QPalette.ColorRole.PlaceholderText)
    return QColor((PALETTE_DARK if _dark(widget) else PALETTE_LIGHT)[slot % 8])


def _same(a, b) -> bool:
    """a == b for the figures of explain.py (dataclasses that hold numpy arrays)."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    if is_dataclass(a):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def _thin(xs: np.ndarray, ys: np.ndarray) -> tuple:
    """Keep the lowest and the highest point of each pixel column (xs in pixels, growing).

    A line of 3000 points in 600 pixels looks the same, and draws 5 times faster.
    """
    col = np.floor(xs).astype(np.int64)
    start = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    lo, hi = np.minimum.reduceat(ys, start), np.maximum.reduceat(ys, start)
    # The order in the column: from the side where the line comes in.
    first = ys[start]
    down = np.abs(first - lo) < np.abs(first - hi)
    y = np.empty(2 * len(start))
    y[0::2], y[1::2] = np.where(down, lo, hi), np.where(down, hi, lo)
    return np.repeat(xs[start], 2), y


def _faint(label: QLabel) -> None:
    """Grey text, like a hint."""
    pal = label.palette()
    pal.setColor(QPalette.ColorRole.WindowText, pal.color(QPalette.ColorRole.PlaceholderText))
    label.setPalette(pal)


class Pad(QWidget):
    """Drag to play, like the hands on the theremin: left/right = pitch, up = level.
    The wheel moves the level. The dot shows where the wind is, also in autoplay.
    The engine gets level ** LEVEL_CURVE (the second number): the knobs and the
    charts use that one."""
    moved = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.pitch, self.level, self.auto = 0.4, 0.0, False

    def set_state(self, pitch: float, level: float, auto: bool) -> None:
        if (pitch, level, auto) != (self.pitch, self.level, self.auto):
            self.pitch, self.level, self.auto = pitch, level, auto
            self.update()

    def _emit(self, pos) -> None:
        x = min(1.0, max(0.0, pos.x() / max(1, self.width())))
        y = min(1.0, max(0.0, 1.0 - pos.y() / max(1, self.height())))
        self.moved.emit(x, y)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._emit(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._emit(e.position())

    def wheelEvent(self, e):
        step = 0.02 * e.angleDelta().y() / 120.0
        self.moved.emit(self.pitch, min(1.0, max(0.0, self.level + step)))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), _color(self, QPalette.ColorRole.Base))
        p.setPen(QPen(_color(self, QPalette.ColorRole.Mid), 1, Qt.PenStyle.DotLine))
        for i in (1, 2, 3):
            p.drawLine(QPointF(w * i / 4, 0), QPointF(w * i / 4, h))
            p.drawLine(QPointF(0, h * i / 4), QPointF(w, h * i / 4))
        p.setPen(_color(self, QPalette.ColorRole.PlaceholderText))
        box = QRectF(6, 4, w - 12, h - 8)
        A = Qt.AlignmentFlag
        p.drawText(box, A.AlignLeft | A.AlignTop, "storm")
        p.drawText(box, A.AlignLeft | A.AlignBottom, "calm")
        p.drawText(box, A.AlignRight | A.AlignBottom, "pitch →")
        p.setPen(_color(self, QPalette.ColorRole.Text))
        p.drawText(box, A.AlignRight | A.AlignTop,
                   f"{pitch_to_freq(self.pitch):.0f} Hz   level {self.level:.2f} → "
                   f"{self.level ** LEVEL_CURVE:.2f}" + ("   autoplay" if self.auto else ""))
        c = QColor("#e8a33d") if self.auto else _color(self, QPalette.ColorRole.Highlight)
        fill = QColor(c)
        fill.setAlpha(90)
        p.setPen(QPen(c, 2))
        p.setBrush(fill)
        p.drawEllipse(QPointF(self.pitch * w, (1.0 - self.level) * h), 9, 9)


class Meters(QWidget):
    """Peak of the left and right output (dB, with a slow fall), and the organ swell."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(60)
        self.db = [METER_DB, METER_DB]
        self.swell = 0.0

    def feed(self, peak: np.ndarray, swell: float) -> None:
        for i in (0, 1):
            d = 20.0 * math.log10(max(float(peak[i]), 1e-6))
            self.db[i] = max(d, self.db[i] - 1.5, METER_DB)
        self.swell = swell
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        rows = [("L", (self.db[0] - METER_DB) / -METER_DB, f"{self.db[0]:5.1f} dB", self.db[0]),
                ("R", (self.db[1] - METER_DB) / -METER_DB, f"{self.db[1]:5.1f} dB", self.db[1]),
                ("organ", self.swell, f"{self.swell:5.2f}", None)]
        rh = h / len(rows)
        lab, val = 48, 64
        for i, (name, t, text, db) in enumerate(rows):
            y = i * rh
            bar = QRectF(lab, y + 3, max(1.0, w - lab - val), rh - 6)
            p.fillRect(bar, _color(self, QPalette.ColorRole.Base))
            if db is None:
                c = _color(self, QPalette.ColorRole.Highlight)
            else:  # the limiter holds the peaks at about -1 dB
                c = QColor("#3fae5a") if db < -6 else QColor("#e8a33d") if db < -1.5 else QColor("#d9493b")
            p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * min(1.0, max(0.0, t)), bar.height()), c)
            p.setPen(_color(self, QPalette.ColorRole.Text))
            p.drawText(QRectF(0, y, lab - 6, rh), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       name)
            p.drawText(QRectF(w - val + 4, y, val - 4, rh), Qt.AlignmentFlag.AlignVCenter, text)


class Bar(QWidget):
    """The level of one layer (dB), in the color of the layer. Faint when solo
    leaves the layer out (it plays in the engine, you don't hear it)."""

    def __init__(self, slot: int):
        super().__init__()
        self.slot = slot
        self.setMinimumSize(60, 12)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.db = METER_DB
        self.muted = False

    def set(self, db: float, muted: bool) -> None:
        if (round(db, 1), muted) != (round(self.db, 1), self.muted):
            self.db, self.muted = db, muted
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        r = QRectF(0, 2, self.width(), self.height() - 4)
        p.fillRect(r, _color(self, QPalette.ColorRole.Base))
        c = _ink(self, self.slot)
        if self.muted:
            c.setAlpha(60)
        t = min(1.0, max(0.0, (self.db - METER_DB) / -METER_DB))
        p.fillRect(QRectF(r.x(), r.y(), r.width() * t, r.height()), c)


class Spectrum(QWidget):
    """The output, on a log frequency axis (pyqtgraph). Two views: the spectrum
    now, or the spectrum over time (the last minute, new on the right: you see
    the gusts, the swell, the tremulant). Hover to read a frequency and its note.
    Scroll to zoom on the frequencies, drag to move, double-click to go back.

    guides: frequencies to mark (the band centers, the pipes), from the window.
    hold(): keep the average spectrum now as a reference, to compare a change."""
    AVG = 0.05   # weight of a new frame in the average (25 frames/s: about 1 s)
    N = 1200     # points of the spectrum line, log spaced
    ROWS = 300   # frequency rows of the time view
    SECONDS = 60
    TICKS_HZ = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.win = np.hanning(FFT_N).astype(np.float32)
        self.gain = 2.0 / float(self.win.sum())  # a full-scale sine reads 0 dB
        self.bins = np.fft.rfftfreq(FFT_N, 1.0 / SR)
        self.lo, self.hi = math.log10(SPEC_LO), math.log10(SPEC_HI)
        self.lx = np.linspace(self.lo, self.hi, self.N)            # x of the line: log10(Hz)
        self.row_f = np.logspace(self.lo, self.hi, self.ROWS)      # Hz of each row of the time view
        self.db: np.ndarray | None = None     # fast up, slow down
        self.avg: np.ndarray | None = None    # power, about 1 s
        # time view: (frequency rows, ticks) of 0..255, the lowest row first, new on the right
        self.hist = np.zeros((self.ROWS, int(self.SECONDS * 1000 / TICK_MS)), np.uint8)
        self.guides: list = []
        self._ref: tuple | None = None        # held: (log10 Hz, dB)

        self.now_w, self.over_w = pg.PlotWidget(), pg.PlotWidget()
        self.stack = QStackedLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(self.now_w)
        self.stack.addWidget(self.over_w)
        major = [(math.log10(f), f"{f // 1000}k" if f >= 1000 else str(f)) for f in self.TICKS_HZ]
        minor = [(math.log10(m * 10 ** d), "") for d in range(1, 5) for m in range(2, 10)
                 if SPEC_LO < m * 10 ** d < SPEC_HI]
        # The spectrum now: x = log10(Hz), y = dB.
        vb = self._setup(self.now_w, x=(self.lo, self.hi), y=(DB_LO, DB_HI), zoom_x=True)
        self.now_w.getAxis("bottom").setTicks([major, minor])
        self.now_w.getAxis("left").setTicks([[(db, f"{db}") for db in range(-20, int(DB_LO), -20)], []])
        self.now_w.getAxis("left").setLabel("dB")
        self.curve = pg.PlotDataItem(self.lx, np.full(self.N, DB_LO), fillLevel=DB_LO, antialias=True)
        self.avg_curve = pg.PlotDataItem(antialias=True)
        self.ref_curve = pg.PlotDataItem(antialias=True)
        for item in (self.curve, self.ref_curve, self.avg_curve):
            vb.addItem(item)
        self.legend = pg.LegendItem(offset=(-8, 4))
        self.legend.setParentItem(vb)
        # The spectrum over time: x = seconds ago (negative), y = log10(Hz).
        vb2 = self._setup(self.over_w, x=(-self.SECONDS, 0.0), y=(self.lo, self.hi), zoom_x=False)
        self.over_w.getAxis("left").setTicks([major, minor])
        self.over_w.getAxis("bottom").setTicks(
            [[(-s, f"-{s} s" if s else "now") for s in range(0, self.SECONDS + 1, 10)], []])
        self.img = pg.ImageItem(axisOrder="row-major")
        self.img.setImage(self.hist, autoLevels=False, levels=(0, 255))
        self.img.setRect(QRectF(-self.SECONDS, self.lo, self.SECONDS, self.hi - self.lo))  # after an image
        vb2.addItem(self.img)
        self.img.setZValue(-10)
        # Guides and the hover readout, one set per view, made once and moved.
        self.marks = {self.now_w: [], self.over_w: []}
        self.cross = {}
        for pw, angle in ((self.now_w, 90), (self.over_w, 0)):
            line = pg.InfiniteLine(angle=angle, movable=False)
            text = pg.TextItem(anchor=(0, 1))
            for item in (line, text):
                item.setZValue(20)
                item.hide()
                pw.getViewBox().addItem(item, ignoreBounds=True)
            self.cross[pw] = (line, text)
            pw.scene().sigMouseMoved.connect(lambda pos, pw=pw: self._hover(pw, pos))
            pw.scene().sigMouseClicked.connect(lambda ev, pw=pw: self._click(pw, ev))
            pw.installEventFilter(self)
        self._apply_colors()

    def _setup(self, pw: "pg.PlotWidget", x: tuple, y: tuple, zoom_x: bool) -> "pg.ViewBox":
        pw.setMenuEnabled(False)
        pw.hideButtons()
        pw.setToolTip("Scroll to zoom on the frequencies, drag to move, double-click to see all.")
        pi = pw.getPlotItem()
        pi.showGrid(x=True, y=True, alpha=0.25)
        pi.layout.setContentsMargins(0, 4, 8, 0)
        vb = pi.getViewBox()
        vb.home = (x, y)
        vb.setRange(xRange=x, yRange=y, padding=0)
        vb.disableAutoRange()
        vb.setMouseEnabled(x=zoom_x, y=not zoom_x)
        vb.setLimits(xMin=x[0], xMax=x[1], yMin=y[0], yMax=y[1],
                     **({"minXRange": 0.1} if zoom_x else {"minYRange": 0.1}))
        return vb

    # the window sets these two
    @property
    def time_view(self) -> bool:
        return self.stack.currentIndex() == 1

    @time_view.setter
    def time_view(self, on: bool) -> None:
        self.stack.setCurrentIndex(1 if on else 0)

    @property
    def ref(self) -> tuple | None:
        return self._ref

    @ref.setter
    def ref(self, value: tuple | None) -> None:
        self._ref = value
        self.legend.clear()
        if value is None:
            self.ref_curve.setData([], [])
            self.avg_curve.setData([], [])
        else:
            self.ref_curve.setData(*value)
            self.legend.addItem(self.avg_curve, "now (1 s average)")
            self.legend.addItem(self.ref_curve, "held")
        self._fill()

    def hold(self) -> None:
        if self.avg is not None:
            self.ref = (self.lx, 10.0 * np.log10(self.avg + 1e-18))

    def _sample(self, db: np.ndarray, f: np.ndarray) -> np.ndarray:
        """dB at the frequencies f (rising). Where one point holds many bins (the
        highs), their max, not one of them."""
        idx = np.minimum(np.searchsorted(self.bins, f), len(db) - 1)
        many = np.diff(idx, append=idx[-1]) > 1
        return np.where(many, np.maximum.reduceat(db, idx), np.interp(f, self.bins, db))

    def feed(self, ring: np.ndarray) -> None:
        mag = np.abs(np.fft.rfft(ring.mean(axis=1) * self.win)) * self.gain
        db = 20.0 * np.log10(mag + 1e-9)
        col = self._sample(db, 10.0 ** self.lx)
        if self.db is None:
            self.db, self.avg = col, 10.0 ** (col / 10.0)
        else:  # fast up, slow down: easier to read
            self.db = np.where(col > self.db, col, self.db + (col - self.db) * 0.25)
            self.avg = self.avg + (10.0 ** (col / 10.0) - self.avg) * self.AVG
        rows = self._sample(db, self.row_f)
        self.hist[:, :-1] = self.hist[:, 1:]
        self.hist[:, -1] = np.clip((rows - DB_LO) / (DB_HI - DB_LO) * 255.0, 0, 255)
        if self.time_view:
            self.img.setImage(self.hist, autoLevels=False)
        else:
            self.curve.setData(self.lx, np.clip(self.db, DB_LO, DB_HI))
            if self._ref is not None:
                self.avg_curve.setData(self.lx, 10.0 * np.log10(self.avg + 1e-18))
        self._place_guides()

    # colors: the palette of the window, light or dark
    def changeEvent(self, e):
        if e.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self._apply_colors()
        super().changeEvent(e)

    def _apply_colors(self) -> None:
        base = _color(self, QPalette.ColorRole.Base)
        text = _color(self, QPalette.ColorRole.Text)
        faint = _color(self, QPalette.ColorRole.PlaceholderText)
        for pw in (self.now_w, self.over_w):
            pw.setBackground(base)
            for name in ("left", "bottom"):
                ax = pw.getAxis(name)
                ax.setPen(faint)
                ax.setTextPen(faint)
            line, label = self.cross[pw]
            line.setPen(pg.mkPen(text, width=1))
            label.setColor(text)
        self._fill()
        self.ref_curve.setPen(pg.mkPen(_ink(self, RED_SLOT), width=1.6, style=Qt.PenStyle.DashLine))
        self.avg_curve.setPen(pg.mkPen(text, width=1.6))
        self.legend.setLabelTextColor(text)
        bg = QColor(base)
        bg.setAlpha(200)
        self.legend.setBrush(pg.mkBrush(bg))
        # The time view: one blue, from the background (quiet) to strong (loud).
        stops = [base, QColor("#1757ac"), QColor("#cce3fd")] if _dark(self) else \
            [base, QColor("#84b9f3"), QColor("#0e3d7e")]
        cmap = pg.ColorMap([0.0, 0.5, 1.0], [c.getRgb()[:3] for c in stops])
        self.img.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256, alpha=False))
        for items in self.marks.values():
            for _, _, label in items:
                label.setColor(text)

    def _fill(self) -> None:
        c = _color(self, QPalette.ColorRole.Highlight)
        fill = QColor(c)
        fill.setAlpha(45 if self._ref else 70)
        self.curve.setPen(pg.mkPen(c, width=1.0))  # 1 pixel: the fast path of Qt
        self.curve.setBrush(pg.mkBrush(fill))

    # guides: the band centers and the pipes, in the color of their layer
    def _place_guides(self) -> None:
        pw = self.over_w if self.time_view else self.now_w
        vb = pw.getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        w, h = max(1.0, vb.width()), max(1.0, vb.height())
        px, py = (x1 - x0) / w, (y1 - y0) / h   # data units per pixel
        fm = self.fontMetrics()
        guides = [(math.log10(f), label, slot) for f, label, slot in sorted(self.guides)
                  if SPEC_LO < f < SPEC_HI]
        items = self.marks[pw]
        while len(items) < len(guides):
            line = pg.InfiniteLine(angle=90 if pw is self.now_w else 0, movable=False)
            seg = pg.PlotDataItem()
            label = pg.TextItem(color=_color(self, QPalette.ColorRole.Text))
            for item in (line, seg, label):
                item.setZValue(10)
                vb.addItem(item, ignoreBounds=True)
            items.append((line, seg, label))
        placed: list[tuple[int, float, float]] = []
        for i, (line, seg, label) in enumerate(items):
            if i >= len(guides):
                line.hide(), seg.hide(), label.hide()
                continue
            v, text, slot = guides[i]
            pen = pg.mkPen(_ink(self, slot), width=1.5, style=Qt.PenStyle.DashLine)
            label.setText(text)
            tw = fm.horizontalAdvance(text) + 6
            if pw is self.now_w:  # a full line, its name at the top, on rows that don't overlap
                seg.hide()
                line.setPen(pen)
                line.setPos(v)
                line.setVisible(x0 < v < x1)
                sx = (v - x0) / px
                left = sx + 3 + tw > w
                tx = sx - 3 - tw if left else sx + 3
                row = 0
                while any(r == row and tx < b + 4 and tx + tw > a - 4 for r, a, b in placed):
                    row += 1
                placed.append((row, tx, tx + tw))
                label.setAnchor((1, 0) if left else (0, 0))
                label.setPos(v + (-3 if left else 3) * px, y1 - row * fm.height() * py)
                label.setVisible(x0 < v < x1)
            else:  # a short line on the right, its name on its left, no name on a name
                line.hide()
                seg.setData([x1 - 40 * px, x1], [v, v], pen=pen)
                seg.setVisible(y0 < v < y1)
                sy = (v - y0) / py
                free = all(abs(sy - b) >= fm.height() for _, _, b in placed)
                if free:
                    placed.append((0, 0.0, sy))
                label.setAnchor((1, 0.5))
                label.setPos(x1 - 44 * px, v)
                label.setVisible(free and y0 < v < y1)

    # hover and double-click
    def _hover(self, pw, pos) -> None:
        vb = pw.getViewBox()
        line, label = self.cross[pw]
        if not vb.sceneBoundingRect().contains(pos):
            line.hide(), label.hide()
            return
        p = vb.mapSceneToView(pos)
        (x0, x1), (y0, y1) = vb.viewRange()
        if pw is self.now_w:
            line.setPos(p.x())
            f = 10.0 ** p.x()
            label.setText(f"{f:.0f} Hz  {self._note(f)}")
            right = (p.x() - x0) / (x1 - x0) > 0.75
            label.setAnchor((1, 1) if right else (0, 1))
            label.setPos(p.x(), y0 + 0.04 * (y1 - y0))
        else:
            line.setPos(p.y())
            f = 10.0 ** p.y()
            label.setText(f"{f:.0f} Hz  {self._note(f)}   {-p.x():.1f} s ago")
            right = (p.x() - x0) / (x1 - x0) > 0.6
            label.setAnchor((1, 1) if right else (0, 1))
            label.setPos(p.x(), p.y())
        line.show(), label.show()

    def _click(self, pw, ev) -> None:
        if ev.double():
            x, y = pw.getViewBox().home
            pw.getViewBox().setRange(xRange=x, yRange=y, padding=0)

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Leave and obj in self.cross:
            for item in self.cross[obj]:
                item.hide()
        return super().eventFilter(obj, ev)

    @staticmethod
    def _note(f: float) -> str:
        midi = 69.0 + 12.0 * math.log2(f / 440.0)
        return f"{note_name(midi)} {int(round((midi - round(midi)) * 100)):+d} c"


class Plot(QWidget):
    """Draws one explain.Figure: what a group of knobs does. Hover to read the
    values under the mouse."""
    PAD_L, PAD_R, PAD_B = 46, 12, 20

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.fig: Figure | None = None
        self.error = ""
        self.hover: float | None = None
        self.pad_t = 34.0   # the top of the plot area, under the legend (set by _header)

    def set_figure(self, fig: Figure) -> None:
        if not self.error and _same(fig, self.fig):
            return  # 25 times per second: draw again only what changed
        self.fig, self.error = fig, ""
        self.update()

    def set_error(self, text: str) -> None:
        self.error = text
        self.update()

    def mouseMoveEvent(self, e):
        self.hover = e.position().x()
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    # axes
    def _area(self) -> QRectF:
        return QRectF(self.PAD_L, self.pad_t, max(10, self.width() - self.PAD_L - self.PAD_R),
                      max(10, self.height() - self.pad_t - self.PAD_B))

    @staticmethod
    def _t(ax, v):
        """Value -> 0..1 along the axis."""
        v = np.asarray(v, dtype=np.float64)
        if ax.log:
            return np.log(np.maximum(v, 1e-12) / ax.lo) / math.log(ax.hi / ax.lo)
        return (v - ax.lo) / (ax.hi - ax.lo)

    def _x(self, v, r: QRectF):
        return r.left() + self._t(self.fig.x, v) * r.width()

    def _y(self, v, r: QRectF):
        return r.bottom() - self._t(self.fig.y, v) * r.height()

    def _from_x(self, px: float, r: QRectF) -> float:
        ax, t = self.fig.x, (px - r.left()) / r.width()
        return ax.lo * (ax.hi / ax.lo) ** t if ax.log else ax.lo + t * (ax.hi - ax.lo)

    @staticmethod
    def _ticks(ax) -> list:
        if ax.ticks:
            return [(v, t) for v, t in ax.ticks if min(ax.lo, ax.hi) <= v <= max(ax.lo, ax.hi)]
        if ax.log:
            vals = [m * 10 ** e for e in range(-1, 6) for m in (1, 2, 5)]
            vals = [v for v in vals if ax.lo <= v <= ax.hi]
            if len(vals) > 8:
                vals = [v for v in vals if str(v)[0] in "15"]
        else:
            raw = (ax.hi - ax.lo) / 4.0
            mag = 10 ** math.floor(math.log10(raw))
            step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda st: abs(st - raw))
            first = math.ceil(ax.lo / step - 1e-9) * step
            vals = list(np.arange(first, ax.hi + step * 1e-6, step))
        out = []
        for v in vals:
            if ax.unit == "Hz" and v >= 1000:
                text = f"{v / 1000:g}k"
            else:
                text = f"{v:.4g}"
            if ax.unit and ax.unit not in ("Hz",):
                text += ax.unit if ax.unit in ("×", "%", "c") else f" {ax.unit}"
            out.append((float(v), text))
        return out

    def _header(self, p: QPainter) -> list:
        """Lay out the title, the note and the legend: [(kind, x, y, text, series)].
        Sets self.pad_t, the top of the plot area."""
        fig, w = self.fig, self.width() - 12
        fm = p.fontMetrics()
        items = [("title", 6.0, 14.0, fig.title, None)]
        y = 14.0
        if fig.note:
            nw = fm.horizontalAdvance(fig.note)
            if fm.horizontalAdvance(fig.title) + nw + 30 < w:
                items.append(("note", 6.0 + w - nw, 14.0, fig.note, None))
            else:
                y += fm.height()
                items.append(("note", 6.0, y, fig.note, None))
        x = 6.0
        y += fm.height()
        for s in fig.series:
            if not s.label:
                continue
            sw = 24 + fm.horizontalAdvance(s.label)
            if x > 6.0 and x + sw > w:
                x, y = 6.0, y + fm.height()
            items.append(("legend", x, y, s.label, s))
            x += sw
        self.pad_t = y + 12
        return items

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), _color(self, QPalette.ColorRole.Base))
        text, faint = _ink(self, INK), _ink(self, FAINT)
        grid = _color(self, QPalette.ColorRole.Mid)
        grid.setAlpha(110)
        small = p.font()
        small.setPointSizeF(max(6.5, small.pointSizeF() * 0.85))
        A = Qt.AlignmentFlag
        if self.error or self.fig is None:
            p.setPen(faint)
            p.drawText(self.rect(), A.AlignCenter | Qt.TextFlag.TextWordWrap, self.error or "")
            return
        fig = self.fig
        p.setFont(small)
        fm = p.fontMetrics()
        for kind, x, y, t, s in self._header(p):
            if kind == "legend":
                c = _ink(self, s.color)
                p.setPen(QPen(c, 2, Qt.PenStyle.DashLine if s.kind == "dash" else Qt.PenStyle.SolidLine))
                if s.kind in ("dots", "sticks"):
                    p.setBrush(c)
                    p.drawEllipse(QPointF(x + 6, y - 4), 3, 3)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                else:
                    p.drawLine(QPointF(x, y - 4), QPointF(x + 12, y - 4))
                p.setPen(text)
                p.drawText(QPointF(x + 15, y), t)
            elif kind == "title":
                f = p.font()
                p.setFont(self.font())
                p.drawText(QPointF(x, y), t)
                p.setFont(f)
            else:
                p.setPen(faint)
                p.drawText(QPointF(x, y), t)
        r = self._area()
        # spans, grid, ticks
        for sp in fig.spans:
            x0, x1 = float(self._x(max(sp.lo, fig.x.lo), r)), float(self._x(min(sp.hi, fig.x.hi), r))
            if x1 > x0:
                band = QColor(grid)
                band.setAlpha(45)
                p.fillRect(QRectF(x0, r.top(), x1 - x0, r.height()), band)
                p.setPen(faint)
                p.drawText(QPointF(x0 + 3, r.bottom() - 4), sp.label)
        if not fig.x.hidden:
            right = -1e9
            for v, t in self._ticks(fig.x):
                xx = float(self._x(v, r))
                p.setPen(QPen(grid, 1, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(xx, r.top()), QPointF(xx, r.bottom()))
                tw = fm.horizontalAdvance(t)
                if xx - tw / 2 > right + 6:   # skip a label that would touch the last one
                    p.setPen(faint)
                    p.drawText(QPointF(xx - tw / 2, r.bottom() + 3 + fm.ascent()), t)
                    right = xx + tw / 2
        if not fig.y.hidden:
            for v, t in self._ticks(fig.y):
                yy = float(self._y(v, r))
                p.setPen(QPen(grid, 1, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(r.left(), yy), QPointF(r.right(), yy))
                p.setPen(faint)
                p.drawText(QRectF(0, yy - 8, self.PAD_L - 4, 16), A.AlignRight | A.AlignVCenter, t)
        for y, t in fig.hlines:
            yy = float(self._y(y, r))
            p.setPen(QPen(faint, 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(r.left(), yy), QPointF(r.right(), yy))
            if t:
                p.drawText(QPointF(r.right() - 4 - fm.horizontalAdvance(t), yy - 3), t)
        p.setClipRect(r.adjusted(-1, -6, 1, 1))
        # marks under the data, the live mark on top; labels on rows that don't collide
        placed: list[tuple[int, float, float]] = []
        for mk in sorted(fig.marks, key=lambda m: (m.now, m.x)):
            if not fig.x.lo <= mk.x <= fig.x.hi:
                continue
            xx = float(self._x(mk.x, r))
            c = _color(self, QPalette.ColorRole.Highlight) if mk.now else _ink(self, mk.color)
            if not mk.now and mk.color == FAINT and not mk.label:
                c = QColor(grid)
            p.setPen(QPen(c, 2 if mk.now else 1, Qt.PenStyle.SolidLine if mk.now or mk.label
                          else Qt.PenStyle.DotLine))
            p.drawLine(QPointF(xx, r.top()), QPointF(xx, r.bottom()))
            if mk.label:
                w = fm.horizontalAdvance(mk.label)
                tx = xx + 3 if xx + 3 + w < r.right() else xx - 3 - w
                row = 0
                while any(rw == row and tx < b + 4 and tx + w > a - 4 for rw, a, b in placed):
                    row += 1
                placed.append((row, tx, tx + w))
                p.setPen(text)
                p.drawText(QPointF(tx, r.top() + fm.ascent() + 1 + row * fm.height()), mk.label)
        # the data
        for s in fig.series:
            self._series(p, s, r)
        p.setClipping(False)
        if fig.x.label:
            p.setPen(faint)
            p.drawText(QRectF(r.left(), r.bottom() - 16, r.width() - 4, 14), A.AlignRight | A.AlignBottom,
                       fig.x.label)
        if self.hover is not None and r.left() <= self.hover <= r.right():
            self._readout(p, r, text)

    def _series(self, p: QPainter, s, r: QRectF) -> None:
        if len(s.x) == 0:
            return
        c = _ink(self, s.color)
        xs = np.asarray(self._x(s.x, r), dtype=np.float64)
        ys = np.clip(np.asarray(self._y(s.y, r), dtype=np.float64), r.top() - 4, r.bottom() + 4)
        width = 2.0 if isinstance(s.width, np.ndarray) else float(s.width)
        if s.kind == "sticks":
            p.setPen(QPen(c, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for x, y in zip(xs, ys):
                p.drawLine(QPointF(x, r.bottom()), QPointF(x, y))
            return
        if s.kind == "dots":
            p.setPen(QPen(_color(self, QPalette.ColorRole.Base), 2))
            p.setBrush(c)
            for x, y in zip(xs, ys):
                p.drawEllipse(QPointF(x, y), 5, 5)
            p.setBrush(Qt.BrushStyle.NoBrush)
            return
        if s.kind == "fade":
            on = s.width > 0.7
            pen = QPen(c, 1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            first = None
            for i in range(len(xs) - 1):
                if on[i] or on[i + 1]:
                    first = i if first is None else first
                    pen.setWidthF(float(max(s.width[i], s.width[i + 1])))
                    p.setPen(pen)
                    p.drawLine(QPointF(xs[i], ys[i]), QPointF(xs[i + 1], ys[i + 1]))
            if first is not None and s.tag:
                p.setPen(_ink(self, INK))
                p.drawText(QPointF(xs[first] + 4, ys[first] - 4), s.tag)
            return
        join = Qt.PenJoinStyle.RoundJoin
        if len(xs) > 2 * r.width() and np.all(np.diff(xs) >= 0):
            xs, ys = _thin(xs, ys)
            # 1 pixel wide: Qt draws it 25 times faster. It matters for the sound: a Qt
            # call holds the GIL, so the audio thread waits while the window draws.
            width, join = 1.0, Qt.PenJoinStyle.BevelJoin
        path = QPainterPath(QPointF(xs[0], ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        if s.kind == "fill":
            area = QPainterPath(path)
            area.lineTo(float(xs[-1]), r.bottom())
            area.lineTo(float(xs[0]), r.bottom())
            area.closeSubpath()
            fill = QColor(c)
            fill.setAlpha(60)
            p.fillPath(area, fill)
        p.setPen(QPen(c, width, Qt.PenStyle.DashLine if s.kind == "dash" else Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, join))
        p.drawPath(path)

    def _readout(self, p: QPainter, r: QRectF, text: QColor) -> None:
        fig = self.fig
        xv = self._from_x(self.hover, r)
        p.setPen(QPen(text, 1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(self.hover, r.top()), QPointF(self.hover, r.bottom()))
        unit_x = "" if fig.x.unit in ("",) else f" {fig.x.unit}"
        lines = [f"{xv:.3g}{unit_x}"]
        for s in fig.series:
            if not s.label or len(s.x) < 2 or s.kind in ("dots",):
                continue
            if s.kind == "sticks":
                i = int(np.argmin(np.abs(np.log(np.maximum(s.x, 1e-9) / xv))))
                lines.append(f"{s.label}: {s.x[i]:.0f} {fig.x.unit}, {s.y[i]:.1f} {fig.y.unit}")
                continue
            order = np.argsort(s.x)
            if not s.x[order[0]] <= xv <= s.x[order[-1]]:
                continue
            yv = float(np.interp(xv, s.x[order], s.y[order]))
            lines.append(f"{s.label}: {yv:.3g} {fig.y.unit}".rstrip())
        fm = p.fontMetrics()
        w = max(fm.horizontalAdvance(t) for t in lines) + 10
        h = fm.height() * len(lines) + 6
        x = self.hover + 8 if self.hover + 8 + w < self.width() else self.hover - 8 - w
        box = QRectF(x, r.top() + 2, w, h)
        bg = _color(self, QPalette.ColorRole.ToolTipBase)
        bg.setAlpha(235)
        p.fillRect(box, bg)
        p.setPen(_color(self, QPalette.ColorRole.ToolTipText))
        for i, t in enumerate(lines):
            p.drawText(QPointF(box.left() + 5, box.top() + 3 + fm.ascent() + i * fm.height()), t)


# --- one knob ---

class KnobRow:
    """One knob in a grid: name, slider + number box (or a check box, a list,
    a text), and a button to go back to the preset value. A bold name differs
    from the preset."""

    def __init__(self, win: "Window", knob: Knob, grid: QGridLayout, row: int):
        self.win, self.k = win, knob
        self.value = object()  # nothing shown yet
        self.rows = 1          # grid rows it takes
        self.typed = False
        self.changed = None
        k = knob
        faint = _color(win, QPalette.ColorRole.PlaceholderText).name()
        self.label = QLabel(f"{html.escape(k.label)}&nbsp; <span style='color:{faint}; "
                            f"font-size:small'>{k.name}</span>")
        self.label.setToolTip(self._tooltip())
        self.label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.label.customContextMenuRequested.connect(self._menu)
        grid.addWidget(self.label, row, 0)
        self.slider = self.spin = self.check = self.combo = self.edit = self.picker = self.pipes = None
        if k.kind in ("int", "float"):
            self.slider = Slider(self.back_to_ref)
            if k.kind == "int":
                self.slider.setRange(int(k.lo), int(k.hi))
                self.spin = SpinBox()
                self.spin.setRange(int(k.lo), int(k.hi))
            else:
                self.slider.setRange(0, STEPS)
                self.spin = DoubleSpinBox()
                self.spin.setDecimals(k.decimals)
                self.spin.setRange(k.lo, k.hi)
                self.spin.setSingleStep(k.step)
                if k.log:
                    self.spin.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            if k.lo == 0 and "0 = off" in k.help:
                self.spin.setSpecialValueText("off")
            if k.unit:
                self.spin.setSuffix(f" {k.unit}")
            self.spin.setKeyboardTracking(False)  # apply on Enter, not on each digit
            self.spin.setFixedWidth(110)
            self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.slider.valueChanged.connect(self._from_slider)
            self.spin.valueChanged.connect(self._from_spin)
            grid.addWidget(self.slider, row, 1)
            grid.addWidget(self.spin, row, 2)
        elif k.kind == "bool":
            self.check = QCheckBox()
            self.check.toggled.connect(lambda v: self._edit(bool(v)))
            grid.addWidget(self.check, row, 1)
        elif k.kind == "choice":
            self.combo = Combo()
            for value, text in CHOICES[k.name].items():
                self.combo.addItem(text, value)
            self.combo.activated.connect(lambda i: self._edit(self.combo.itemData(i)))
            grid.addWidget(self.combo, row, 1, 1, 2)
        elif k.name == "reverb_ir":
            self.combo = Combo()
            self.combo.activated.connect(self._pick_ir)
            grid.addWidget(self.combo, row, 1, 1, 2)
        else:  # organ_chord, or a new text knob
            self.edit = QLineEdit()
            self.edit.textEdited.connect(self._typing)
            self.edit.editingFinished.connect(self._typed)
            line = QHBoxLayout()
            line.addWidget(self.edit, 1)
            grid.addLayout(line, row, 1, 1, 2)
            if k.name == "organ_chord":
                self.edit.setPlaceholderText("1  (one pipe at the root)")
                self.picker = Combo()
                self.picker.addItem("chords of the piece…", None)
                for name, ratios in CHORDS.items():
                    self.picker.addItem(name, ratios)
                    self.picker.setItemData(self.picker.count() - 1, ratios, Qt.ItemDataRole.ToolTipRole)
                self.picker.activated.connect(self._pick_chord)
                line.addWidget(self.picker)
                self.pipes = QLabel()
                self.pipes.setWordWrap(True)
                _faint(self.pipes)
                grid.addWidget(self.pipes, row + 1, 1, 1, 3)
                self.rows = 2
        self.reset = QToolButton()
        self.reset.setText("↺")
        self.reset.setAutoRaise(True)
        self.reset.setToolTip("back to the preset value")
        self.reset.clicked.connect(self.back_to_ref)
        grid.addWidget(self.reset, row, 3)
        for w in (self.label, self.slider, self.spin, self.check, self.combo, self.edit, self.picker,
                  self.reset):
            if w is not None:  # the mouse over it shows its help under the tabs
                w.setProperty("knob", k.name)
                w.installEventFilter(win)

    def _tooltip(self) -> str:
        k = self.k
        parts = [html.escape(k.help or k.name)]
        if k.kind in ("int", "float"):
            parts.append(f"From {_fmt(k.lo)} to {_fmt(k.hi)}{' (log slider)' if k.log else ''}. "
                         f"Default {_fmt(k.default)}.")
        else:
            parts.append(f"Default {html.escape(repr(k.default))}.")
        parts.append("Double-click the slider or click ↺: back to the preset value. "
                     "Right-click the name: back to the default.")
        return "".join(f"<p>{t}</p>" for t in parts)

    def editing(self) -> bool:
        """True while the user types in it: the window must not change it then."""
        return self.edit is not None and self.edit.hasFocus()

    def show(self, v) -> None:
        """Show a value that comes from the Params (not from the user)."""
        self.value = v
        k = self.k
        if self.spin is not None:
            if not k.lo <= v <= k.hi:
                k.widen(v)
                self.spin.setRange(k.lo, k.hi)
                if k.kind == "int":
                    self.slider.setRange(int(k.lo), int(k.hi))
            with quiet(self.slider, self.spin):
                self.slider.setValue(int(v) if k.kind == "int" else k.to_slider(v, STEPS))
                self.spin.setValue(v)
            self._suffix(v)
        elif self.check is not None:
            with quiet(self.check):
                self.check.setChecked(bool(v))
        elif k.name == "reverb_ir":
            self._fill_irs(v)
        elif self.combo is not None:
            with quiet(self.combo):
                self.combo.setCurrentIndex(max(0, self.combo.findData(v)))
        elif self.edit is not None:
            with quiet(self.edit):
                self.edit.setText(str(v))
                self.edit.setStyleSheet("")
            self.typed = False
        self.mark()

    def set_active(self, on: bool) -> None:
        """Grey it out when another knob makes it do nothing."""
        for w in (self.label, self.slider, self.spin):
            if w is not None and w.isEnabled() != on:
                w.setEnabled(on)

    def mark(self) -> None:
        ref = getattr(self.win.slot.ref, self.k.name)
        v = self.value
        if isinstance(v, float) and isinstance(ref, (int, float)):
            changed = abs(v - ref) > 1e-9
        else:
            changed = v != ref
        if changed != self.changed:
            self.changed = changed
            self.label.setStyleSheet("font-weight: bold; color: palette(link);" if changed else "")
            self.reset.setEnabled(changed)

    def _edit(self, v) -> None:
        if isinstance(v, type(self.value)) and v == self.value:
            return
        self.value = v
        self._suffix(v)
        self.win.set_param(self.k.name, v)
        self.win.show_help(self.k.name)
        self.mark()

    def _suffix(self, v) -> None:
        if self.k.name == "organ_note":
            self.spin.setSuffix(f"  {note_name(v)}")

    def _from_slider(self, pos: int) -> None:
        k = self.k
        v = pos if k.kind == "int" else k.from_slider(pos, STEPS)
        with quiet(self.spin):
            self.spin.setValue(v)
        self._edit(v)

    def _from_spin(self, v) -> None:
        k = self.k
        v = int(v) if k.kind == "int" else round(float(v), k.decimals)
        with quiet(self.slider):
            self.slider.setValue(v if k.kind == "int" else k.to_slider(v, STEPS))
        self._edit(v)

    def back_to_ref(self) -> None:
        self.set(getattr(self.win.slot.ref, self.k.name))

    def set(self, v) -> None:
        self.show(v)
        self.win.set_param(self.k.name, v)

    def _menu(self, pos) -> None:
        menu = QMenu(self.label)
        ref = getattr(self.win.slot.ref, self.k.name)
        menu.addAction(f"Back to the preset value ({_fmt(ref) or 'empty'})", lambda: self.set(ref))
        menu.addAction(f"Back to the default ({_fmt(self.k.default) or 'empty'})",
                       lambda: self.set(self.k.default))
        menu.exec(self.label.mapToGlobal(pos))

    # organ_chord
    @staticmethod
    def _chord_ok(text: str) -> bool:
        try:
            parse_chord(text)
            return True
        except (ValueError, ZeroDivisionError):
            return False

    def _typing(self, text: str) -> None:
        self.typed = True
        self.edit.setStyleSheet("" if self._chord_ok(text) or self.k.name != "organ_chord"
                                else "color: #d9493b;")

    def _typed(self) -> None:
        if not self.typed:
            return  # focus left, nothing typed: keep what the engine plays
        self.typed = False
        text = self.edit.text().strip()
        if self.k.name == "organ_chord" and not self._chord_ok(text):
            self.win.status(f"not a chord: {text!r}. Write ratios like 1 3/2 7/4.", error=True)
            self.show(self.value)
            return
        self._edit(text)

    def _pick_chord(self, i: int) -> None:
        ratios = self.picker.itemData(i)
        if ratios:
            self.show(ratios)
            self.win.set_param(self.k.name, ratios)
        with quiet(self.picker):
            self.picker.setCurrentIndex(0)

    # reverb_ir
    def _fill_irs(self, current: str) -> None:
        with quiet(self.combo):
            self.combo.clear()
            self.combo.addItem("the built room", "")
            for f in sorted(IR_DIR.glob("*.wav")):
                self.combo.addItem(f.stem, f.stem)
            if current and self.combo.findData(current) < 0:
                self.combo.addItem(Path(current).name, current)
            self.combo.addItem("another WAV file…", OTHER_IR)
            self.combo.setCurrentIndex(max(0, self.combo.findData(current)))

    def _pick_ir(self, i: int) -> None:
        name = self.combo.itemData(i)
        if name == OTHER_IR:
            name, _ = QFileDialog.getOpenFileName(self.win, "Impulse response (a mono or stereo WAV)",
                                                  str(Path.home()), "WAV (*.wav)")
            if not name:
                self.show(self.value)
                return
        if name:
            try:
                find_ir(name)
            except FileNotFoundError as e:
                self.win.status(str(e), error=True)
                self.show(self.value)
                return
        self.show(name)
        self.win.set_param(self.k.name, name)


# --- the window ---

class Window(QMainWindow):
    def __init__(self, player: Player, audio: Audio, preset: str | None = None):
        super().__init__()
        self.player, self.audio = player, audio
        path = Path(preset).resolve() if preset else None
        ref = Params.load(path) if path else Params()
        self.slots = {"A": Slot(player.params, ref, path),
                      "B": Slot(copy.copy(player.params), copy.copy(ref), path)}
        self.cur = "A"
        self.knobs = spec()
        self.rows: dict[str, KnobRow] = {}
        self.rec_t0 = 0.0
        self.pipes_key = None
        self.title_key = None
        self.help_key = None
        self.charts: list[tuple[Plot, object]] = []  # (plot, explain function)
        self._build()
        self.sync(force=True)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(TICK_MS)
        self.resize(1440, 960)

    @property
    def slot(self) -> Slot:
        return self.slots[self.cur]

    # build
    def _build(self) -> None:
        self._toolbar()
        tabs = QTabWidget()
        for tab, groups in layout(self.knobs).items():
            page = QWidget()
            v = QVBoxLayout(page)
            for gname, knobs in groups.items():
                box = QGroupBox(gname)
                outer = QHBoxLayout(box)
                left = QVBoxLayout()
                if gname in SECTION_HELP:
                    about = QLabel(SECTION_HELP[gname])
                    about.setWordWrap(True)
                    _faint(about)
                    left.addWidget(about)
                grid = QGridLayout()
                grid.setColumnMinimumWidth(0, 150)
                grid.setColumnStretch(1, 1)
                r = 0
                for k in knobs:
                    row = KnobRow(self, k, grid, r)
                    self.rows[k.name] = row
                    r += row.rows
                left.addLayout(grid)
                left.addStretch(1)
                outer.addLayout(left, 3)
                if CHARTS.get(gname):
                    col = QVBoxLayout()
                    for fn in CHARTS[gname]:
                        plot = Plot()
                        self.charts.append((plot, fn))
                        col.addWidget(plot)
                    outer.addLayout(col, 2)
                v.addWidget(box)
            v.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            tabs.addTab(scroll, tab)
        self.tabs = tabs

        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.TextFormat.RichText)
        self.help.setFrameShape(QFrame.Shape.StyledPanel)
        self.help.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.help.setMinimumHeight(self.help.fontMetrics().height() * 3 + 14)
        self.help.setContentsMargins(6, 4, 6, 4)
        self.help.setText("Move the mouse over a knob to read what it does.")
        _faint(self.help)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(tabs, 1)
        rv.addWidget(self.help)

        side = QSplitter(Qt.Orientation.Horizontal)
        side.addWidget(self._play_panel())
        side.addWidget(right)
        side.setStretchFactor(1, 1)
        side.setSizes([340, 1100])
        main = QSplitter(Qt.Orientation.Vertical)
        main.addWidget(side)
        main.addWidget(self._spectrum_panel())
        main.setStretchFactor(0, 1)
        main.setSizes([760, 180])
        self.setCentralWidget(main)

        self.load_label = QLabel()
        self.statusBar().addPermanentWidget(self.load_label)

    def _spectrum_panel(self) -> QWidget:
        self.spectrum = Spectrum()
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 0, 4, 0)
        views = QButtonGroup(box)
        for i, (text, tip) in enumerate((
                ("Spectrum", "The spectrum now. Hover to read a frequency and its note."),
                ("Over time", "The spectrum of the last minute, new on the right. The gusts, the "
                              "organ swell and the tremulant show as moves in time."))):
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setToolTip(tip)
            views.addButton(b, i)
            bar.addWidget(b)
        views.idClicked.connect(lambda i: (setattr(self.spectrum, "time_view", i == 1),
                                           self.spectrum.update()))
        self.guides_check = QCheckBox("bands and pipes")
        self.guides_check.setChecked(True)
        self.guides_check.setToolTip("Mark the band centers, the bourdon and the organ pipes, in the "
                                     "color of their layer.")
        bar.addWidget(self.guides_check)
        self.hold_btn = QToolButton()
        self.hold_btn.setText("Hold")
        self.hold_btn.setCheckable(True)
        self.hold_btn.setToolTip("Keep the average spectrum now as a dashed line. Then change a "
                                 "knob, or switch A/B, and compare. Click again to drop it.")
        self.hold_btn.toggled.connect(self._hold)
        bar.addWidget(self.hold_btn)
        self.hold_label = QLabel()
        _faint(self.hold_label)
        bar.addWidget(self.hold_label)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(self.spectrum, 1)
        return box

    def _hold(self, on: bool) -> None:
        if on:
            self.spectrum.hold()
            name = self.slot.path.stem if self.slot.path else "defaults"
            self.hold_label.setText(f"held at {datetime.now():%H:%M:%S}, slot {self.cur} ({name})")
        else:
            self.spectrum.ref = None
            self.hold_label.setText("")
            self.spectrum.update()

    def _toolbar(self) -> None:
        tb = self.addToolBar("main")
        tb.setMovable(False)
        tb.addWidget(QLabel(" Preset "))
        self.preset_combo = Combo()
        self.preset_combo.setMinimumWidth(190)
        self.preset_combo.activated.connect(self._pick_preset)
        tb.addWidget(self.preset_combo)
        for text, keys, slot in (("Open…", QKeySequence.StandardKey.Open, self.open_preset),
                                 ("Save", QKeySequence.StandardKey.Save, self.save),
                                 ("Save as…", QKeySequence.StandardKey.SaveAs, self.save_as),
                                 ("Revert", None, self.revert)):
            act = QAction(text, self)
            if keys is not None:
                act.setShortcut(keys)
            act.triggered.connect(slot)
            tb.addAction(act)
        tb.addSeparator()
        tb.addWidget(QLabel(" Compare "))
        self.ab = QButtonGroup(self)
        for name in self.slots:
            b = QToolButton()
            b.setText(name)
            b.setCheckable(True)
            b.setChecked(name == self.cur)
            b.setToolTip(f"Play slot {name}. Each slot has its own knobs and its own preset.")
            self.ab.addButton(b)
            tb.addWidget(b)
        self.ab.buttonClicked.connect(lambda b: self.use_slot(b.text()))
        self.copy_btn = QToolButton()
        self.copy_btn.clicked.connect(self.copy_slot)
        tb.addWidget(self.copy_btn)
        tb.addSeparator()
        self.rec_btn = QToolButton()
        self.rec_btn.setText("● Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip(f"Record what you hear to {RECORDINGS}/, as a WAV, with the knobs "
                                "in a JSON next to it (you can open it as a preset). Ctrl+R")
        self.rec_btn.setStyleSheet("QToolButton:checked { background: #c0392b; color: white; }")
        self.rec_btn.toggled.connect(self.record)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.rec_btn.toggle)
        tb.addWidget(self.rec_btn)
        reset = QToolButton()
        reset.setText("Reset engine")
        reset.setToolTip("Start a fresh engine (the gusts, the organ swell, the reverb tail start "
                         "again). Use it if the sound is stuck.")
        reset.clicked.connect(lambda: setattr(self.audio, "reset", True))
        tb.addWidget(reset)

    def _play_panel(self) -> QWidget:
        pl = self.player
        panel = QWidget()
        panel.setMinimumWidth(300)
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)

        g = QGroupBox("Play")
        gl = QVBoxLayout(g)
        self.pad = Pad()
        self.pad.moved.connect(self._pad_moved)
        self.pad.setToolTip(f"Drag to play: left/right = pitch, up = level. The wheel moves the level. "
                            f"The engine gets the level ^ {LEVEL_CURVE:g} (the number after the "
                            f"arrow): the knobs like the organ start level, and the charts, use it.")
        gl.addWidget(self.pad, 1)
        row = QHBoxLayout()
        self.auto_check = QCheckBox("autoplay")
        self.auto_check.setToolTip("Slow random wind gestures. A drag on the pad takes over.")
        self.auto_check.toggled.connect(self._autoplay)
        row.addWidget(self.auto_check)
        row.addWidget(QLabel("floor"))
        self.floor = Slider(lambda: self.floor.setValue(0))
        self.floor.setRange(0, 100)
        self.floor.setValue(int(round(pl.wanderer.floor * 100)))
        self.floor.setToolTip("Autoplay: the quietest wind level. 0 = the lulls go near silent.")
        self.floor_label = QLabel()
        self.floor.valueChanged.connect(self._floor)
        self._floor(self.floor.value())
        row.addWidget(self.floor, 1)
        row.addWidget(self.floor_label)
        gl.addLayout(row)
        v.addWidget(g, 1)

        g = QGroupBox("Organ")
        grid = QGridLayout(g)
        self.drone_btn = QPushButton("Drone")
        self.drone_btn.setCheckable(True)
        self.drone_btn.setToolTip("Bring the organ in over organ_rise_s, or out over organ_fall_s "
                                  "(the d key of the keyboard UI).")
        self.drone_btn.clicked.connect(self._drone)
        grid.addWidget(self.drone_btn, 0, 0)
        self.chord_mode = Combo()
        self.chord_mode.addItems(["no chords", "chords: piece", "chords: wander"])
        self.chord_mode.setToolTip("Chord autoplay. piece: the chords of 'For organ and brass' in "
                                   "order. wander: a random walk on the same moves.")
        self.chord_mode.activated.connect(self._chords)
        grid.addWidget(self.chord_mode, 0, 1)
        self.chord_s = DoubleSpinBox()
        self.chord_s.setRange(1.0, 120.0)
        self.chord_s.setDecimals(0)
        self.chord_s.setSuffix(" s / chord")
        self.chord_s.setValue(pl.chords.step_s if pl.chords else 10.0)
        self.chord_s.valueChanged.connect(self._chord_s)
        grid.addWidget(self.chord_s, 0, 2)
        self.chord_label = QLabel()
        _faint(self.chord_label)
        grid.addWidget(self.chord_label, 1, 0, 1, 3)
        v.addWidget(g)

        g = QGroupBox("Layers (tick to solo)")
        grid = QGridLayout(g)
        grid.setVerticalSpacing(2)
        self.solo_checks: dict[str, QCheckBox] = {}
        self.layer_bars: dict[str, Bar] = {}
        self.layer_labels: dict[str, QLabel] = {}
        for i, layer in enumerate(SOLO_LAYERS):
            c = QCheckBox(layer)
            c.setToolTip("Solo: play only the ticked layers. Nothing ticked = all of them.")
            c.toggled.connect(self._solo)
            self.solo_checks[layer] = c
            bar = Bar(LAYER_COLOR[layer])
            bar.setToolTip(f"How loud the {layer} layer is now, before the saturation and the "
                           "reverb. Faint: solo leaves it out.")
            self.layer_bars[layer] = bar
            lab = QLabel("off")
            lab.setFixedWidth(64)
            self.layer_labels[layer] = lab
            grid.addWidget(c, i, 0)
            grid.addWidget(bar, i, 1)
            grid.addWidget(lab, i, 2)
        grid.setColumnStretch(1, 1)
        v.addWidget(g)

        g = QGroupBox("Output")
        gl = QVBoxLayout(g)
        self.meters = Meters()
        gl.addWidget(self.meters)
        v.addWidget(g)
        return panel

    # the Params
    def set_param(self, name: str, value) -> None:
        with self.player.lock:
            setattr(self.slot.params, name, value)
            if name == "organ_chord" and self.player.chord_auto:
                self.player.chord_auto = False  # a chord by hand stops the chord autoplay
        self._title()

    def sync(self, force: bool = False) -> None:
        """Show the Params in the widgets. The player changes some knobs by
        itself (organ_chord in chord autoplay), and A/B or a preset change all."""
        p = self.slot.params
        for name, row in self.rows.items():
            v = getattr(p, name)
            if force or (v != row.value and not row.editing()):
                row.show(v)
        for layer, c in self.solo_checks.items():
            if c.isChecked() != (layer in p.solo):
                with quiet(c):
                    c.setChecked(layer in p.solo)
        on = p.organ_mode and p.organ_gate > 0.0
        if self.drone_btn.isChecked() != on:
            self.drone_btn.setChecked(on)
        for name, on in (("reverb_room", not p.reverb_ir), ("reverb_damping", not p.reverb_ir),
                         ("reverb_bass", not p.reverb_ir), ("organ_cavity", p.organ_organic > 0.0)):
            self.rows[name].set_active(on)
        key = (p.organ_chord, p.organ_note, p.organ_hold)
        if key != self.pipes_key:
            self.pipes_key = key
            self.rows["organ_chord"].pipes.setText(self._pipes_text(*key))
        if force:
            self._presets()
            self.copy_btn.setText(f"Copy {self.cur} → {self._other()}")
            self.copy_btn.setToolTip(f"Put the knobs of slot {self.cur} in slot {self._other()}.")
        self._title()

    @staticmethod
    def _pipes_text(chord: str, note: float, hold: bool) -> str:
        try:
            ratios = parse_chord(chord)
        except (ValueError, ZeroDivisionError):
            return ""
        if not hold:
            return f"{len(ratios)} pipe(s), over the pitch of the wind (organ_hold is off)"
        names = []
        for r in ratios:
            m = note + 12.0 * math.log2(r)
            c = int(round((m - round(m)) * 100))
            names.append(note_name(m) + (f" {c:+d}c" if c else ""))
        return "pipes: " + "   ".join(names)

    def _layers(self) -> None:
        """The level of each layer: its RMS in the engine, times the drive (about
        what reaches the output for a soft sound)."""
        synth = self.player.synth
        levels, drive, solo = dict(synth.layers), synth.drive, self.slot.params.solo
        for layer, bar in self.layer_bars.items():
            rms = levels.get(layer)
            if rms is None:  # the engine skips it: off, or whistles under their wind speed
                db = METER_DB
                text = "silent" if layer == "whistle" and self.slot.params.whistles > 0 else "off"
            else:
                db = max(METER_DB, 20.0 * math.log10(max(rms * drive, 1e-9)))
                db = max(db, bar.db - 1.5)   # fast up, slow down
                text = f"{db:5.1f} dB" if db > METER_DB else "silent"
            bar.set(db, bool(solo) and layer not in solo)
            if self.layer_labels[layer].text() != text:
                self.layer_labels[layer].setText(text)

    def show_help(self, name: str) -> None:
        """The help of a knob, under the tabs: what it does, its range, its values."""
        row = self.rows.get(name)
        if row is None:
            return
        k = row.k
        ref = getattr(self.slot.ref, name)
        key = (name, _fmt(ref), self.cur)
        if key == self.help_key:
            return
        self.help_key = key
        faint = _color(self, QPalette.ColorRole.PlaceholderText).name()
        unit = f" {k.unit}" if k.unit else ""
        if k.kind in ("int", "float"):
            facts = (f"From {_fmt(k.lo)} to {_fmt(k.hi)}{unit}{' (log slider)' if k.log else ''}. "
                     f"Default {_fmt(k.default)}. In the preset: {_fmt(ref)}.")
        else:
            facts = f"Default {html.escape(repr(k.default))}. In the preset: {html.escape(repr(ref))}."
        self.help.setText(f"<b>{html.escape(k.label)}</b> &nbsp;<span style='color:{faint}'>{name}"
                          f"</span><br>{html.escape(k.help or 'No help text in params.py yet.')}"
                          f"<br><span style='color:{faint}'>{facts}</span>")
        self.help.setPalette(self.palette())  # normal text, not the faint start text

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Enter:
            name = obj.property("knob")
            if name:
                self.show_help(name)
        return super().eventFilter(obj, ev)

    def _charts(self, force: bool = False, lv: Live | None = None) -> None:
        """Redraw the charts that are on the screen (force: all those of the tab)."""
        plots = [(pl, fn) for pl, fn in self.charts
                 if pl.isVisible() and (force or not pl.visibleRegion().isEmpty())]
        if not plots:
            return
        p = copy.copy(self.slot.params)
        lv = lv or Live.of(self.player.synth)
        for plot, fn in plots:
            try:
                plot.set_figure(fn(p, lv))
            except Exception as e:  # a chart must never stop the window
                plot.set_error(f"{fn.__name__}: {type(e).__name__}: {e}")

    def _title(self) -> None:
        dirty = {n: s.dirty(self.player.chord_auto) for n, s in self.slots.items()}
        name = self.slot.path.name if self.slot.path else "defaults"
        key = (self.cur, name, dirty[self.cur])
        if key != self.title_key:
            self.title_key = key
            self.setWindowTitle(f"wind organ · {self.cur}: {name}{' *' if dirty[self.cur] else ''}")

    def status(self, text: str, error: bool = False) -> None:
        self.statusBar().setStyleSheet("color: #d9493b;" if error else "")
        self.statusBar().showMessage(text, 10000 if error else 6000)

    # play panel
    def _pad_moved(self, x: float, y: float) -> None:
        with self.player.lock:
            self.player.autoplay = False  # take over from where the gesture is
            self.player.pitch, self.player.level = x, y

    def _autoplay(self, on: bool) -> None:
        with self.player.lock:
            pl = self.player
            if on and not pl.autoplay:  # start the gestures from where the wind is now
                pl.wanderer.tx, pl.wanderer.ty, pl.wanderer.glide = pl.pitch, pl.level, 1.0
            pl.autoplay = on

    def _floor(self, v: int) -> None:
        self.player.wanderer.floor = v / 100.0
        self.floor_label.setText(f"{v / 100.0:.2f}")

    def _drone(self) -> None:
        p = self.slot.params
        if p.organ_mode and p.organ_gate > 0.0:
            self.rows["organ_gate"].set(0.0)
        else:
            self.rows["organ_mode"].set(True)
            self.rows["organ_gate"].set(1.0)

    def _chords(self, i: int) -> None:
        pl = self.player
        if i == 0:
            with pl.lock:
                pl.chord_auto = False
            self.rows["organ_chord"].set("")  # back to the single note
            return
        mode = ("piece", "wander")[i - 1]
        with pl.lock:
            if pl.chords is None or pl.chords.mode != mode:
                pl.chords = ChordPlayer(step_s=self.chord_s.value(), mode=mode)
            pl.chords.step_s = self.chord_s.value()
            pl.chords.restart()
            pl.chord_auto, pl.chord_wait = True, 0.0
        for name, v in (("organ_mode", True), ("organ_gate", 1.0), ("organ_hold", True)):
            self.rows[name].set(v)

    def _chord_s(self, v: float) -> None:
        with self.player.lock:
            if self.player.chords is not None:
                self.player.chords.step_s = v

    def _solo(self) -> None:
        self.set_param("solo", frozenset(n for n, c in self.solo_checks.items() if c.isChecked()))

    # A/B
    def _other(self) -> str:
        return "B" if self.cur == "A" else "A"

    def use_slot(self, name: str) -> None:
        self.cur = name
        with self.player.lock:
            self.player.params = self.slot.params
        for b in self.ab.buttons():
            b.setChecked(b.text() == name)
        self.sync(force=True)

    def copy_slot(self) -> None:
        src, dst = self.slot, self.slots[self._other()]
        dst.params = copy.copy(src.params)
        dst.ref = copy.copy(src.ref)
        dst.path = src.path
        self.status(f"slot {self._other()} has the knobs of slot {self.cur} now")
        self._title()

    # presets
    def _presets(self) -> None:
        with quiet(self.preset_combo):
            self.preset_combo.clear()
            self.preset_combo.addItem("defaults", None)
            files = sorted(PRESETS.glob("*.json")) if PRESETS.is_dir() else []
            for f in files:
                self.preset_combo.addItem(f.stem, str(f.resolve()))
            path = self.slot.path
            if path is not None and self.preset_combo.findData(str(path)) < 0:
                self.preset_combo.addItem(path.name, str(path))
            self.preset_combo.setCurrentIndex(max(0, self.preset_combo.findData(
                str(path) if path else None)))

    def _pick_preset(self, i: int) -> None:
        data = self.preset_combo.itemData(i)
        if not self.load_preset(Path(data) if data else None):
            self._presets()

    def open_preset(self) -> None:
        start = str(self.slot.path.parent if self.slot.path else PRESETS)
        name, _ = QFileDialog.getOpenFileName(self, "Open a preset", start, "JSON (*.json)")
        if name:
            self.load_preset(Path(name).resolve())

    def _ask_lose(self, what: str) -> bool:
        if not self.slot.dirty(self.player.chord_auto):
            return True
        answer = QMessageBox.question(
            self, "wind organ", f"Slot {self.cur} has changes that are not saved. {what}?")
        return answer == QMessageBox.StandardButton.Yes

    def load_preset(self, path: Path | None) -> bool:
        if not self._ask_lose("Lose them"):
            return False
        try:
            new = Params.load(path) if path else Params()
        except (OSError, ValueError) as e:
            self.status(f"cannot read {path}: {e}", error=True)
            return False
        if new.reverb_ir:
            try:
                find_ir(new.reverb_ir)
            except FileNotFoundError as e:
                self.status(f"{e}. The built room plays instead.", error=True)
                new.reverb_ir = ""
        self.slot.params, self.slot.ref, self.slot.path = new, copy.copy(new), path
        with self.player.lock:
            self.player.params = new
        self.sync(force=True)
        self.status(f"slot {self.cur}: {path.name if path else 'the defaults'}")
        return True

    def revert(self) -> None:
        new = copy.copy(self.slot.ref)
        self.slot.params = new
        with self.player.lock:
            self.player.params = new
        self.sync(force=True)

    def save(self) -> None:
        if self.slot.path is None:
            self.save_as()
        else:
            self._save(self.slot.path)

    def save_as(self) -> None:
        start = str(self.slot.path or PRESETS / "new.json")
        name, _ = QFileDialog.getSaveFileName(self, "Save the preset", start, "JSON (*.json)")
        if name:
            path = Path(name).resolve()
            self._save(path.with_suffix(".json") if not path.suffix else path)

    def _save(self, path: Path) -> None:
        """Write the knobs that differ from the defaults, and the keys the file
        already had. Keys that are not knobs (the theremin keeps its mic and MIDI
        settings in the same file) stay as they are."""
        try:
            old = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            old = {}
        now, default = self.slot.params.to_dict(), Params().to_dict()
        data = {k: now.get(k, v) for k, v in old.items()}
        for k, v in now.items():
            if k not in data and v != default[k]:
                data[k] = v
        try:
            path.write_text(json.dumps(data, indent=2) + "\n")
        except OSError as e:
            self.status(f"cannot write {path}: {e}", error=True)
            return
        self.slot.path, self.slot.ref = path, copy.copy(self.slot.params)
        self.sync(force=True)
        self.status(f"saved {path}")

    # record
    def record(self, on: bool) -> None:
        if on:
            self.rec_t0 = time.monotonic()
            self.audio.rec = []
            return
        blocks, self.audio.rec = self.audio.rec, None
        self.rec_btn.setText("● Record")
        if not blocks:
            return
        from scipy.io import wavfile
        out = np.concatenate(list(blocks))
        RECORDINGS.mkdir(exist_ok=True)
        name = self.slot.path.stem if self.slot.path else "defaults"
        stem = RECORDINGS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}-{self.cur}"
        wavfile.write(stem.with_suffix(".wav"), SR, (np.clip(out, -1, 1) * 32767).astype(np.int16))
        self.slot.params.save(stem.with_suffix(".json"))
        self.status(f"saved {stem}.wav ({len(out) / SR:.1f} s), and the knobs at the end in {stem.name}.json")

    # 25 times per second
    def _tick(self) -> None:
        pl, au = self.player, self.audio
        with pl.lock:
            pitch, level, auto = pl.pitch, pl.level, pl.autoplay
            chord_auto, wait, chords = pl.chord_auto, pl.chord_wait, pl.chords
            swell = pl.synth.organ_swell
        self.pad.set_state(pitch, level, auto)
        if self.auto_check.isChecked() != auto:
            with quiet(self.auto_check):
                self.auto_check.setChecked(auto)
        peak, au.peak = au.peak, np.zeros(2)
        self.meters.feed(peak, swell)
        self._layers()
        lv = Live.of(pl.synth)
        if self.spectrum.isVisible():
            self.spectrum.guides = guides(copy.copy(self.slot.params), lv) \
                if self.guides_check.isChecked() else []
            self.spectrum.feed(au.ring)
        self.sync()
        self._charts(lv=lv)
        mode = 0 if not chord_auto or chords is None else 1 + ("piece", "wander").index(chords.mode)
        if self.chord_mode.currentIndex() != mode:
            with quiet(self.chord_mode):
                self.chord_mode.setCurrentIndex(mode)
        if chord_auto and wait > 0.0:
            text = f"the chords start in {wait:.0f} s"
        elif chord_auto and chords is not None:
            text = f"{chords.name}, {chords.step_now():.0f} s per chord"
        else:
            text = "the organ plays organ_chord (Pipes tab)"
        self.chord_label.setText(text)
        self.load_label.setText(f"DSP {au.load * 100:3.0f}%   dropouts {au.xruns}")
        if au.error:
            self.status(au.error, error=True)
            au.error = ""
        if au.rec is not None:
            s = int(time.monotonic() - self.rec_t0)
            self.rec_btn.setText(f"■ Stop {s // 60}:{s % 60:02d}")

    def closeEvent(self, e) -> None:
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)  # saves the recording
        dirty = [n for n, s in self.slots.items() if s.dirty(self.player.chord_auto)]
        if dirty:
            answer = QMessageBox.question(
                self, "wind organ",
                f"Slot {' and '.join(dirty)} has changes that are not saved. Quit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        self.timer.stop()
        e.accept()


def _app() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("wind organ")
    app.setDesktopFileName("wind-organ")
    app.setStyle(Style("Fusion"))
    return app


def run(player: Player, device=None, preset: str | None = None) -> None:
    """Open the window and play until it closes."""
    import sounddevice as sd

    # The spectrum on the GPU: less drawing in the window, so less wait for the
    # audio thread (a Qt call holds the GIL). WIND_ORGAN_OPENGL=0 turns it off.
    if os.environ.get("WIND_ORGAN_OPENGL", "1") != "0":
        pg.setConfigOptions(useOpenGL=True)
    app = _app()
    audio = Audio(player)
    win = Window(player, audio, preset)
    win.show()
    # "high" latency: a bigger buffer, so a busy window never makes a dropout.
    with sd.OutputStream(samplerate=SR, blocksize=BLOCK, channels=2, dtype="float32",
                         device=device, latency="high", callback=audio.callback):
        app.exec()


def _self_test(out_dir: str) -> None:
    """Build the window with no sound card: feed it blocks by hand, move some
    knobs, switch A/B, save a preset, and write a screenshot of each tab."""
    import random
    import tempfile

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    app = _app()
    params = Params.load(PRESETS / "cave.json")
    player = Player(params, autoplay=True, seed=1, floor=0.4)
    audio = Audio(player)
    win = Window(player, audio, str(PRESETS / "cave.json"))
    win.show()

    def run_blocks(n):
        for _ in range(n):
            audio.fill(BLOCK)
        win._tick()
        app.processEvents()

    run_blocks(200)
    assert win.windowTitle().endswith("cave.json"), win.windowTitle()
    # A knob from the GUI reaches the Params, and marks the slot as changed.
    win.rows["organ_organic"].slider.setValue(500)
    assert params.organ_organic == 0.5, params.organ_organic
    assert win.windowTitle().endswith("*")
    win.rows["low_fc"].spin.setValue(150.0)
    assert params.low_fc == 150.0
    win.rows["organ_organic"].back_to_ref()
    assert params.organ_organic == 1.0
    # A bad chord does not reach the engine.
    row = win.rows["organ_chord"]
    row.edit.setText("1 3/0")
    row._typing("1 3/0")
    row._typed()
    assert params.organ_chord == "1 3/2", params.organ_chord
    # Chord autoplay writes organ_chord, and the window shows it.
    win.chord_mode.setCurrentIndex(1)
    win._chords(1)
    run_blocks(10)
    assert player.chord_auto and row.edit.text() == params.organ_chord != "1 3/2"
    # A/B: B starts as a copy, changes in B do not touch A.
    win.use_slot("B")
    win.rows["drive"].spin.setValue(4.0)
    assert player.params is win.slots["B"].params and player.params.drive == 4.0
    assert win.slots["A"].params.drive != 4.0
    run_blocks(50)
    win.use_slot("A")
    assert win.rows["drive"].spin.value() == win.slots["A"].params.drive
    # Save keeps the keys that are not knobs, and only adds knobs that are not default.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "p.json"
        path.write_text(json.dumps({"mic_gain": 3, "drive": 1.2}))
        win._save(path)
        saved = json.loads(path.read_text())
        assert saved["mic_gain"] == 3 and saved["low_fc"] == 150.0 and "use_3band" not in saved
        assert not win.windowTitle().endswith("*")
    # An engine error plays silence, then the engine starts again.
    player.synth.render = None  # the next block fails
    run_blocks(1)
    assert audio.mute > 0
    run_blocks(int(ERROR_MUTE_S * SR / BLOCK) + 5)
    assert audio.mute == 0 and np.abs(audio.ring).max() > 0
    # The layer meters follow the engine, and solo makes the others faint.
    win.solo_checks["low"].setChecked(True)
    run_blocks(5)
    assert win.layer_bars["low"].db > METER_DB and not win.layer_bars["low"].muted
    assert win.layer_bars["mid"].muted
    win.solo_checks["low"].setChecked(False)
    # Screenshots, with some sound in the spectrum.
    player.autoplay = False
    player.pitch, player.level = 0.6, 0.8
    rng = random.Random(1)
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        run_blocks(30 + rng.randrange(5))
        name = win.tabs.tabText(i).lower()
        win.grab().save(str(out / f"gui-{i}-{name}.png"))
        win._charts(force=True)
        shown = [pl for pl, _ in win.charts if pl.isVisible()]
        assert shown and all(pl.fig is not None and not pl.error for pl in shown), \
            [pl.error for pl in shown]
        win.tabs.currentWidget().widget().grab().save(str(out / f"page-{i}-{name}.png"))
    # Hold keeps a reference curve; the time view fills with columns.
    win.hold_btn.setChecked(True)
    assert win.spectrum.ref is not None and win.hold_label.text()
    win.rows["high_band_gain"].set(1.2)
    for _ in range(40):
        run_blocks(2)
    win.grab().save(str(out / "spectrum-hold.png"))
    win.hold_btn.setChecked(False)
    assert win.spectrum.ref is None
    win.spectrum.time_view = True
    for _ in range(60):
        run_blocks(2)
    assert win.spectrum.hist is not None and win.spectrum.hist[:, -60:].max() > 0
    win.grab().save(str(out / "spectrum-time.png"))
    win.spectrum.time_view = False
    win.slots["A"].ref = copy.copy(win.slots["A"].params)  # no question on close
    win.slots["B"].ref = copy.copy(win.slots["B"].params)
    win.close()
    print(f"gui: ok, screenshots in {out}")


if __name__ == "__main__":
    _self_test(sys.argv[1] if len(sys.argv) > 1 else "gui-shots")
