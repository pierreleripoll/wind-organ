"""What the knobs do, as data for small charts: one or two charts per group of
knobs.LAYOUT. Each chart is a Figure (axes, lines, marks), drawn by gui.py.

The charts use the code of the engine (engine.py, reverb.py), not a copy of
it: the band filters, the gust LFO, the organ swell, the partials, the pipe
speech, the reverb loop. So a chart shows what the engine does with the knobs.
The random parts (gusts, flutter) use a fixed seed: the same draws each time,
so a change in the chart comes from the knob, not from chance.

    .venv/bin/python -m wind_organ.explain     # self-test

Pure: no Qt, no audio.
"""
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from . import engine as E
from .chords import parse_chord
from .knobs import note_name
from .params import Params
from .reverb import StereoReverb

BLOCK = 512    # the audio block of the CLI and the GUI: the gust LFO steps once per block
SEED = 11      # the random draws of the example traces

# Colors: a slot of the palette of gui.py, or one of these.
INK, FAINT = -1, -2
# One color per layer of Params.solo, the same in every chart and meter.
LAYER_COLOR = {"low": 0, "mid": 1, "high": 2, "bourdon": 3, "chord": 4, "whistle": 5, "organ": 6}
RED = 7


@dataclass
class Axis:
    lo: float
    hi: float
    log: bool = False
    unit: str = ""
    ticks: list = field(default_factory=list)   # [(value, text)]; empty = automatic
    hidden: bool = False
    label: str = ""        # what the axis is, when the ticks don't say it


@dataclass
class Series:
    label: str
    x: np.ndarray
    y: np.ndarray
    color: int = INK
    kind: str = "line"     # line, dash, fill, sticks, dots, fade (width per point)
    width: object = 2.0    # a number, or an array (kind "fade")
    tag: str = ""          # a short text drawn at the end of the line ("" = label)


@dataclass
class Mark:
    """A vertical line: the value now, a cutoff, a note."""
    x: float
    label: str = ""
    color: int = FAINT
    now: bool = False      # the live value: drawn bold, in the accent color


@dataclass
class Span:
    """A shaded range of x, with a name: a region where something happens."""
    lo: float
    hi: float
    label: str = ""


@dataclass
class Figure:
    title: str
    x: Axis
    y: Axis
    series: list = field(default_factory=list)
    marks: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    hlines: list = field(default_factory=list)   # [(y, text)]
    note: str = ""         # a short text in the corner: why it is flat, a value


@dataclass
class Live:
    """What the engine plays now (its read-only outputs). The charts mark it."""
    freq: float = 440.0    # pitch of the wind (Hz)
    tilt: float = 0.5      # the same, 0..1
    amp: float = 0.4       # the level in the engine
    gust: float = 1.0
    drive: float = 1.2
    swell: float = 0.0
    pressure: float = 0.0
    whistles: tuple = ()   # (f_base, threshold, width) of each edge whistle
    layers: dict = field(default_factory=dict)
    playing: bool = False  # False: the values are defaults, mark nothing

    @classmethod
    def of(cls, synth: "E.WindOrgan") -> "Live":
        """Read a running engine. It can be in another thread: only plain reads."""
        return cls(synth.freq or 440.0, synth.tilt, synth.amp, synth.gust, synth.drive,
                   synth.organ_swell, synth.pressure,
                   tuple((w.f_base, w.threshold, w.width) for w in list(synth.whistles)),
                   dict(synth.layers), synth.freq > 0.0)


# --- helpers ---

def _z1(freqs: np.ndarray) -> np.ndarray:
    return np.exp(-2j * math.pi * np.asarray(freqs, dtype=np.float64) / E.SR)


def _biquad(b, a, freqs) -> np.ndarray:
    """|H| of a biquad at freqs."""
    z = _z1(freqs)
    return np.abs((b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z))


def _bandpass(fc: float, q: float, freqs) -> np.ndarray:
    return _biquad(*E.build_biquad_bandpass(max(10.0, min(fc, E.SR * 0.45)), q, E.SR), freqs)


def _pink(freqs) -> np.ndarray:
    """|H| of the pink noise filter of the engine, with its white noise level."""
    z = _z1(freqs)
    h = E.PINK_DIRECT + sum(g / (1.0 - pole * z) for pole, g in zip(E.PINK_POLES, E.PINK_GAINS))
    return np.abs(h) * E.PINK_SCALE * 0.4


def _db(x) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-9))


def _note(f: float) -> str:
    midi = 69.0 + 12.0 * math.log2(max(f, 1.0) / 440.0)
    c = int(round((midi - round(midi)) * 100))
    return note_name(midi) + (f" {c:+d}c" if c else "")


def _chord(p: Params) -> list:
    try:
        return parse_chord(p.organ_chord)
    except (ValueError, ZeroDivisionError):
        return parse_chord("")


def _q(x: float, step: float) -> float:
    """Round a live value for a cache key: the slow charts redraw only when it
    moves by a step."""
    return round(x / step) * step


HZ = Axis(20.0, 20000.0, log=True, unit="Hz")


# --- Wind ---

def bands(p: Params, lv: Live) -> Figure:
    f = np.geomspace(20.0, 20000.0, 320)
    pink = _db(_pink(f))
    fig = Figure("The shape of the wind at the pitch and level of the pad", HZ,
                 Axis(-60.0, 12.0, unit="dB"))
    if p.use_3band:
        total = np.zeros(len(f))
        for name, (fc, q, g), k in zip(("low", "mid", "high"), E.wind_bands(p, lv.tilt, lv.amp),
                                       E.BAND_GAINS):
            db = _db(_bandpass(fc, q, f) * g * k) + pink
            total += 10.0 ** (db / 10.0)
            fig.series.append(Series(f"{name} band", f, db, LAYER_COLOR[name], tag=name))
        fig.spans.append(Span(p.mid_fc_lo, p.mid_fc_hi, "mid band range"))
    else:
        m = E.storm(p, lv.amp)[0]
        q = 1.2 + (p.mid_q_max + 1.0) * (lv.amp ** 0.6) * (1.0 + E.STORM_MIDQ * m)
        bp = _db(_bandpass(lv.freq, q, f) * 1.5 * 0.75) + pink
        b, a = butter(2, E.RUMBLE_CUTOFF / (E.SR / 2.0))
        rumble = _db(_biquad(b, a, f) * 4.0 * 0.55) + pink
        total = 10.0 ** (bp / 10.0) + 10.0 ** (rumble / 10.0)
        fig.series += [Series("band at the pitch", f, bp, LAYER_COLOR["mid"], tag="band"),
                       Series("rumble", f, rumble, LAYER_COLOR["low"], tag="rumble")]
    fig.series.append(Series("the wind (all bands)", f, 10.0 * np.log10(total + 1e-18), INK, "line",
                             2.5, tag="wind"))
    fig.marks.append(Mark(lv.freq, "pitch", now=lv.playing))
    return fig


def storm_curves(p: Params, lv: Live) -> Figure:
    """Each storm effect against the level, as a factor of the calm value."""
    amps = np.linspace(0.0, 1.0, 101)
    calm = replace(p, storm=0.0)
    rows = {k: [] for k in ("low", "mid", "high", "depth", "speed", "drive")}
    for a in amps:
        _, _, drive, depth, tau = E.storm(p, a)
        _, _, drive0, depth0, tau0 = E.storm(calm, a)
        now, ref = E.wind_bands(p, lv.tilt, a), E.wind_bands(calm, lv.tilt, a)
        for name, b, b0 in zip(("low", "mid", "high"), now, ref):
            rows[name].append(b[2] / b0[2] if b0[2] > 1e-12 else 1.0)
        rows["depth"].append(depth / depth0 if depth0 > 0 else 1.0)
        rows["speed"].append(tau0 / tau if tau > 0 else 1.0)
        rows["drive"].append(drive / drive0)
    fig = Figure("What storm does, against the level",
                 Axis(0.0, 1.0, unit="", label="level in the engine (pad level³)"),
                 Axis(0.0, 3.5, unit="×"), hlines=[(1.0, "")])
    for key, label, color, kind in (("high", "high band (hiss)", LAYER_COLOR["high"], "line"),
                                    ("mid", "mid band", LAYER_COLOR["mid"], "line"),
                                    ("low", "low band (body)", LAYER_COLOR["low"], "line"),
                                    ("depth", "gust depth", INK, "line"),
                                    ("speed", "gust speed", INK, "dash"),
                                    ("drive", "saturation", RED, "line")):
        fig.series.append(Series(label, amps, np.array(rows[key]), color, kind,
                                 tag=label.split(" (")[0]))
    fig.marks.append(Mark(lv.amp, "level now", now=lv.playing))
    if p.storm <= 0.0:
        fig.note = "storm 0: the level changes the loudness only"
    return fig


def saturation(p: Params, lv: Live) -> Figure:
    x = np.linspace(0.0, 1.5, 151)
    full = E.storm(p, 1.0)[2]
    now = lv.drive if lv.playing else E.storm(p, lv.amp)[2]
    fig = Figure("Saturation: the sound in, the sound out", Axis(0.0, 1.5, unit=""),
                 Axis(0.0, 1.05, unit=""))
    fig.series += [Series("clean (no saturation)", x, np.minimum(x, 1.0), FAINT, "dash", 1.0,
                          tag="clean"),
                   Series(f"at full level (drive {full:.2f})", x, np.tanh(x * full), RED, "dash",
                          tag="full level"),
                   Series(f"at the level now (drive {now:.2f})", x, np.tanh(x * now), RED,
                          tag="now")]
    rms = math.sqrt(sum(v * v for v in lv.layers.values()))
    if lv.playing and rms > 0:
        fig.marks.append(Mark(min(rms, 1.5), "the wind now (RMS)", now=True))
        fig.spans.append(Span(min(rms, 1.5), min(3.0 * rms, 1.5), "peaks"))
    return fig


# --- Gusts ---

def _lfo(alpha: float, depth: float, noise: np.ndarray) -> np.ndarray:
    """engine._lfo_step for a whole run of blocks at once: the one-pole on the
    noise, then the tanh. The self-test checks it against the engine, block per block."""
    state = lfilter([alpha], [1.0, alpha - 1.0], noise)
    return 1.0 + depth * np.tanh(state * math.sqrt((2.0 - alpha) / alpha) * 0.7)


def _gust_blocks(n: int, depth: float, tau: float, layers: int, sweep: float) -> tuple:
    """engine._gust then engine._gust_sweep, for n blocks of a fresh engine, with
    numpy: 50 times faster than the loop. It matters: the window computes it
    while a knob moves, and Python code in the window makes the audio thread wait.
    Returns (gust, left/right) of shapes (n,) and (n, 2)."""
    synth = E.WindOrgan(E.SR, seed=SEED)
    sr, dt = synth.sr, BLOCK / synth.sr
    extra = min(int(layers) - 1, len(synth.gust_extra_states))
    # The same draws as the engine: per block, the main layer, then each faster layer.
    noise = synth.rng.standard_normal(n * (1 + max(0, extra))).reshape(n, -1)
    g = _lfo(1.0 - math.exp(-dt / max(tau, 0.05)), depth, noise[:, 0])
    for li in range(extra):
        scale = 2.0 ** (li + 1)
        g = g + _lfo(1.0 - math.exp(-dt / max(tau / scale, 0.02)), depth / scale, noise[:, li + 1]) - 1.0
    g = 1.0 + np.clip(g - 1.0, -0.95, 0.95)
    if sweep <= 0.0:
        return g, np.stack([g, g], axis=1)
    direction = _lfo(1.0 - math.exp(-dt / E.GUST_SWEEP_DIR_TAU), 1.0,
                     synth.wind_rng.standard_normal(n)) - 1.0
    delay = min(E.GUST_SWEEP_MAX_S, sweep) * np.abs(direction) * sr / BLOCK   # blocks
    k = delay.astype(np.int64)
    i = np.arange(n)
    a, b = g[np.maximum(i - k, 0)], g[np.maximum(i - k - 1, 0)]   # before the start: the first gust
    late = a + (b - a) * (delay - k)
    front = direction >= 0.0
    return g, np.stack([np.where(front, g, late), np.where(front, late, g)], axis=1)


@lru_cache(maxsize=32)
def _gust_trace(depth: float, tau: float, layers: int, sweep: float, bright: float,
                eolian: float, seconds: float) -> tuple:
    n = int(seconds * E.SR / BLOCK)
    g, lr = _gust_blocks(n, depth, tau, layers, sweep)
    t = np.arange(n) * BLOCK / E.SR
    up = np.maximum(0.05, g) ** bright
    return t, lr, up ** E.GUST_BRIGHT_HIGH, 1.0 + eolian * (g - 1.0)


def gusts(p: Params, lv: Live) -> Figure:
    fig = Figure("30 s of gusts: the level of the wind", Axis(0.0, 30.0, unit="s"),
                 Axis(0.0, 2.5, unit="×"), hlines=[(1.0, "")])
    if not p.use_gust:
        fig.note = "gusts are off"
        fig.series.append(Series("level", np.array([0.0, 30.0]), np.ones(2), INK))
        return fig
    _, _, _, depth, tau = E.storm(p, _q(lv.amp, 0.05))
    t, lr, high, lift = _gust_trace(round(depth, 3), round(tau, 3), int(p.gust_layers),
                                    round(p.gust_sweep_s, 2), round(p.gust_bright, 2),
                                    round(p.eolian_depth, 2), 30.0)
    # The level last: on top of the others.
    if p.gust_bright > 0.0:
        fig.series.append(Series("hiss (gusts brighten)", t, high, LAYER_COLOR["high"], "line", 1.0))
    if p.eolian_depth > 0.0:
        fig.series.append(Series("band centers (gusts raise them)", t, lift, LAYER_COLOR["mid"],
                                 "line", 1.0))
    if p.gust_sweep_s > 0.0:
        fig.series += [Series("level, right", t, lr[:, 1], FAINT, width=1.5),
                       Series("level, left", t, lr[:, 0], INK, width=1.5)]
    else:
        fig.series.append(Series("level", t, lr[:, 0], INK, width=1.5))
    if p.storm > 0.0:
        fig.note = f"at the level now: depth {depth:.2f}, length {tau:.2f} s (storm)"
    return fig


@lru_cache(maxsize=32)
def _buffet_trace(depth: float, hz: float, width: float, m: float, seconds: float) -> tuple:
    synth = E.WindOrgan(E.SR, seed=SEED)
    p = Params(buffet_depth=depth, buffet_hz=hz, stereo_width=width)
    n = int(seconds * E.SR / BLOCK)
    y = np.concatenate([synth._buffet(BLOCK, m, p)[::32, 0] for _ in range(n)])
    return np.arange(len(y)) * 32.0 / E.SR, y


@lru_cache(maxsize=32)
def _qdrift_trace(depth: float, tau: float, seconds: float) -> tuple:
    synth = E.WindOrgan(E.SR, seed=SEED)
    p = Params(q_drift_depth=depth, q_drift_tau_s=tau)
    n = int(seconds * E.SR / BLOCK)
    y = np.array([synth._q_drift(BLOCK, p) for _ in range(n)])
    return np.arange(n) * BLOCK / E.SR, y


def flutter(p: Params, lv: Live) -> Figure:
    fig = Figure("2 s of flutter on the level", Axis(0.0, 2.0, unit="s"), Axis(0.0, 2.0, unit="×"),
                 hlines=[(1.0, "")])
    if p.buffet_depth <= 0.0:
        fig.note = "flutter is off (depth 0)"
        fig.series.append(Series("level", np.array([0.0, 2.0]), np.ones(2), INK))
        return fig
    m = _q(E.storm(p, lv.amp)[0], 0.05)
    t, y = _buffet_trace(round(p.buffet_depth, 3), round(p.buffet_hz, 2), 0.0, m, 2.0)
    fig.series.append(Series("level", t, y, INK, width=1.2))
    return fig


def wobble(p: Params, lv: Live) -> Figure:
    fig = Figure("20 s of wobble on the band resonance", Axis(0.0, 20.0, unit="s"),
                 Axis(0.0, 2.0, unit="×"), hlines=[(1.0, "")])
    if p.q_drift_depth <= 0.0:
        fig.note = "wobble is off (0)"
        fig.series.append(Series("resonance", np.array([0.0, 20.0]), np.ones(2), INK))
        return fig
    t, y = _qdrift_trace(round(p.q_drift_depth, 3), round(p.q_drift_tau_s, 3), 20.0)
    fig.series.append(Series("resonance (Q)", t, y, INK))
    return fig


# --- Whistles ---

def _whistle_list(p: Params, lv: Live) -> list:
    count = max(0, min(E.WHISTLE_MAX, int(p.whistles)))
    out = list(lv.whistles[:count])
    if len(out) < count:   # not born in the engine yet: the next ones, from a seed
        rng = np.random.default_rng(SEED)
        made = [E._Whistle(i, rng) for i in range(count)]
        out += [(w.f_base, w.threshold, w.width) for w in made[len(out):]]
    return out


def whistles(p: Params, lv: Live) -> Figure:
    speed = np.linspace(0.0, 1.6, 161)
    fig = Figure("Each whistle: when it sings, and its pitch",
                 Axis(0.0, 1.6, unit="", label="wind speed = level × gust"),
                 Axis(300.0, 10000.0, log=True, unit="Hz"))
    ws = _whistle_list(p, lv)
    if not ws:
        fig.note = "no whistles (number of whistles = 0)"
    for f_base, thr, width in ws:
        over = speed / thr
        on = np.clip((speed - thr) / width, 0.0, 1.0)
        on = on * on * (3.0 - 2.0 * on)
        loud = on * np.minimum(E.WHISTLE_LOUD_MAX, over ** 1.5)
        fc = f_base * np.maximum(1.0, over) ** max(0.0, p.whistle_track)
        fig.series.append(Series(f"whistle at {_note(f_base)}", speed, fc, LAYER_COLOR["whistle"],
                                 "fade", 0.6 + 2.5 * loud * max(0.1, p.whistle_level),
                                 tag=_note(f_base).split(" ")[0]))
    fig.marks.append(Mark(lv.amp * lv.gust, "wind now (level × gust)", now=lv.playing))
    fig.x.ticks = [(0.0, "calm"), (0.5, "0.5"), (1.0, "1"), (1.5, "storm")]
    return fig


def _peaks(title: str, freqs: list, q: float, color: int, names: list) -> Figure:
    f = np.geomspace(40.0, 8000.0, 400)
    fig = Figure(title, Axis(40.0, 8000.0, log=True, unit="Hz"), Axis(-40.0, 3.0, unit="dB"))
    for fc, name in zip(freqs, names):
        h = _bandpass(fc, q, f)
        fig.series.append(Series(f"{name}: {fc:.0f} Hz {_note(fc)}", f, _db(h / max(h.max(), 1e-12)),
                                 color, tag=_note(fc).split(" ")[0]))
    return fig


def bourdon(p: Params, lv: Live) -> Figure:
    f = lv.freq
    freqs, names = [f], ["root"]
    if p.use_fifth:
        freqs.append(f * 1.5)
        names.append("fifth")
    if p.third_mode > 0:
        freqs.append(f * (1.2 if p.third_mode == 1 else 1.25))
        names.append("third")
    fig = _peaks("The bourdon filters, at the pitch of the wind", freqs, p.bourdon_q,
                 LAYER_COLOR["bourdon"], names)
    if p.tone_level <= 0.0:
        fig.note = "off (bourdon level 0)"
    return fig


def wind_chord(p: Params, lv: Live) -> Figure:
    root = E.WindOrgan._root(lv.freq, p)
    ratios = _chord(p)
    fig = _peaks("The wind chord filters, over the organ root", [root * float(r) for r in ratios],
                 max(1.0, p.wind_chord_q), LAYER_COLOR["chord"], [str(r) for r in ratios])
    if p.wind_chord <= 0.0:
        fig.note = "off (wind chord level 0)"
    return fig


# --- Organ ---

def partials(p: Params, lv: Live) -> Figure:
    root = E.WindOrgan._root(lv.freq, p)
    ratios = _chord(p)
    amps0 = E.organ_partials(p, p.organ_brightness)
    norm = 1.0 / math.sqrt(len(ratios))
    fig = Figure("The partials of each pipe", Axis(30.0, 10000.0, log=True, unit="Hz"),
                 Axis(-50.0, 0.0, unit="dB"))
    xs, ys = [], []
    for r in ratios:
        f = root * float(r)
        a = E.soften(amps0, f, p.organ_tone_hz) * norm
        keep = (E.ORGAN_MULTS * f < E.SR * 0.45) & (a > 0.0)
        keep[0] = True
        xs += list(E.ORGAN_MULTS[keep] * f)
        ys += list(_db(a[keep]))
        fig.marks.append(Mark(f, _note(f).split(" ")[0], LAYER_COLOR["organ"]))
    fig.series.append(Series("partials", np.array(xs), np.array(ys), LAYER_COLOR["organ"], "sticks"))
    if p.organ_tone_hz > 0.0:
        fig.marks.append(Mark(p.organ_tone_hz, "soften above"))
    if not p.organ_mode:
        fig.note = "the organ is off"
    return fig


def swell(p: Params, lv: Live) -> Figure:
    """A gesture: the wind rises to full over 10 s, holds 10 s, falls in 3 s."""
    dt = 0.05
    t = np.arange(0.0, 40.0, dt)
    level = np.interp(t, [0, 2, 12, 22, 25, 40], [0, 0, 1, 1, 0, 0])
    s, out = 0.0, np.empty(len(t))
    for i, a in enumerate(level):
        s = E.swell_step(s, a, p, dt)
        out[i] = s
    fig = Figure("The organ swell when the wind rises, holds and falls", Axis(0.0, 40.0, unit="s"),
                 Axis(0.0, 1.05, unit=""))
    fig.series += [Series("organ swell", t, out, LAYER_COLOR["organ"], "fill", tag="organ"),
                   Series("wind level", t, level, INK, "dash", 1.2, tag="wind")]
    fig.hlines.append((p.organ_threshold, "start level"))
    if lv.playing and p.organ_mode:
        fig.note = f"swell now {lv.swell:.2f}"
    return fig


def tremulant(p: Params, lv: Live) -> Figure:
    t = np.linspace(0.0, 1.0, 400)
    w = np.sin(2.0 * math.pi * p.trem_rate * t)
    fig = Figure("1 s of tremulant", Axis(0.0, 1.0, unit="s"), Axis(-30.0, 30.0, unit="%"),
                 hlines=[(0.0, "")])
    fig.series.append(Series(f"level ±{p.trem_depth * 100:.1f}%", t, w * p.trem_depth * 100.0,
                             LAYER_COLOR["organ"], tag="level"))
    return fig


def trem_pitch(p: Params, lv: Live) -> Figure:
    t = np.linspace(0.0, 1.0, 400)
    w = np.sin(2.0 * math.pi * p.trem_rate * t)
    cents = 1200.0 * np.log2(1.0 + p.trem_pitch * w)
    fig = Figure("1 s of tremulant on the pitch", Axis(0.0, 1.0, unit="s"),
                 Axis(-35.0, 35.0, unit="c"), hlines=[(0.0, "")])
    fig.series.append(Series(f"pitch ±{abs(cents).max():.1f} cents", t, cents, INK, tag="pitch"))
    return fig


# --- Pipes ---

def chord(p: Params, lv: Live) -> Figure:
    root = E.WindOrgan._root(lv.freq, p)
    ratios = _chord(p)
    fs = [root * float(r) for r in ratios]
    lo, hi = min(fs) / 1.3, max(fs) * 1.3
    fig = Figure("The pipes of the chord", Axis(lo, hi, log=True, unit="Hz"),
                 Axis(0.0, 1.0, hidden=True))
    m0, m1 = math.ceil(69 + 12 * math.log2(lo / 440.0)), math.floor(69 + 12 * math.log2(hi / 440.0))
    keys = [(440.0 * 2.0 ** ((m - 69) / 12.0), note_name(m)) for m in range(m0, m1 + 1)]
    step = max(1, len(keys) // 12)
    fig.x.ticks = [(f, n) for i, (f, n) in enumerate(keys) if n.startswith("C") or i % step == 0]
    for f, n in keys:   # the piano notes, to read the cents
        fig.marks.append(Mark(f, "", FAINT))
    for r, f in zip(ratios, fs):
        fig.marks.append(Mark(f, f"{r}  {_note(f)}", LAYER_COLOR["organ"]))
    hold = f"held note {note_name(p.organ_note)}" if p.organ_hold else "root follows the pitch"
    fig.note = f"root {root:.1f} Hz ({hold})"
    return fig


def beat(p: Params, lv: Live) -> Figure:
    t = np.linspace(0.0, 10.0, 600)
    ranks = max(1, int(p.organ_ranks))
    offs = p.organ_beat_hz * np.linspace(-0.5, 0.5, ranks) if ranks > 1 else np.zeros(1)
    env = np.abs(np.exp(2j * math.pi * offs[:, None] * t[None, :]).sum(axis=0)) / ranks
    fig = Figure("10 s of one pipe: the beat of its ranks", Axis(0.0, 10.0, unit="s"),
                 Axis(0.0, 1.05, unit=""))
    fig.series.append(Series("level of the pipe", t, env, LAYER_COLOR["organ"], "fill"))
    if ranks == 1:
        fig.note = "one rank: no beat"
    elif p.organ_beat_hz <= 0.0:
        fig.note = "no detune: no beat"
    else:
        fig.note = "the real beat also drifts slowly, and each pipe is a bit different"
    return fig


def spread(p: Params, lv: Live) -> Figure:
    ratios = _chord(p)
    ranks = max(1, int(p.organ_ranks))
    s = max(0.0, min(1.0, p.organ_spread))
    fig = Figure("Where the pipes sit between the speakers", Axis(-1.0, 1.0, unit=""),
                 Axis(-0.5, len(ratios) - 0.5, unit=""))
    fig.x.ticks = [(-1.0, "left"), (0.0, "centre"), (1.0, "right")]
    root = E.WindOrgan._root(lv.freq, p)
    rank_pos = np.linspace(-1.0, 1.0, ranks) if ranks > 1 else np.zeros(1)
    xs, ys = [], []
    for i, r in enumerate(ratios):
        pos = ((i * E.GOLDEN) % 1.0) * 2.0 - 1.0
        pan = s * np.clip(0.5 * pos + 0.5 * rank_pos, -1.0, 1.0)
        xs += list(pan)
        ys += [i] * ranks
        fig.y.ticks.append((i, _note(root * float(r)).split(" ")[0]))
    fig.series.append(Series("a rank", np.array(xs), np.array(ys, dtype=float),
                             LAYER_COLOR["organ"], "dots"))
    if s <= 0.0:
        fig.note = "spread 0: all in the centre"
    return fig


def organic(p: Params, lv: Live) -> Figure:
    o = max(0.0, min(1.0, p.organ_organic))
    pp = np.linspace(0.0, 1.5, 151)
    w = np.array([E.pipe_voice(x, o)[2][:3] for x in pp])
    breath = 1.0 + o * E.AIR_HESITATE * (1.0 - np.array([E._smooth01((x - E.SPEAK_LO) / E.SPEAK_W)
                                                         for x in pp]))
    fig = Figure("How a pipe speaks, against the air pressure (swell × gust)",
                 Axis(0.0, 1.5, unit=""),
                 Axis(0.0, 4.0, unit="×"), hlines=[(1.0, "")])
    fig.spans += [Span(0.0, E.SPEAK_LO, "breathes"), Span(E.OVERBLOW_AT, 1.5, "overblows")]
    fig.series += [Series("fundamental", pp, w[:, 0], LAYER_COLOR["organ"], tag="fundamental"),
                   Series("octave", pp, w[:, 1], INK, tag="octave"),
                   Series("twelfth", pp, w[:, 2], INK, "dash", tag="twelfth"),
                   Series("breath", pp, breath, LAYER_COLOR["low"], "line", 1.2, tag="breath")]
    fig.x.ticks = [(0.0, "no air"), (0.5, "0.5"), (1.0, "1 (full swell)"), (1.5, "gust")]
    if p.organ_mode:
        fig.marks.append(Mark(lv.pressure, "air now", now=lv.playing))
    if o <= 0.0:
        fig.note = "0: a clean organ, the air changes nothing"
    return fig


# --- Room ---

_REVERB = None


@lru_cache(maxsize=8)
def _ir_decay(name: str) -> tuple:
    """RT60 per octave band of an impulse response file (T20 x 3)."""
    from .convolver import load_ir
    ir = load_ir(name, E.SR).mean(axis=1)
    fcs = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
    out = []
    for fc in fcs:
        sos = butter(2, [fc / math.sqrt(2) / (E.SR / 2), min(0.99, fc * math.sqrt(2) / (E.SR / 2))],
                     btype="band", output="sos")
        y = sosfilt(sos, ir)
        edc = np.cumsum(y[::-1] ** 2)[::-1]
        edc = 10.0 * np.log10(edc / max(edc[0], 1e-30) + 1e-30)
        i5, i25 = int(np.argmax(edc <= -5.0)), int(np.argmax(edc <= -25.0))
        out.append(3.0 * (i25 - i5) / E.SR if i25 > i5 else float("nan"))
    return fcs, np.array(out)


def reverb(p: Params, lv: Live) -> Figure:
    global _REVERB
    fig = Figure("How long the tail rings at each frequency (RT60)",
                 Axis(50.0, 12000.0, log=True, unit="Hz"), Axis(0.0, 13.0, unit="s"))
    if p.reverb_ir:
        try:
            fcs, rt = _ir_decay(p.reverb_ir)
            fig.series.append(Series(f"the space: {p.reverb_ir}", fcs, rt, INK, "line", tag="IR"))
            fig.series.append(Series("", fcs, rt, INK, "dots"))
        except (OSError, ValueError) as e:
            fig.note = f"cannot read the IR: {e}"
    else:
        if _REVERB is None:
            _REVERB = StereoReverb(E.SR)
        f = np.geomspace(50.0, 12000.0, 200)
        rt = _REVERB.decay_times(f, p.reverb_room, p.reverb_damping, p.reverb_bass)
        fig.series.append(Series("the built room", f, rt, INK, tag="room"))
    if p.reverb_mix <= 0.0:
        fig.note = "reverb off (level 0)"
    return fig


def highpass(p: Params, lv: Live) -> Figure:
    f = np.geomspace(10.0, 1000.0, 200)
    sos = E.subsonic_sos(p.subsonic_hp_hz, E.SR)
    z = _z1(f)
    h = np.ones(len(f), dtype=complex)
    for b0, b1, b2, a0, a1, a2 in sos:
        h *= (b0 + b1 * z + b2 * z * z) / (a0 + a1 * z + a2 * z * z)
    fig = Figure("What the speaker high-pass cuts", Axis(10.0, 1000.0, log=True, unit="Hz"),
                 Axis(-60.0, 3.0, unit="dB"))
    fig.series.append(Series("high-pass", f, _db(np.abs(h)), INK))
    fig.marks.append(Mark(p.low_fc, "low band", LAYER_COLOR["low"]))
    if p.organ_mode:
        root = E.WindOrgan._root(lv.freq, p) * float(min(_chord(p)))
        fig.marks.append(Mark(root, "lowest pipe", LAYER_COLOR["organ"]))
    return fig


# group of knobs.LAYOUT -> its charts
CHARTS = {
    "Bands": [bands],
    "Character": [storm_curves, saturation],
    "Gusts": [gusts],
    "Flutter": [flutter, wobble],
    "Edge whistles": [whistles],
    "Bourdon": [bourdon],
    "Wind chord": [wind_chord],
    "Organ": [partials],
    "Swell": [swell],
    "Tremulant": [tremulant, trem_pitch],
    "Chord": [chord],
    "Ranks": [beat, spread],
    "Wind finds a pipe": [organic],
    "Reverb": [reverb],
    "Output": [highpass],
}


def guides(p: Params, lv: Live) -> list:
    """Frequencies to mark on the live spectrum: (Hz, text, color)."""
    out = []
    if p.use_3band:
        for name, (fc, _, _) in zip(("low", "mid", "high"),
                                    E.wind_bands(p, lv.tilt, lv.amp, gust_mod=lv.gust)):
            out.append((fc, name, LAYER_COLOR[name]))
    if p.tone_level > 0.0:
        out.append((lv.freq, "bourdon", LAYER_COLOR["bourdon"]))
    if p.organ_mode or p.wind_chord > 0.0:
        root = E.WindOrgan._root(lv.freq, p)
        color = LAYER_COLOR["organ" if p.organ_mode else "chord"]
        for r in _chord(p):
            f = root * float(r)
            out.append((f, _note(f).split(" ")[0], color))
    return out


def _self_test() -> None:
    import time
    from pathlib import Path

    from .knobs import LAYOUT

    groups = [g for gs in LAYOUT.values() for g in gs]
    assert sorted(groups) == sorted(CHARTS), "one entry of CHARTS per group of LAYOUT"
    # The fast gust trace gives what the engine gives, block per block.
    for layers, sweep in ((1, 0.0), (3, 0.0), (4, 0.6), (2, 2.5)):
        synth = E.WindOrgan(E.SR, seed=SEED)
        p = Params(gust_sweep_s=sweep)
        loop = []
        for _ in range(600):
            g = synth._gust(BLOCK, 0.45, 1.3, layers)
            loop.append(synth._gust_sweep(BLOCK, g, p) if sweep > 0.0 else np.array([g, g]))
        fast = _gust_blocks(600, 0.45, 1.3, layers, sweep)[1]
        assert np.allclose(fast, np.array(loop), rtol=0.0, atol=1e-9), (layers, sweep)
    root = Path(__file__).resolve().parent.parent / "presets"
    cases = [("defaults", Params())]
    for path in sorted(root.glob("*.json")):
        cases.append((path.name, Params.load(path)))
    lives = [Live(), Live(220.0, 0.2, 0.9, 1.3, 2.0, 0.7, 1.2, ((800.0, 0.4, 0.2),),
                      {"low": 0.1, "mid": 0.05}, True)]
    slow = []
    for name, p in cases:
        p.organ_mode = True
        p.whistles = max(p.whistles, 2)
        for lv in lives:
            for fns in CHARTS.values():
                for fn in fns:
                    t0 = time.perf_counter()
                    fig = fn(p, lv)
                    dt = time.perf_counter() - t0
                    if dt > 0.05:
                        slow.append(f"{fn.__name__} {name} {dt * 1000:.0f} ms")
                    for s in fig.series:
                        assert len(s.x) == len(s.y), (fn.__name__, s.label)
                        assert np.all(np.isfinite(s.y)) or fn is reverb, (fn.__name__, name, s.label)
            assert all(math.isfinite(f) for f, _, _ in guides(p, lv))
    # A few facts the charts must show.
    p = Params(storm=0.0)
    for s in storm_curves(p, Live()).series:
        assert np.allclose(s.y, 1.0), s.label   # no storm: nothing changes with the level
    def low_peak(fc):
        low = bands(Params(low_fc=fc), Live(amp=0.5, tilt=0.0, freq=150.0)).series[0]
        return low.x[np.argmax(low.y)]
    assert low_peak(80.0) < 0.7 * low_peak(250.0), "low_fc moves the low band"
    sw = swell(Params(organ_threshold=0.5), Live()).series[0].y
    assert sw[int(5.0 / 0.05)] == 0.0 and sw[int(22.0 / 0.05)] > 0.5, "the swell waits, then builds"
    rt = reverb(Params(reverb_damping=1.0), Live()).series[0].y
    assert rt[0] > 2.0 * rt[-1], "damping: the highs die sooner"
    ir_dir = Path(__file__).resolve().parent / "irs"
    irs = sorted(ir_dir.glob("*.wav"))
    if irs:
        fig = reverb(Params(reverb_ir=irs[0].stem), Live())
        assert fig.series and not fig.note, fig.note
    assert not slow, f"too slow for a screen refresh: {slow}"
    print(f"explain: ok ({sum(len(f) for f in CHARTS.values())} charts, {len(cases)} presets)")


if __name__ == "__main__":
    _self_test()
