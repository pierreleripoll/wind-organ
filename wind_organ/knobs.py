"""What a GUI needs to know about each knob of Params: its range and its help.

The sections and the help text come from the comments of params.py, so a new
knob shows up with its comment and no work here. Its range comes from RANGES,
its plain name from LABELS. The self-test fails until a new knob has both.

    .venv/bin/python -m wind_organ.knobs     # self-test

Pure: no Qt, no audio.
"""
import inspect
import math
import re
from dataclasses import dataclass, fields

from . import params as params_module
from .params import Params

# name: (min, max, step, log). A log knob moves by ratio, not by step: the
# frequencies, the Qs and the times. Its step only sets the decimals shown.
RANGES = {
    # wind voice
    "low_fc": (40.0, 400.0, 1.0, True),
    "low_q": (0.3, 4.0, 0.05, False),
    "high_fc": (1000.0, 8000.0, 10.0, True),
    "high_q": (0.5, 20.0, 0.1, True),
    "high_band_gain": (0.0, 1.5, 0.01, False),
    "mid_fc_lo": (80.0, 1000.0, 1.0, True),
    "mid_fc_hi": (500.0, 6000.0, 10.0, True),
    "mid_q_max": (0.0, 12.0, 0.1, False),
    # gusts
    "gust_depth": (0.0, 1.0, 0.01, False),
    "gust_tau_s": (0.1, 10.0, 0.01, True),
    "gust_layers": (1, 4, 1, False),
    "eolian_depth": (0.0, 1.0, 0.01, False),
    "gust_bright": (0.0, 1.0, 0.01, False),
    "gust_sweep_s": (0.0, 2.0, 0.01, False),
    "buffet_depth": (0.0, 1.0, 0.01, False),
    "buffet_hz": (2.0, 30.0, 0.1, False),
    "q_drift_depth": (0.0, 1.0, 0.01, False),
    "q_drift_tau_s": (0.1, 10.0, 0.01, True),
    "storm": (0.0, 1.0, 0.01, False),
    "drive": (0.5, 12.0, 0.05, True),
    "stereo_width": (0.0, 1.0, 0.01, False),
    # edge whistles
    "whistles": (0, 8, 1, False),
    "whistle_level": (0.0, 1.5, 0.01, False),
    "whistle_q": (5.0, 100.0, 0.1, True),
    "whistle_track": (0.0, 1.0, 0.01, False),
    # bourdon
    "tone_level": (0.0, 1.0, 0.01, False),
    "bourdon_q": (2.0, 60.0, 0.1, True),
    "third_mode": (0, 2, 1, False),
    # wind chord
    "wind_chord": (0.0, 1.0, 0.01, False),
    "wind_chord_q": (5.0, 120.0, 0.1, True),
    # organ
    "organ_note": (12.0, 84.0, 1.0, False),
    "organ_octave": (-4.0, 2.0, 0.1, False),
    "organ_brightness": (0.0, 1.0, 0.01, False),
    "organ_air": (0.0, 1.5, 0.01, False),
    "organ_wind": (0.0, 1.5, 0.01, False),
    "organ_level": (0.0, 1.5, 0.01, False),
    "organ_threshold": (0.0, 1.0, 0.01, False),
    "organ_rise_s": (0.0, 60.0, 0.1, False),
    "organ_fall_s": (0.0, 30.0, 0.1, False),
    "organ_gate": (0.0, 1.0, 0.01, False),
    "trem_depth": (0.0, 0.3, 0.005, False),
    "trem_rate": (0.0, 10.0, 0.1, False),
    "trem_pitch": (0.0, 0.02, 0.0005, False),
    "organ_fade_s": (0.0, 20.0, 0.1, False),
    "organ_ranks": (1, 5, 1, False),
    "organ_beat_hz": (0.0, 2.0, 0.01, False),
    "organ_spread": (0.0, 1.0, 0.01, False),
    "organ_harm7": (0.0, 1.0, 0.01, False),
    "organ_tone_hz": (0.0, 4000.0, 10.0, False),
    "organ_follow": (0.0, 1.0, 0.01, False),
    "organ_organic": (0.0, 1.0, 0.01, False),
    "organ_cavity": (0.0, 1.0, 0.01, False),
    # room and output
    "reverb_mix": (0.0, 1.0, 0.01, False),
    "reverb_room": (0.0, 1.0, 0.01, False),
    "reverb_damping": (0.0, 1.0, 0.01, False),
    "reverb_bass": (0.0, 1.0, 0.01, False),
    "wind_gain": (0.0, 2.0, 0.01, False),
    "subsonic_hp_hz": (10.0, 80.0, 1.0, False),
}

# Knobs that are a choice, not a number: value -> label.
CHOICES = {
    "third_mode": {0: "no third", 1: "minor 6:5", 2: "major 5:4"},
}

# How the GUI shows the knobs: tabs, then groups in each tab. A knob that is not
# here goes to the "other" tab, in a group named after its section of params.py.
LAYOUT = {
    "Wind": {
        "Bands": ["use_3band", "low_fc", "low_q", "mid_fc_lo", "mid_fc_hi", "mid_q_max",
                  "high_fc", "high_q", "high_band_gain"],
        "Character": ["storm", "drive", "stereo_width"],
    },
    "Gusts": {
        "Gusts": ["use_gust", "gust_depth", "gust_tau_s", "gust_layers", "eolian_depth",
                  "gust_bright", "gust_sweep_s"],
        "Flutter": ["buffet_depth", "buffet_hz", "q_drift_depth", "q_drift_tau_s"],
    },
    "Whistles": {
        "Edge whistles": ["whistles", "whistle_level", "whistle_q", "whistle_track"],
        "Bourdon": ["tone_level", "bourdon_q", "use_fifth", "third_mode"],
        "Wind chord": ["wind_chord", "wind_chord_q"],
    },
    "Organ": {
        "Organ": ["organ_mode", "organ_hold", "organ_note", "organ_octave", "organ_level",
                  "organ_brightness", "organ_air", "organ_harm7", "organ_tone_hz"],
        "Swell": ["organ_follow", "organ_threshold", "organ_wind", "organ_rise_s",
                  "organ_fall_s", "organ_gate"],
        "Tremulant": ["trem_depth", "trem_rate", "trem_pitch"],
    },
    "Pipes": {
        "Chord": ["organ_chord", "organ_fade_s"],
        "Ranks": ["organ_ranks", "organ_beat_hz", "organ_spread"],
        "Wind finds a pipe": ["organ_organic", "organ_cavity"],
    },
    "Room": {
        "Reverb": ["reverb_ir", "reverb_mix", "reverb_room", "reverb_damping", "reverb_bass"],
        "Output": ["wind_gain", "subsonic_hp_hz"],
    },
}

# The name a person reads, and the unit. The field name stays next to it, in
# grey: it is the key of the preset files.
LABELS = {
    "use_3band": ("Three bands", ""),
    "low_fc": ("Low band center", "Hz"),
    "low_q": ("Low band resonance", ""),
    "high_fc": ("High band center", "Hz"),
    "high_q": ("High band resonance", ""),
    "high_band_gain": ("High band level", ""),
    "mid_fc_lo": ("Mid band at low pitch", "Hz"),
    "mid_fc_hi": ("Mid band at high pitch", "Hz"),
    "mid_q_max": ("Mid resonance when loud", ""),
    "use_gust": ("Gusts", ""),
    "gust_depth": ("Gust depth", ""),
    "gust_tau_s": ("Gust length", "s"),
    "gust_layers": ("Gust layers", ""),
    "eolian_depth": ("Gusts raise the bands", ""),
    "gust_bright": ("Gusts brighten", ""),
    "gust_sweep_s": ("Gust travel left/right", "s"),
    "buffet_depth": ("Flutter depth", ""),
    "buffet_hz": ("Flutter speed", "Hz"),
    "q_drift_depth": ("Resonance wobble", ""),
    "q_drift_tau_s": ("Wobble length", "s"),
    "storm": ("Storm", ""),
    "drive": ("Saturation", ""),
    "stereo_width": ("Stereo width", ""),
    "whistles": ("Number of whistles", ""),
    "whistle_level": ("Whistle level", ""),
    "whistle_q": ("Whistle purity", ""),
    "whistle_track": ("Pitch follows the wind", ""),
    "tone_level": ("Bourdon level", ""),
    "bourdon_q": ("Bourdon purity", ""),
    "use_fifth": ("Add the fifth", ""),
    "third_mode": ("Add a third", ""),
    "wind_chord": ("Wind chord level", ""),
    "wind_chord_q": ("Wind chord purity", ""),
    "organ_mode": ("Organ on", ""),
    "organ_hold": ("Hold one note", ""),
    "organ_note": ("Held note", ""),
    "organ_octave": ("Octave when it follows", "oct"),
    "organ_brightness": ("Brightness", ""),
    "organ_air": ("Breath in the pipe", ""),
    "organ_wind": ("Gusts move the organ", ""),
    "organ_level": ("Organ level", ""),
    "organ_threshold": ("Wind level to start", ""),
    "organ_rise_s": ("Rise time", "s"),
    "organ_fall_s": ("Fall time", "s"),
    "organ_gate": ("Gate (in / out)", ""),
    "trem_depth": ("Tremulant on the level", ""),
    "trem_rate": ("Tremulant speed", "Hz"),
    "trem_pitch": ("Tremulant on the pitch", ""),
    "organ_chord": ("Chord (ratios)", ""),
    "organ_fade_s": ("Chord change time", "s"),
    "organ_ranks": ("Ranks per pipe", ""),
    "organ_beat_hz": ("Beat between ranks", "Hz"),
    "organ_spread": ("Stereo spread", ""),
    "organ_harm7": ("7th harmonic", ""),
    "organ_tone_hz": ("Soften partials above", "Hz"),
    "organ_follow": ("Follows the wind level", ""),
    "organ_organic": ("Wind finds a pipe", ""),
    "organ_cavity": ("Cave (bent pipe)", ""),
    "reverb_mix": ("Reverb level", ""),
    "reverb_room": ("Room size", ""),
    "reverb_damping": ("Dark tail", ""),
    "reverb_bass": ("Bass rings longer", ""),
    "reverb_ir": ("Real space (IR)", ""),
    "wind_gain": ("Master gain", ""),
    "subsonic_hp_hz": ("Speaker high-pass", "Hz"),
    "solo": ("Solo", ""),
}

# What each group of LAYOUT does, in a few words. The GUI shows it on top of
# the group, next to its chart.
SECTION_HELP = {
    "Bands": "The wind is pink noise through three bandpass filters. Low is the body, "
             "mid follows the pitch (between its two centers), high is the hiss that "
             "comes in at high pitch. The chart is the shape of the wind at the pitch "
             "and level of the pad.",
    "Character": "How the level changes the wind, not only its loudness. With storm, a "
                 "loud wind gets bigger and faster gusts, more hiss and more saturation, "
                 "and a soft wind gets muffled.",
    "Gusts": "A slow random swell on the level. The chart is 30 s of gusts with these "
             "knobs. It uses the same random draws each time, so you see what a knob "
             "changes.",
    "Flutter": "Fast moves on top of the gusts: the flapping of real wind on the level, "
               "and a slow wobble of the band resonance.",
    "Edge whistles": "The wind on wires and edges. Each whistle has its own pitch and "
                     "sings only above its own wind speed. The line is thicker where "
                     "it is louder.",
    "Bourdon": "Narrow filters on the same noise, at the pitch of the wind: a pitched "
               "whistle, like air across a bottle. More purity = a thinner peak = more "
               "pitched.",
    "Wind chord": "The wind noise rings at the notes of the chord (Pipes tab), over the "
                  "organ root. It follows the wind and the gusts, also with the organ off.",
    "Organ": "A pipe drone that the wind blows through. The chart shows the partials of "
             "each pipe. Brightness, the 7th harmonic and 'soften above' change them.",
    "Swell": "The organ is a slow color. It builds while the wind stays above the start "
             "level, and fades when the wind drops. The chart plays a wind that rises, "
             "holds and falls.",
    "Tremulant": "A regular wave on the organ level and pitch, like the tremulant stop "
                 "of an organ.",
    "Chord": "Each ratio is one pipe over the root (the held note). The chart shows the "
             "pipes as notes, with the cents away from the piano note.",
    "Ranks": "Copies of each pipe, a fraction of a Hz apart. They beat slowly against "
             "each other, like real pipes in a room.",
    "Wind finds a pipe": "From a clean synth organ (0) to wind that finds a pipe by "
                         "accident (1). The air pressure decides how a pipe speaks: it "
                         "breathes, then speaks, then overblows to the octave in strong "
                         "gusts.",
    "Reverb": "The room after the sound. Room size makes the tail longer, dark tail "
              "makes the highs die sooner, bass makes the lows ring longer.",
    "Output": "The master gain, and a high-pass that keeps from the speakers the "
              "sub-bass you can't hear.",
}

# The layers that Params.solo knows.
SOLO_LAYERS = ("low", "mid", "high", "bourdon", "chord", "whistle", "organ")

NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


@dataclass
class Knob:
    name: str
    kind: str            # "bool", "int", "float", "str", "choice", "solo"
    default: object
    section: str
    help: str = ""
    label: str = ""      # the name a person reads (LABELS)
    unit: str = ""
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.01
    log: bool = False

    @property
    def decimals(self) -> int:
        """Decimals to show, from the step: 0.01 -> 2, 0.0005 -> 4, 10 -> 0."""
        if self.kind != "float" or self.step >= 1.0:
            return 0
        return max(0, -math.floor(math.log10(self.step) + 1e-9))

    def to_slider(self, value: float, steps: int) -> int:
        """Value -> slider position 0..steps."""
        lo, hi = self.lo, self.hi
        value = min(hi, max(lo, value))
        if self.log:
            t = math.log(value / lo) / math.log(hi / lo)
        else:
            t = (value - lo) / (hi - lo)
        return int(round(t * steps))

    def from_slider(self, pos: int, steps: int) -> float:
        """Slider position -> value, rounded so a saved preset stays readable."""
        t = pos / steps
        if self.log:
            v = self.lo * (self.hi / self.lo) ** t
            v = round(float(f"{v:.3g}"), self.decimals)  # 3 significant digits at most
            return min(self.hi, max(self.lo, v))
        v = self.lo + t * (self.hi - self.lo)
        v = round(round(v / self.step) * self.step, self.decimals)
        return min(self.hi, max(self.lo, v))

    def widen(self, value: float) -> None:
        """Make the range hold value (a preset can go past the usual range)."""
        if self.kind not in ("int", "float"):
            return
        if value < self.lo:
            self.lo = value if not self.log or value > 0 else self.lo
        if value > self.hi:
            self.hi = value


def note_name(midi: float) -> str:
    """38 -> 'D2', 48 -> 'C3'."""
    n = int(round(midi))
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}"


def layout(knobs: list[Knob]) -> dict[str, dict[str, list[Knob]]]:
    """LAYOUT with Knob objects. Knobs not in LAYOUT go to the "other" tab.
    solo is not in it: the GUI shows it on its own."""
    by_name = {k.name: k for k in knobs}
    out: dict[str, dict[str, list[Knob]]] = {}
    placed = {"solo"}
    for tab, groups in LAYOUT.items():
        for group, names in groups.items():
            ks = [by_name[n] for n in names if n in by_name]
            if ks:
                out.setdefault(tab, {})[group] = ks
                placed.update(n for n in names)
    for k in knobs:
        if k.name not in placed:
            out.setdefault("other", {}).setdefault(k.section, []).append(k)
    return out


def _comments() -> tuple[dict[str, str], dict[str, str]]:
    """Read params.py: field -> section, field -> help (its comments)."""
    src = inspect.getsource(params_module)
    section = "other"
    pending: list[str] = []
    sections: dict[str, str] = {}
    helps: dict[str, str] = {}
    in_class = False
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("class Params"):
            in_class = True
            continue
        if not in_class:
            continue
        if s.startswith("def "):
            break
        m = re.match(r"# -+ (.+?) -+$", s)
        if m:
            section = m.group(1).split(":")[0].strip()
            pending = []
            continue
        if s.startswith("#"):
            pending.append(s.lstrip("#").strip())
            continue
        if not s:
            pending = []
            continue
        m = re.match(r"(\w+)\s*:\s*[^=]+=.*?(?:#\s*(.*))?$", s)
        if m:
            name, inline = m.group(1), m.group(2)
            text = " ".join(pending + ([inline] if inline else []))
            sections[name] = section
            helps[name] = text
            pending = []
    return sections, helps


def spec() -> list[Knob]:
    """One Knob per field of Params, in the order of params.py."""
    sections, helps = _comments()
    out = []
    for f in fields(Params):
        default = Params().__getattribute__(f.name)
        section = sections.get(f.name, "other")
        label, unit = LABELS.get(f.name, (f.name, ""))
        k = Knob(f.name, "float", default, section, helps.get(f.name, ""), label, unit)
        if f.name == "solo":
            k.kind = "solo"
        elif f.name in CHOICES:
            k.kind = "choice"
        elif isinstance(default, bool):
            k.kind = "bool"
        elif isinstance(default, str):
            k.kind = "str"
        elif isinstance(default, int):
            k.kind = "int"
        if k.kind in ("int", "float", "choice"):
            if f.name in RANGES:
                k.lo, k.hi, k.step, k.log = RANGES[f.name]
            else:
                # A new knob with no range yet: 0 .. a bit over its default.
                k.lo = min(0.0, default)
                k.hi = max(1.0, abs(default) * 4.0)
                k.step = 1 if k.kind == "int" else 0.01
            if k.kind == "int":
                k.step = 1
        out.append(k)
    return out


def _self_test() -> None:
    import json
    from pathlib import Path

    knobs = spec()
    names = [k.name for k in knobs]
    assert names == [f.name for f in fields(Params)], "one knob per field, in order"
    by_name = {k.name: k for k in knobs}
    for name in RANGES:
        assert name in by_name, f"RANGES has {name}, Params does not"
    for k in knobs:
        if k.kind in ("int", "float"):
            assert k.lo <= k.default <= k.hi, f"{k.name}: default {k.default} out of range"
            assert not k.log or k.lo > 0, f"{k.name}: a log range must be > 0"
            for pos in (0, 500, 1000):
                v = k.from_slider(pos, 1000)
                assert k.lo <= v <= k.hi, (k.name, pos, v)
            # The slider gives back the default, or its nearest step.
            v = k.from_slider(k.to_slider(k.default, 1000), 1000)
            tol = 0.01 * k.default if k.log else k.step
            assert abs(v - k.default) <= tol + 1e-9, (k.name, k.default, v)
    missing = [n for n, k in by_name.items() if k.kind in ("int", "float") and n not in RANGES]
    assert not missing, f"no range in RANGES for {missing}"
    no_label = [n for n in names if n not in LABELS]
    assert not no_label, f"no label in LABELS for {no_label}"
    groups = [g for gs in LAYOUT.values() for g in gs]
    assert sorted(groups) == sorted(SECTION_HELP), "one SECTION_HELP per group of LAYOUT"
    tabs = layout(knobs)
    assert "other" not in tabs, f"not in LAYOUT: {[k.name for g in tabs['other'].values() for k in g]}"
    shown = [k.name for g in tabs.values() for ks in g.values() for k in ks]
    assert len(shown) == len(set(shown)) == len(knobs) - 1, "each knob once, solo apart"
    # Every value of the presets fits in its range.
    root = Path(__file__).resolve().parent.parent / "presets"
    for path in sorted(root.glob("*.json")):
        for name, v in json.loads(path.read_text()).items():
            k = by_name.get(name)
            if k and k.kind in ("int", "float"):
                assert k.lo <= v <= k.hi, f"{path.name}: {name} {v} out of {k.lo}..{k.hi}"
    assert by_name["low_fc"].section == "wind voice"
    assert by_name["organ_cavity"].section == "organ"
    assert note_name(38) == "D2" and note_name(48) == "C3"
    print(f"knobs: ok ({len(knobs)} knobs in {len(tabs)} tabs)")


if __name__ == "__main__":
    _self_test()
