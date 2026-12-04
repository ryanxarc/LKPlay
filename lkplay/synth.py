"""Polyphonic synth engine: voices, global controls, FX chain."""
import queue
import time

import numpy as np
from scipy.signal import lfilter

from .dsp import (BLOCK, SR, TWO_PI, Chorus, Env, PingPong, Reverb, biquad_lp,
                  midi_to_hz, osc_block)
from . import drums
from .presets import ALL_CATEGORIES as CATEGORIES, PRESETS
from .sampler import SampleVoice

MAX_VOICES = 16

# knob index -> what it controls (Launchkey has 8 knobs)
KNOB_NAMES = ["Cutoff", "Resonance", "Attack", "Release",
              "Chorus", "Delay", "Reverb", "Volume"]


class Voice:
    def __init__(self, note, vel, preset, rng, att_scale, rel_scale):
        self.note = note
        self.vel = vel / 127.0
        self.p = preset
        self.hz = midi_to_hz(note)
        a, d, s, r = preset["amp"]
        self.aenv = Env(a * att_scale, d, s, r)
        fa, fd, fs, fr = preset["fenv"]
        self.fenv = Env(fa * att_scale, fd, fs, fr)
        self.rng = rng
        self.ph = rng.random(len(preset["osc"]))
        self.fm_ph = np.zeros((len(preset["fm"]), 2))  # FM starts in phase (no DC)
        self.lfo = rng.random()
        self.zi = np.zeros(2)
        self.nsamp = 0
        self.held = True        # key physically down
        self.sustained = False  # waiting on pedal
        self.rel_at = None
        pan = 0.5 + np.clip((note - 60) / 60.0, -0.5, 0.5) * 0.5
        self.gl = float(np.cos(pan * np.pi / 2)) * 1.4142
        self.gr = float(np.sin(pan * np.pi / 2)) * 1.4142
        self.amp = 0.3 + 0.7 * self.vel

    def release(self, r_scale=1.0):
        if self.held:
            self.rel_at = self.nsamp
        self.held = False
        self.aenv.release(r_scale)
        self.fenv.release(r_scale)

    @property
    def dead(self):
        return self.aenv.done

    def render(self, n, g):
        p = self.p
        k = np.arange(n)
        rate = p["lfo_rate"]
        lfo = np.sin(TWO_PI * (self.lfo + rate * k / SR))
        self.lfo = (self.lfo + rate * n / SR) % 1.0
        cents = (p["vib"] * 0.35 + g.mod * 55.0) * lfo
        freq = self.hz * 2.0 ** (g.bend / 12.0 + cents / 1200.0)
        if p["pitch_env"]:
            semis, tau = p["pitch_env"]
            freq = freq * 2.0 ** (semis * np.exp(-(self.nsamp + k) / (tau * SR)) / 12.0)

        sig = np.zeros(n)
        for i, o in enumerate(p["osc"]):
            if o["wave"] == "noise":
                sig += o["lvl"] * self.rng.uniform(-1.0, 1.0, n)
                continue
            f = freq * o.get("ratio", 1.0) * 2.0 ** (o.get("det", 0.0) / 1200.0)
            dt = f / SR
            t = (self.ph[i] + np.cumsum(dt)) % 1.0
            self.ph[i] = t[-1]
            pw = o.get("pw", 0.5)
            if o.get("pwm"):
                pw = 0.5 + o["pwm"] * np.sin(
                    TWO_PI * (o["pwm_rate"] * (self.nsamp + k) / SR + i * 0.37))
            sig += o["lvl"] * osc_block(o["wave"], t, dt, pw)

        for i, op in enumerate(p["fm"]):
            dtc = freq * op["cr"] / SR
            dtm = freq * op["mr"] / SR
            tc = (self.fm_ph[i, 0] + np.cumsum(dtc)) % 1.0
            tm = (self.fm_ph[i, 1] + np.cumsum(dtm)) % 1.0
            self.fm_ph[i, 0], self.fm_ph[i, 1] = tc[-1], tm[-1]
            idx = op["idx"] * (0.45 + self.vel) * np.exp(
                -(self.nsamp + k) / (op["dec"] * SR))
            sig += op["lvl"] * np.sin(TWO_PI * tc + idx * np.sin(TWO_PI * tm))

        if p["filter"]:
            fe = self.fenv.block(n)
            octs = (p["f_env"] * float(fe.mean())
                    + p["f_key"] * (self.note - 60) / 12.0
                    + g.cut_oct + g.mod * p["mod_cut"]
                    + p["lfo_cut"] * float(lfo.mean())
                    + p["f_vel"] * (self.vel - 0.5))
            fc = float(np.clip(p["cutoff"] * 2.0 ** octs, 30.0, 0.45 * SR))
            q = float(np.clip(p["q"] + g.res_add, 0.5, 20.0))
            b, a = biquad_lp(fc, q)
            sig, self.zi = lfilter(b, a, sig, zi=self.zi)

        self.nsamp += n
        out = sig * self.aenv.block(n) * (self.amp * p["gain"])
        if p["trem"]:
            out = out * (1.0 - p["trem"] * 0.5 * (1.0 + lfo))
        return out


_FFT = 4096
_WIN = np.hanning(_FFT)
_EDGES = np.unique(np.round(np.geomspace(40.0, 18000.0, 61) / (SR / _FFT)).astype(int))
_EDGES = _EDGES[_EDGES < _FFT // 2]


def _spectrum(x):
    """Log-spaced band levels 0..100 (-80 dB .. 0 dB) for the last _FFT samples."""
    mag = np.abs(np.fft.rfft(x * _WIN)) / (_FFT / 4.0)
    bands = np.maximum.reduceat(mag, _EDGES)
    db = 20.0 * np.log10(bands + 1e-9)
    return np.clip((db + 80.0) / 80.0, 0.0, 1.0) * 100.0


def _scope(x, n=128):
    """A steady slice of the waveform: locked to the note's period, auto-scaled, n points in -100..100."""
    seg = x[-2048:] - x[-2048:].mean()
    pk = float(np.abs(seg).max())
    if pk < 1e-4:
        return np.zeros(n)
    f = np.fft.rfft(seg, 4096)
    ac = np.fft.irfft(f * np.conj(f))[:1100]
    ac = ac / max(ac[0], 1e-12)
    lo, hi = SR // 2000, 1000
    win = ac[lo:hi]
    top = float(win.max())
    if top > 0.3:
        i = int(np.nonzero(win >= 0.9 * top)[0][0])              # shortest lag that is nearly as good as the best
        while i + 1 < len(win) and win[i + 1] > win[i]:
            i += 1
        period = lo + i
    else:
        period = 400                                              # noisy / inharmonic: just show a chunk
    span = int(np.clip(period * 3, 300, 1500))
    end = len(x) - span - 2 * period
    seg2 = x[max(end, 0):max(end, 0) + 2 * period + 1] - x[-2048:].mean()
    up = np.nonzero((seg2[:-1] <= 0.0) & (seg2[1:] > 0.0))[0]
    start = max(end, 0) + (int(up[0]) if len(up) else 0)
    w = x[start:start + span]
    if len(w) < span:
        return np.zeros(n)
    w = np.interp(np.linspace(0, span - 1, n), np.arange(span), w)
    return np.clip(w * (85.0 / max(pk, 0.12)), -100.0, 100.0)


def patch_vis(p):
    """What the patch graph needs to draw a sound (built-in synth patch or a loaded sampled instrument)."""
    if "inst" in p:
        inst = getattr(p["inst"], "_inst", None)
        return inst.vis() if inst else None
    waves = [o["wave"] for o in p["osc"]]
    return dict(amp=list(p["amp"]), cutoff=p["cutoff"], q=p["q"], filter=bool(p["filter"]),
                waves=waves[:3], fm=bool(p["fm"]), f_env=p["f_env"], fenv=list(p["fenv"]))


class Globals:
    bend = 0.0       # semitones
    mod = 0.0        # 0..1
    cut_oct = 0.0    # from cutoff knob
    res_add = 0.0    # from resonance knob


class DrumVoice:
    __slots__ = ("s", "pos", "gain", "gl", "gr", "group", "fade", "done")

    def __init__(self, sample, gain, pan, group):
        self.s, self.pos, self.gain, self.group = sample, 0, gain, group
        self.gl = float(np.cos(pan * np.pi / 2)) * 1.4142
        self.gr = float(np.sin(pan * np.pi / 2)) * 1.4142
        self.fade = False
        self.done = False

    def render(self, n):
        """Returns an (n, 2) block. Mono hits are panned; stereo (sampled) hits are not."""
        seg = self.s[self.pos:self.pos + n]
        out = np.zeros((n, 2))
        if seg.ndim == 2:
            out[:len(seg)] = seg * self.gain
        else:
            out[:len(seg), 0] = seg * (self.gain * self.gl)
            out[:len(seg), 1] = seg * (self.gain * self.gr)
        if self.fade:                       # choked by another hit: quick fade
            out *= np.linspace(1.0, 0.0, n)[:, None]
            self.done = True
        self.pos += n
        if self.pos >= len(self.s):
            self.done = True
        return out


_PAD_PAN = [0.32, 0.68, 0.62, 0.5, 0.38, 0.6, 0.4, 0.55,
            0.5, 0.5, 0.5, 0.5, 0.56, 0.56, 0.5, 0.5]
MAX_DRUM_VOICES = 24


class Synth:
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.events = queue.SimpleQueue()
        self.voices = []
        self.drum_voices = []
        self.g = Globals()
        self.chorus, self.delay, self.reverb = Chorus(), PingPong(), Reverb()
        self.sustain = False
        self.master = 0.9
        self.dc_z = np.zeros((1, 2))
        self.base_kits = drums.get_kits()
        self.kits = list(self.base_kits)
        self.kit = 0
        self.sounds = list(PRESETS)      # built-ins first, then downloaded instruments
        self._reorder()
        self.inst = None                 # sampled instrument of the current sound, if any
        self.program = 0
        self.on_change = None          # callback(kind: str, payload: dict)
        self.tap = None                # callback(note, vel, t): every key pressed by a person (lessons + the chord window listen here)
        self.tap_off = None            # callback(note): every key a person lets go
        self._meter = [0.0, 0.0]
        self._blocks = 0
        self._hist = np.zeros(_FFT)          # last ~85 ms of mono output, for scope + spectrum
        self._vpk = np.zeros(2)
        self._vsq = np.zeros(2)
        self._vn = 0
        self._load(0, announce=False)

    # ---------------------------------------------------- thread-safe API
    def note_on(self, note, vel, tap=True):
        if tap and self.tap is not None and vel > 0:
            self.tap(note, vel, time.monotonic())
        self.events.put(("on", note, vel))

    def note_off(self, note, tap=True):
        if tap and self.tap_off is not None:
            self.tap_off(note)
        self.events.put(("off", note))

    def cc(self, num, val):
        self.events.put(("cc", num, val))

    def pitch_bend(self, v14):
        self.events.put(("bend", v14))

    def set_program(self, idx):
        self.events.put(("prog", idx))

    def step_sound(self, delta):
        self.events.put(("step", delta))

    def step_category(self, delta):
        self.events.put(("stepcat", delta))

    def set_kit(self, idx):
        self.events.put(("kit", idx))

    def step_kit(self, delta):
        self.events.put(("kitstep", delta))

    def drum_hit(self, pad, vel):
        self.events.put(("drum", pad, vel))

    def knob(self, i, val):
        self.events.put(("knob", i, val))

    def all_off(self):
        self.events.put(("panic",))

    def set_library(self, sounds, kits):
        """Swap in the downloaded instruments (call from any thread)."""
        self.events.put(("lib", sounds, kits))

    def apply_library(self, sounds, kits):
        """Same, but only call this from the audio thread (or before audio starts)."""
        sk = self.p.get("key", self.p["name"]) if hasattr(self, "p") else None
        kk = getattr(self.kits[self.kit], "key", self.kits[self.kit].name)
        self.sounds = list(PRESETS) + list(sounds)
        self.kits = list(self.base_kits) + list(kits)
        self._reorder()
        idx = next((i for i, p in enumerate(self.sounds) if p.get("key", p["name"]) == sk), None)
        self.kit = next((i for i, k in enumerate(self.kits) if getattr(k, "key", k.name) == kk), 0)
        if idx is None:
            self._load(0, announce=False)
        else:
            self.program = idx
            self.p = self.sounds[idx]
        self._emit("library")

    def _reorder(self):
        # browsing order: by category, then alphabetically (like Play's list)
        self.order = sorted(range(len(self.sounds)),
                            key=lambda i: (CATEGORIES.index(self.sounds[i]["cat"]), self.sounds[i]["name"]))

    # ------------------------------------------------------------ internal
    def _emit(self, kind, **payload):
        if self.on_change:
            self.on_change(kind, payload)

    def knob_state(self):
        return [dict(i=i, name=KNOB_NAMES[i], v=self.kv[i], text=self.kt[i]) for i in range(8)]

    def _load(self, idx, announce=True):
        self.program = idx % len(self.sounds)
        self.p = self.sounds[self.program]
        self.inst = None
        if "inst" in self.p:
            try:
                self.inst = self.p["inst"].get()
            except Exception as e:                      # corrupt / unreadable file
                self._emit("error", msg=f"couldn't load {self.p['name']}: {e}")
                return self._load(0, announce=announce)
        self.g.cut_oct = 0.0
        self.g.res_add = 0.0
        self.att_scale = 1.0
        self.rel_scale = 1.0
        self.fxmix = dict(self.p["fx"])
        self.master = 0.9
        fx = self.fxmix
        self.kv = [0.5, 0.0, 0.5, 0.5, fx["chorus"], fx["delay"], fx["reverb"], 0.75]
        self.kt = ["+0.0 oct", "Q +0.0", "x1.00", "x1.00", f"{int(fx['chorus'] * 100)}%", f"{int(fx['delay'] * 100)}%",
                   f"{int(fx['reverb'] * 100)}%", "75%"]
        if announce:
            self._emit("sound", id=self.program, name=self.p["name"], cat=self.p["cat"], vis=patch_vis(self.p))
            self._emit("knobs", knobs=self.knob_state())

    def _drain(self):
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                return
            kind = ev[0]
            if kind == "on":
                self._note_on(ev[1], ev[2])
            elif kind == "off":
                self._note_off(ev[1])
            elif kind == "cc":
                self._cc(ev[1], ev[2])
            elif kind == "bend":
                self.g.bend = (ev[1] - 8192) / 8192.0 * 2.0
            elif kind == "prog":
                self._load(ev[1])
            elif kind == "step":
                pos = self.order.index(self.program)
                self._load(self.order[(pos + ev[1]) % len(self.order)])
            elif kind == "stepcat":
                cur = CATEGORIES.index(self.p["cat"])
                for k in range(1, len(CATEGORIES) + 1):
                    tgt = CATEGORIES[(cur + ev[1] * k) % len(CATEGORIES)]
                    cand = [i for i in self.order if self.sounds[i]["cat"] == tgt]
                    if cand:
                        self._load(cand[0])
                        break
            elif kind == "lib":
                self.apply_library(ev[1], ev[2])
            elif kind == "kit":
                self.kit = ev[1] % len(self.kits)
                self._emit("kit", id=self.kit, name=self.kits[self.kit].name)
            elif kind == "kitstep":
                self.kit = (self.kit + ev[1]) % len(self.kits)
                self._emit("kit", id=self.kit, name=self.kits[self.kit].name)
            elif kind == "drum":
                self._drum(ev[1], ev[2])
            elif kind == "knob":
                self._knob(ev[1], ev[2])
            elif kind == "panic":
                for v in self.voices:
                    v.release(self.rel_scale)

    def _drum(self, pad, vel):
        if not 0 <= pad < 16 or vel <= 0:
            return
        kit = self.kits[self.kit]
        smp = kit.pick(pad, vel)
        if smp is None:
            return
        group = kit.choke.get(pad)
        if group:
            for dv in self.drum_voices:
                if dv.group == group:
                    dv.fade = True
        if len(self.drum_voices) >= MAX_DRUM_VOICES:
            self.drum_voices.pop(0)
        gain = (0.25 + 0.75 * (vel / 127.0) ** 1.3) * 0.7
        self.drum_voices.append(DrumVoice(smp, gain, _PAD_PAN[pad], group))
        self._emit("pad", i=pad, v=vel)

    def _note_on(self, note, vel):
        if vel == 0:
            return self._note_off(note)
        if len(self.voices) >= MAX_VOICES:
            rel = [v for v in self.voices if not v.held]
            victim = (rel or self.voices)[0]
            self.voices.remove(victim)
        if self.inst is not None:
            self.voices.append(SampleVoice(note, vel, self.inst, self.att_scale, self.rel_scale))
        else:
            self.voices.append(Voice(note, vel, self.p, self.rng, self.att_scale, self.rel_scale))
        self._emit("note", n=note, on=True)

    def _note_off(self, note):
        for v in self.voices:
            if v.note == note and v.held:
                if self.sustain:
                    v.held = False
                    v.sustained = True
                else:
                    v.release(self.rel_scale)
                break
        self._emit("note", n=note, on=False)

    def _cc(self, num, val):
        if num == 1:
            self.g.mod = val / 127.0
        elif num == 64:
            self.sustain = val >= 64
            if not self.sustain:
                for v in self.voices:
                    if v.sustained:
                        v.sustained = False
                        v.release(self.rel_scale)
        elif num == 123:
            for v in self.voices:
                v.release(self.rel_scale)

    def _knob(self, i, val):
        """val is 0..1."""
        if not 0 <= i < 8:
            return
        val = min(max(float(val), 0.0), 1.0)
        if i == 0:
            self.g.cut_oct = (val - 0.5) * 6.0          # +-3 octaves
            txt = f"{self.g.cut_oct:+.1f} oct"
        elif i == 1:
            self.g.res_add = val * 8.0
            txt = f"Q +{self.g.res_add:.1f}"
        elif i == 2:
            self.att_scale = 2.0 ** ((val - 0.5) * 6.6)
            txt = f"x{self.att_scale:.2f}"
        elif i == 3:
            self.rel_scale = 2.0 ** ((val - 0.5) * 6.6)
            txt = f"x{self.rel_scale:.2f}"
        elif i in (4, 5, 6):
            self.fxmix[("chorus", "delay", "reverb")[i - 4]] = val
            txt = f"{int(val * 100)}%"
        else:
            self.master = val * 1.2
            txt = f"{int(val * 100)}%"
        self.kv[i], self.kt[i] = val, txt
        self._emit("knob", i=i, name=KNOB_NAMES[i], v=val, text=txt)

    # ---------------------------------------------------------------- audio
    def render(self, n=BLOCK):
        """Return an (n, 2) float64 block in [-1, 1]."""
        self._drain()
        mix = np.zeros((n, 2))
        for v in self.voices:
            out = v.render(n, self.g)
            if out.ndim == 2:
                mix += out
            else:
                mix[:, 0] += out * v.gl
                mix[:, 1] += out * v.gr
        self.voices = [v for v in self.voices if not v.dead]
        fx = self.fxmix
        mix = self.chorus.process(mix, fx["chorus"])
        if self.drum_voices:
            for dv in self.drum_voices:
                mix += dv.render(n)
            self.drum_voices = [d for d in self.drum_voices if not d.done]
        mix = self.delay.process(mix, fx["delay"])
        mix = self.reverb.process(mix, fx["reverb"])
        mix, self.dc_z = lfilter([1.0, -1.0], [1.0, -0.9975], mix, axis=0, zi=self.dc_z)
        out = np.tanh(mix * self.master)
        # level meter (emit ~20x/sec; decays smoothly)
        pk = np.abs(out).max(axis=0)
        self._meter = [max(float(pk[0]), self._meter[0] * 0.85), max(float(pk[1]), self._meter[1] * 0.85)]
        self._blocks += 1
        self._hist = np.concatenate((self._hist[n:], out.mean(axis=1)))
        self._vpk = np.maximum(self._vpk, pk)
        self._vsq += (out ** 2).sum(axis=0)
        self._vn += n
        if self._blocks % 4 == 0 and self.on_change:
            rms = np.sqrt(self._vsq / max(self._vn, 1))
            if self._vpk.max() < 1e-4:
                wave, spec = [0] * 128, [0] * len(_EDGES)
            else:
                wave = [int(v) for v in _scope(self._hist)]
                spec = [int(v) for v in _spectrum(self._hist)]
            live = [[round(v.nsamp / SR, 2), -1.0 if v.rel_at is None else round((v.nsamp - v.rel_at) / SR, 2)]
                    for v in self.voices[-6:]]
            self._emit("viz", voices=live, l=round(float(self._vpk[0]), 3), r=round(float(self._vpk[1]), 3),
                       rl=round(float(rms[0]), 3), rr=round(float(rms[1]), 3), wave=wave, spec=spec)
            self._vpk[:] = 0.0
            self._vsq[:] = 0.0
            self._vn = 0
        if self._blocks % 10 == 0:
            self._emit("meter", l=round(self._meter[0], 3), r=round(self._meter[1], 3))
        return out


def to_int16(block):
    return (np.clip(block, -1.0, 1.0) * 32767.0).astype(np.int16)
