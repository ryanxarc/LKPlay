"""Sample playback for SoundFont instruments (melodic voices + drum kits)."""
import threading

import numpy as np
from scipy.signal import lfilter

from .dsp import BLOCK, SR, biquad_lp
from .sf2 import SF2

_AR = np.arange(BLOCK * 4, dtype=np.float64)
_K100DB = 11.5129            # ln(10**(100/20)): SF2 envelopes are linear in dB
_INV16 = 1.0 / 32768.0


def _pan_gains(pan):
    """Equal-power pan, pan in -0.5..0.5 -> (left, right); hard sides are 1.0."""
    x = (pan + 0.5) * np.pi / 2
    return float(np.cos(x)), float(np.sin(x))


def _env_pre(t, z, att_scale=1.0):
    """Volume envelope (delay, attack, hold, decay -> sustain) at times t (sec)."""
    att = max(z["att"] * att_scale, 0.001)
    h_end = z["delay"] + att + z["hold"]
    sus = 10.0 ** (-z["sus"] / 200.0)
    ramp = np.clip((t - z["delay"]) / att, 0.0, 1.0)
    dec = np.exp(-(_K100DB / max(z["dec"], 0.002)) * np.maximum(t - h_end, 0.0))
    return ramp * np.maximum(dec, sus)


class Zone:
    """One sample zone prepared for playback."""

    def __init__(self, pcm, z):
        self.z = z
        self.data = pcm[z["start"]:z["end"]]
        self.n = len(self.data)
        self.loop = z["mode"] in (1, 3) and 8 <= z["le"] - z["ls"] and 0 <= z["ls"] and z["le"] <= self.n - 2
        self.ls, self.le = z["ls"], z["le"]
        self.ll = max(self.le - self.ls, 1)
        self.until_release = z["mode"] == 3
        self.gain = 10.0 ** (-z["atten"] / 200.0)
        self.gl, self.gr = _pan_gains(z["pan"])
        self.fc_hz = 8.176 * 2.0 ** (z["fc"] / 1200.0)
        self.q = 10.0 ** (z["q"] / 200.0) * 0.707 if z["q"] > 0 else 0.707

    def step_for(self, note):
        z = self.z
        cents = (note - z["root"]) * z["scale"] + z["cents"]
        return z["rate"] / SR * 2.0 ** (cents / 1200.0)


class Instrument:
    """A melodic preset: zones indexed by MIDI note."""

    def __init__(self, name, zones, pcm):
        self.name = name
        self.zones = [Zone(pcm, z) for z in zones]
        self.by_note = [[zn for zn in self.zones if zn.z["klo"] <= n <= zn.z["khi"]] for n in range(128)]
        self.norm = self._normalize()

    def _normalize(self):
        """Pick a gain so every instrument lands at a similar loudness."""
        zs = self.zones
        if not zs:
            return 1.0
        pick = zs[::max(1, len(zs) // 40)]
        levels = []
        for zn in pick:
            seg = np.asarray(zn.data[: int(0.3 * zn.z["rate"])], dtype=np.float64) * _INV16
            if len(seg):
                r = float(np.sqrt(np.mean(seg ** 2))) * zn.gain
                if r > 1e-5:
                    levels.append(r)
        if not levels:
            return 1.0
        return float(np.clip(0.22 / np.median(levels), 0.15, 12.0))

    def vis(self):
        """Envelope + filter of the zone that plays middle C, for the patch graph."""
        zs = self.voices_zones(60, 100) or self.by_note[60] or self.zones
        if not zs:
            return None
        z = zs[0].z
        sus_cb = z["sus"]
        dec = z["dec"] * min(1.0, max(sus_cb, 1) / 1000.0)
        fc = 8.176 * 2.0 ** (z["fc"] / 1200.0)
        return dict(amp=[round(z["att"], 3), round(dec, 3), round(10.0 ** (-sus_cb / 200.0), 3), round(z["rel"], 3)],
                    cutoff=round(fc, 1), q=round(10.0 ** (z["q"] / 200.0) * 0.707, 2), filter=fc < 17000,
                    waves=["sample"], fm=False, f_env=0.0, sampled=True)

    def voices_zones(self, note, vel):
        return [zn for zn in self.by_note[note] if zn.z["vlo"] <= vel <= zn.z["vhi"]]


class _Layer:
    __slots__ = ("zn", "pos", "step", "amp", "loop", "env_att", "zi", "done", "rel_t", "rel_lvl", "rel_k")

    def __init__(self, zn, note, amp, att_scale):
        self.zn = zn
        self.pos = 0.0
        self.step = zn.step_for(note)
        self.amp = amp * zn.gain
        self.loop = zn.loop
        self.env_att = att_scale
        self.zi = np.zeros(2)
        self.done = False
        self.rel_t = None


class SampleVoice:
    """Same interface as synth.Voice, but plays recorded samples."""
    stereo = True

    def __init__(self, note, vel, inst, att_scale=1.0, rel_scale=1.0):
        self.note = note
        self.vel = vel / 127.0
        self.held = True
        self.sustained = False
        self.rel_at = None
        self.nsamp = 0
        amp = (self.vel ** 2) * inst.norm
        self.layers = [_Layer(zn, note, amp, att_scale) for zn in inst.voices_zones(note, vel)]

    def release(self, r_scale=1.0):
        if self.held:
            self.rel_at = self.nsamp
        self.held = False
        t = self.nsamp / SR
        for ly in self.layers:
            if ly.rel_t is not None or ly.done:
                continue
            z = ly.zn.z
            ly.rel_lvl = float(_env_pre(np.array([t]), z, ly.env_att)[0])
            ly.rel_t = t
            ly.rel_k = _K100DB / (max(z["rel"], 0.012) * r_scale)
            if ly.zn.until_release:
                ly.loop = False

    @property
    def dead(self):
        return all(ly.done for ly in self.layers)

    def render(self, n, g):
        out = np.zeros((n, 2))
        ar = _AR[:n]
        t = (self.nsamp + ar) / SR
        bend = 2.0 ** (g.bend / 12.0) if g.bend else 1.0
        for ly in self.layers:
            if ly.done:
                continue
            zn = ly.zn
            step = ly.step * bend
            p = ly.pos + step * ar
            newpos = ly.pos + step * n
            if ly.loop:
                wrap = p >= zn.le
                if wrap.any():
                    p = np.where(wrap, zn.ls + (p - zn.ls) % zn.ll, p)
                if newpos >= zn.le:
                    newpos = zn.ls + (newpos - zn.ls) % zn.ll
            i0 = p.astype(np.intp)
            over = i0 >= zn.n - 1
            if over.any():
                i0 = np.minimum(i0, zn.n - 2)
                if over.all():
                    ly.done = True
                    continue
            fr = p - i0
            a = np.take(zn.data, i0).astype(np.float64)
            b = np.take(zn.data, i0 + 1).astype(np.float64)
            s = (a + (b - a) * fr) * _INV16
            if over.any():
                s = np.where(over, 0.0, s)
            if ly.rel_t is None:
                env = _env_pre(t, zn.z, ly.env_att)
            else:
                env = ly.rel_lvl * np.exp(-ly.rel_k * np.maximum(t - ly.rel_t, 0.0))
                if env[-1] < 1e-4:
                    ly.done = True
            s *= env * ly.amp
            # tone shaping: SF2 filter + the cutoff / resonance knobs
            fc = zn.fc_hz * 2.0 ** g.cut_oct
            if fc < 0.4 * SR:
                q = min(zn.q + g.res_add, 14.0)
                bq, aq = biquad_lp(max(fc, 40.0), q)
                s, ly.zi = lfilter(bq, aq, s, zi=ly.zi)
            else:
                ly.zi[:] = 0.0
            ly.pos = newpos
            out[:, 0] += s * zn.gl
            out[:, 1] += s * zn.gr
        self.nsamp += n
        return out


# ====================================================================== kits
KIT_NAMES = ["Crash", "Ride", "Hi Tom", "Mid Tom", "Floor Tom", "Ride Bell", "Splash", "Cowbell",
             "Kick", "Snare", "Snare 2", "Side Stick", "Hat Closed", "Hat Open", "Kick 2", "Hat Pedal"]
KIT_KINDS = ["cymbal", "cymbal", "tom", "tom", "tom", "cymbal", "cymbal", "perc",
             "kick", "snare", "snare", "snare", "hat", "hat", "kick", "hat"]
# which General MIDI drum notes feed each pad (first one the kit actually has wins)
KIT_NOTES = [[49, 57], [51, 59], [50, 48], [47, 45], [43, 41], [53], [55, 52], [56, 54],
             [36, 35], [38], [40, 39], [37], [42], [46], [35, 36], [44]]
BRUSH_NOTES = {6: [39], 10: [40]}
BRUSH_NAMES = {6: "Slap", 10: "Swirl"}
KIT_CHOKE = {12: 1, 13: 1, 15: 1}


def kit_layout(name):
    """(pad names, pad kinds, note chains, choke map) for a drum preset."""
    names, notes = list(KIT_NAMES), [list(c) for c in KIT_NOTES]
    if "brush" in name.lower():
        for i, c in BRUSH_NOTES.items():
            notes[i] = list(c)
        for i, nm in BRUSH_NAMES.items():
            names[i] = nm
    return names, list(KIT_KINDS), notes, dict(KIT_CHOKE)


def _render_oneshot(pcm, z, note):
    """Render a zone as a one-shot hit at SR (mono float32)."""
    zn = Zone(pcm, z)
    step = zn.step_for(note)
    n_out = int(min((zn.n - 2) / step, 5.0 * SR))
    if n_out < 16:
        return None
    pos = np.arange(n_out) * step
    i0 = pos.astype(np.intp)
    fr = pos - i0
    a = np.take(zn.data, i0).astype(np.float64)
    b = np.take(zn.data, i0 + 1).astype(np.float64)
    s = (a + (b - a) * fr) * _INV16 * zn.gain
    env = _env_pre(np.arange(n_out) / SR, z)
    s = s * env
    fade = min(n_out, int(0.004 * SR))
    s[-fade:] *= np.linspace(1.0, 0.0, fade)
    return s


class SampledKit:
    """Drum kit built from a bank-128 SoundFont preset. Same surface as drums.Kit."""

    def __init__(self, name, desc, sf, preset_index):
        self.name, self.desc = name, desc
        self.names, self.kinds, chains, self.choke = kit_layout(name)
        zones = sf.zones(preset_index)
        self.layers = [[] for _ in range(16)]        # per pad: [(vlo, vhi, stereo array)]
        for pad, chain in enumerate(chains):
            for note in chain:
                zs = [z for z in zones if z["klo"] <= note <= z["khi"]]
                if not zs:
                    continue
                groups = {}
                for z in zs:
                    groups.setdefault((z["vlo"], z["vhi"]), []).append(z)
                for (vlo, vhi), zl in sorted(groups.items()):
                    hit = None
                    for z in zl:
                        mono = _render_oneshot(sf.pcm, z, note)
                        if mono is None:
                            continue
                        gl, gr = ((1.0, 0.0) if z["pan"] <= -0.5 else (0.0, 1.0) if z["pan"] >= 0.5
                                  else _pan_gains(z["pan"]))
                        if hit is None:
                            hit = np.zeros((len(mono), 2), dtype=np.float32)
                        if len(mono) > len(hit):
                            hit = np.pad(hit, ((0, len(mono) - len(hit)), (0, 0)))
                        hit[:len(mono), 0] += mono * gl
                        hit[:len(mono), 1] += mono * gr
                    if hit is not None:
                        self.layers[pad].append((vlo, vhi, hit))
                if self.layers[pad]:
                    break
        peaks = [float(np.abs(a).max()) for ly in self.layers for _, _, a in ly]
        scale = 0.8 / max(np.percentile(peaks, 90), 1e-4) if peaks else 1.0
        self.layers = [[(lo, hi, (a * scale).astype(np.float32)) for lo, hi, a in ly] for ly in self.layers]
        self.has = [bool(ly) for ly in self.layers]

    def pick(self, pad, vel):
        ly = self.layers[pad]
        if not ly:
            return None
        for lo, hi, a in ly:
            if lo <= vel <= hi:
                return a
        return min(ly, key=lambda e: min(abs(vel - e[0]), abs(vel - e[1])))[2]


# ============================================================ lazy wrappers
class Source:
    """One SoundFont file on disk; opened on first use and shared."""

    def __init__(self, path):
        self.path = path
        self._sf = None
        self._lock = threading.RLock()

    @property
    def sf(self):
        with self._lock:
            if self._sf is None:
                self._sf = SF2(self.path)
            return self._sf


class LazySound:
    def __init__(self, source, index, name):
        self.source, self.index, self.name = source, index, name
        self._inst = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._inst is None:
                sf = self.source.sf
                self._inst = Instrument(self.name, sf.zones(self.index), sf.pcm)
            return self._inst


class LazyKit:
    """Looks like a Kit before it is loaded; builds the real one on demand."""

    def __init__(self, source, index, name, desc, key):
        self.source, self.index, self.name, self.desc, self.key = source, index, name, desc, key
        self.names, self.kinds, _, self.choke = kit_layout(name)
        self._kit = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._kit is None:
                self._kit = SampledKit(self.name, self.desc, self.source.sf, self.index)
            return self._kit

    def pick(self, pad, vel):
        return self.get().pick(pad, vel)

    @property
    def has(self):
        return self._kit.has if self._kit else [True] * 16
