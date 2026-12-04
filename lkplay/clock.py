"""Tempo clock + metronome.

The clock is advanced by the audio loop, one block at a time, so the click is
sample-accurate (no timer jitter). It also counts 24 ticks per beat (MIDI clock
resolution) so the looper and MIDI-clock sync can hang off it later: add a
function to `Clock.on_tick`, it is called as f(tick_in_bar, offset_in_block).
"""
import numpy as np

from . import config
from .dsp import SR

BPM_MIN, BPM_MAX = 20.0, 300.0
PPQN = 24
ROUTES = ("main", "aux", "device")     # main mix | outs 3-4 of the main interface | a separate sound device
SOUNDS = ("wood", "beep", "tick")


def _click(freq, ms, kind, level):
    n = int(SR * ms / 1000)
    t = np.arange(n) / SR
    if kind == "wood":                  # two short inharmonic sines: a woodblock
        y = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 2.76 * t)
        y *= np.exp(-t * 90)
    elif kind == "beep":
        y = np.sin(2 * np.pi * freq * t) * np.exp(-t * 45)
    else:                               # tick: a hard filtered burst
        rng = np.random.default_rng(3)
        y = np.diff(rng.standard_normal(n + 1)) * np.exp(-t * 400) + 0.6 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 150)
    y[:48] *= np.linspace(0, 1, 48)     # no click on the click
    return (y / np.abs(y).max() * level).astype(np.float32)


_CACHE = {}


def click_sample(kind, accent):
    key = (kind, accent)
    if key not in _CACHE:
        base = {"wood": (1500, 1000), "beep": (1760, 1175), "tick": (3200, 2400)}[kind]
        _CACHE[key] = _click(base[0] if accent else base[1], 60, kind, 0.95 if accent else 0.65)
    return _CACHE[key]


class Clock:
    def __init__(self, emit=None, load=True):
        self.emit = emit or (lambda kind, **kw: None)
        self.bpm = 100.0
        self.beats = 4                  # beats per bar (top number of the time signature)
        self.volume = 0.7
        self.sound = "wood"
        self.accent = True
        self.route = "main"
        self.running = False
        self.on_tick = []
        self.on_start = []              # f() as the clock starts / stops (called from whatever thread asked, never the audio thread)
        self.on_stop = []
        self.trim = 0.0                 # tiny rate correction (+-2%) used by Sync to hold phase with an outside clock
        self._ticks = 0.0               # position in ticks since start
        self.hold = False               # lessons: freeze the position (wait-for-me) without stopping
        self.mute = False               # lessons: keep counting but make no click
        self._seek = None               # pending jump (ticks), applied on the audio thread
        self.bar_shift = 0              # ticks added to the bar count only ("this is beat 1"), so no click or MIDI tick is skipped
        self._buf = np.zeros(0, np.float32)
        self._taps = []
        if load:
            self._load()

    # ------------------------------------------------------------- settings
    def _load(self):
        c = config.load().get("clock") or {}
        try:
            self.set(bpm=c.get("bpm", self.bpm), beats=c.get("beats", self.beats), volume=c.get("volume", self.volume),
                     sound=c.get("sound", self.sound), accent=c.get("accent", self.accent), route=c.get("route", self.route),
                     save=False)
        except (ValueError, TypeError):
            pass

    def set(self, bpm=None, beats=None, volume=None, sound=None, accent=None, route=None, save=True):
        if bpm is not None:
            self.bpm = float(min(BPM_MAX, max(BPM_MIN, round(float(bpm), 1))))
        if beats is not None:
            self.beats = int(min(12, max(1, int(beats))))
        if volume is not None:
            self.volume = float(min(1.0, max(0.0, float(volume))))
        if sound is not None:
            if sound not in SOUNDS:
                raise ValueError(f"unknown click sound {sound!r}")
            self.sound = sound
        if accent is not None:
            self.accent = bool(accent)
        if route is not None:
            if route not in ROUTES:
                raise ValueError(f"unknown click route {route!r}")
            self.route = route
        if save:
            try:
                config.save(clock=self.settings())
            except OSError:
                pass
            self.emit("clock", **self.snapshot())

    def nudge(self, delta):
        """+/- buttons: step to the next whole BPM (tap tempo can leave 142.8; this snaps it to 143, 144...)."""
        b = self.bpm
        whole = (int(b // 1) + 1 if delta > 0 else int(-(-b // 1)) - 1) if b != round(b) else int(b) + (1 if delta > 0 else -1)
        self.set(bpm=whole + (abs(delta) - 1) * (1 if delta > 0 else -1))

    def settings(self):
        return dict(bpm=round(self.bpm, 1), beats=self.beats, volume=self.volume, sound=self.sound,
                    accent=self.accent, route=self.route)

    def snapshot(self):
        return dict(self.settings(), running=self.running)

    def start(self, at=0.0):
        self._ticks = float(at)
        self._seek = None
        self.hold = False
        self.bar_shift = 0
        for f in list(self.on_start):   # before `running` flips, so a Start byte always goes out ahead of tick 0
            f()
        self.running = True
        self.emit("clock", **self.snapshot())

    def stop(self):
        self.running = False
        self.trim = 0.0
        for f in list(self.on_stop):
            f()
        self.emit("clock", **self.snapshot())

    def seek(self, ticks):
        """Jump to a position (ticks) at the start of the next audio block."""
        self._seek = float(ticks)

    def resume(self):
        """MIDI Continue: run again from where it stopped (no reset, no start hooks)."""
        self.running = True
        self.emit("clock", **self.snapshot())

    def toggle(self):
        (self.stop if self.running else self.start)()

    def tap(self, now):
        """Tap tempo: average of the last few taps (a gap over 2 s starts over)."""
        if self._taps and now - self._taps[-1] > 2.0:
            self._taps = []
        self._taps = (self._taps + [now])[-6:]
        if len(self._taps) >= 2:
            gaps = np.diff(self._taps)
            self.set(bpm=60.0 / float(np.mean(gaps)))

    # ---------------------------------------------------------------- audio
    def process(self, n):
        """Advance n samples. Returns the click as a float32 block (n,), or None when silent."""
        buf = self._buf                              # click audio already scheduled, from this block's start
        sk = self._seek
        if sk is not None:
            self._seek, self._ticks = None, sk
        if self.running and not self.hold:
            rate = self.bpm * PPQN / 60.0 / SR * (1.0 + self.trim)       # ticks per sample
            start, end = self._ticks, self._ticks + n * rate
            k = int(np.ceil(start - 1e-9))
            per_bar = PPQN * self.beats
            while k < end - 1e-9:
                off = min(n - 1, max(0, int(round((k - start) / rate))))
                sk = k + self.bar_shift
                tick = sk % per_bar
                for f in self.on_tick:
                    f(tick, off)
                if k % PPQN == 0 and not self.mute:
                    beat = tick // PPQN
                    smp = click_sample(self.sound, self.accent and beat == 0)
                    if len(buf) < off + len(smp):
                        buf = np.concatenate((buf, np.zeros(off + len(smp) - len(buf), np.float32)))
                    buf[off:off + len(smp)] += smp
                    self.emit("beat", n=int(beat), bar=int(sk // per_bar))
                k += 1
            self._ticks = end
        if not len(buf):
            return None
        out = np.zeros(n, np.float32)
        m = min(n, len(buf))
        out[:m] = buf[:m] * self.volume
        self._buf = buf[n:] if len(buf) > n else np.zeros(0, np.float32)
        return out
