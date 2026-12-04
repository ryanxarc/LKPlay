"""Synthesized drum kits. Every hit is generated once at startup (numpy) and
then just played back, so triggering a pad is nearly free.

Pad layout (16 pads, index 0-7 = top row, 8-15 = bottom row, left to right):
    top   : Crash, Ride, Tom Hi, Tom Mid, Tom Lo, Conga, Shaker, Cowbell
    bottom: Kick, Snare, Clap, Rim, Closed Hat, Open Hat, Kick 2, Sub 808
"""
import numpy as np
from scipy.signal import butter, sosfilt

from .dsp import SR

PAD_NAMES = ["Crash", "Ride", "Tom Hi", "Tom Mid", "Tom Lo", "Conga", "Shaker", "Cowbell",
             "Kick", "Snare", "Clap", "Rim", "Closed Hat", "Open Hat", "Kick 2", "Sub 808"]
# colour family per pad (used for LEDs and the GUI)
PAD_KIND = ["cymbal", "cymbal", "tom", "tom", "tom", "perc", "perc", "perc",
            "kick", "snare", "snare", "snare", "hat", "hat", "kick", "kick"]
CHOKE = {12: 1, 13: 1}          # closed + open hat cut each other off

_METAL = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)   # classic 808 hat oscillators


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def _env(t, tau):
    return np.exp(-t / tau)


def _filt(x, kind, fc, order=2):
    sos = butter(order, fc, btype=kind, fs=SR, output="sos")
    return sosfilt(sos, x)


def _bp(x, lo, hi):
    return _filt(_filt(x, "highpass", lo), "lowpass", hi)


def _sweep(t, f0, f1, tau):
    """Sine whose pitch glides exponentially from f0 down to f1."""
    ph = 2 * np.pi * (f1 * t + (f0 - f1) * tau * (1 - np.exp(-t / tau)))
    return np.sin(ph)


def _metal(t, scale=1.0):
    m = np.zeros_like(t)
    for f in _METAL:
        m += np.sign(np.sin(2 * np.pi * f * scale * t))
    return m / len(_METAL)


def _norm(x, peak=0.9):
    m = np.abs(x).max()
    return (x / m * peak) if m > 0 else x


def _fadeout(x, ms=8):
    n = int(ms * SR / 1000)
    x = x.copy()
    x[-n:] *= np.linspace(1, 0, n)
    return x


# ------------------------------------------------------------------ voices
def kick(rng, f0=170, f1=48, pitch_tau=0.04, tau=0.32, click=0.25, drive=1.4, length=0.9):
    t = _t(length)
    body = _sweep(t, f0, f1, pitch_tau) * _env(t, tau)
    clk = rng.uniform(-1, 1, len(t)) * _env(t, 0.002) * click
    return _fadeout(_norm(np.tanh((body + clk) * drive)))


def sub808(rng):
    t = _t(1.6)
    x = _sweep(t, 90, 38, 0.08) * _env(t, 0.7)
    return _fadeout(_norm(np.tanh(x * 1.2)))


def snare(rng, tone=185, tone_tau=0.09, noise_tau=0.13, noise_hp=1600, mix=0.8, length=0.5):
    t = _t(length)
    body = (_sweep(t, tone * 1.5, tone, 0.012) * _env(t, tone_tau)
            + 0.5 * np.sin(2 * np.pi * tone * 1.78 * t) * _env(t, tone_tau * 0.6))
    nz = _bp(rng.uniform(-1, 1, len(t)), noise_hp, 9500) * _env(t, noise_tau)
    return _fadeout(_norm(body * 0.6 + nz * mix))


def clap(rng, length=0.6):
    t = _t(length)
    nz = rng.uniform(-1, 1, len(t))
    out = np.zeros_like(t)
    for off in (0.0, 0.011, 0.022, 0.033):
        i = int(off * SR)
        seg = nz[: len(t) - i] * _env(t[: len(t) - i], 0.007)
        out[i:] += seg * 0.7
    tail_start = int(0.033 * SR)
    out[tail_start:] += nz[tail_start:] * _env(t[: len(t) - tail_start], 0.09)
    return _fadeout(_norm(_bp(out, 800, 3800, ), 0.9))


def rim(rng):
    t = _t(0.12)
    x = (np.sin(2 * np.pi * 1700 * t) * _env(t, 0.004) * 0.7
         + np.sin(2 * np.pi * 480 * t) * _env(t, 0.02)
         + rng.uniform(-1, 1, len(t)) * _env(t, 0.002) * 0.4)
    return _fadeout(_norm(_filt(x, "highpass", 300)))


def tom(rng, f=110, tau=0.28):
    t = _t(0.9)
    x = _sweep(t, f * 1.6, f, 0.035) * _env(t, tau) + rng.uniform(-1, 1, len(t)) * _env(t, 0.003) * 0.2
    return _fadeout(_norm(np.tanh(x * 1.2)))


def hat(rng, tau=0.03, length=0.4, hp=7000):
    t = _t(length)
    x = _filt(_filt(_metal(t), "highpass", hp, 4), "lowpass", 13500)
    x = x + 0.25 * _bp(rng.uniform(-1, 1, len(t)), hp, 13500)
    return _fadeout(_norm(x * _env(t, tau)))


def crash(rng):
    t = _t(2.4)
    x = _bp(_metal(t, 1.3) + 0.9 * rng.uniform(-1, 1, len(t)), 4500, 13000)
    e = (1 - np.exp(-t / 0.004)) * _env(t, 0.75)
    return _fadeout(_norm(x * e), 20) * 1.0


def ride(rng):
    t = _t(1.8)
    x = _bp(_metal(t, 0.82), 5200, 13000)
    bell = np.sin(2 * np.pi * 3100 * t) * _env(t, 0.25) * 0.6
    e = (1 - np.exp(-t / 0.003)) * _env(t, 0.45)
    return _fadeout(_norm(x * e + bell * 0.4 * _env(t, 0.3)), 20)


def conga(rng):
    t = _t(0.5)
    x = _sweep(t, 360, 240, 0.018) * _env(t, 0.1) + rng.uniform(-1, 1, len(t)) * _env(t, 0.004) * 0.25
    return _fadeout(_norm(x))


def shaker(rng):
    t = _t(0.18)
    nz = _bp(rng.uniform(-1, 1, len(t)), 5000, 11000)
    e = (1 - np.exp(-t / 0.012)) * _env(t, 0.05)
    return _fadeout(_norm(nz * e))


def cowbell(rng):
    t = _t(0.6)
    x = np.sign(np.sin(2 * np.pi * 540 * t)) + np.sign(np.sin(2 * np.pi * 800 * t))
    e = _env(t, 0.012) * 0.7 + _env(t, 0.13) * 0.3
    return _fadeout(_norm(_bp(x, 500, 4500) * e))


# -------------------------------------------------------------------- kits
def _lofi(x, rng, cutoff=5500, down=3, bits=8, gain=1.0):
    y = _filt(x, "lowpass", cutoff)
    y = np.repeat(y[::down], down)[: len(x)]                       # sample-rate crush
    y = _filt(y, "lowpass", min(cutoff * 1.2, 9000))               # smooth the imaging
    q = 2 ** (bits - 1)
    y = np.round(y * q) / q                                       # bit crush
    y = _filt(y, "lowpass", 8000)
    y = y + rng.uniform(-1, 1, len(y)) * 0.002                    # faint dust
    return _fadeout(_norm(y * gain))


def build_808(rng):
    return [crash(rng), ride(rng), tom(rng, 190), tom(rng, 140), tom(rng, 100),
            conga(rng), shaker(rng), cowbell(rng),
            kick(rng, 150, 45, 0.045, 0.45, 0.12, 1.2, 1.2), snare(rng, 180, 0.08, 0.16, 1400, 0.7),
            clap(rng), rim(rng), hat(rng, 0.03), hat(rng, 0.28, 0.7), kick(rng, 120, 38, 0.06, 0.6, 0.05, 1.0, 1.4),
            sub808(rng)]


def build_909(rng):
    return [crash(rng), ride(rng), tom(rng, 220, 0.2), tom(rng, 160, 0.22), tom(rng, 115, 0.26),
            conga(rng), shaker(rng), cowbell(rng),
            kick(rng, 230, 54, 0.025, 0.2, 0.5, 2.2, 0.6), snare(rng, 200, 0.06, 0.2, 2200, 0.95),
            clap(rng), rim(rng), hat(rng, 0.045, 0.3, 8000), hat(rng, 0.32, 0.8, 8000),
            kick(rng, 260, 62, 0.02, 0.14, 0.6, 2.8, 0.5), sub808(rng)]


def build_lofi(rng):
    base = build_909(rng)
    out = []
    for i, x in enumerate(base):
        cut = 4200 if PAD_KIND[i] in ("hat", "cymbal") else 6500
        out.append(_lofi(x, rng, cut, down=3 if PAD_KIND[i] != "kick" else 2, bits=8))
    return out


KIT_BUILDERS = [
    ("808 Classic", "Boomy, loose and long-tailed", build_808),
    ("909 Punch", "Tight, snappy club drums", build_909),
    ("Lo-Fi Dust", "Crunchy, bit-crushed and dusty", build_lofi),
]


class Kit:
    names, kinds, choke = PAD_NAMES, PAD_KIND, CHOKE
    has = [True] * 16

    def __init__(self, name, desc, samples):
        self.name, self.desc = name, desc
        self.samples = [s.astype(np.float32) for s in samples]

    def pick(self, pad, vel):
        return self.samples[pad]


_CACHE = {}


def get_kits():
    """Build (once) and return all kits."""
    if not _CACHE:
        rng = np.random.default_rng(1234)
        _CACHE["kits"] = [Kit(n, d, f(rng)) for n, d, f in KIT_BUILDERS]
    return _CACHE["kits"]
