"""Low-level DSP building blocks: oscillators, envelopes, filter, effects.

Everything renders in blocks of BLOCK samples with numpy. All delay lines are
>= BLOCK samples long so reads/writes can be fully vectorised.
"""
import numpy as np
from scipy.signal import lfilter

SR = 48000
BLOCK = 256
TWO_PI = 2.0 * np.pi


def midi_to_hz(n):
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


# ---------------------------------------------------------------- oscillators
def polyblep(t, dt):
    out = np.zeros_like(t)
    lo = t < dt
    hi = t > 1.0 - dt
    x = t[lo] / dt[lo]
    out[lo] = x + x - x * x - 1.0
    x = (t[hi] - 1.0) / dt[hi]
    out[hi] = x * x + x + x + 1.0
    return out


def osc_block(wave, t, dt, pw=0.5):
    if wave == "sine":
        return np.sin(TWO_PI * t)
    if wave == "saw":
        return 2.0 * t - 1.0 - polyblep(t, dt)
    if wave == "square":
        s = np.where(t < pw, 1.0, -1.0)
        s += polyblep(t, dt)
        s -= polyblep((t - pw) % 1.0, dt)
        return s
    if wave == "tri":
        return 4.0 * np.abs(t - 0.5) - 1.0
    raise ValueError(f"unknown wave {wave!r}")


# ------------------------------------------------------------------ envelope
ATT, DEC, SUS, REL, DONE = range(5)


class Env:
    """Exponential ADSR, rendered per block in closed form."""

    def __init__(self, a, d, s, r):
        self.s = s
        self.ca = np.exp(-1.466 / (max(a, 0.0005) * SR))
        self.cd = np.exp(-4.6 / (max(d, 0.001) * SR))
        self.cr = np.exp(-4.6 / (max(r, 0.001) * SR))
        self.lvl = 0.0
        self.stage = ATT

    def release(self, r_scale=1.0):
        if self.stage < REL:
            if r_scale != 1.0:
                self.cr = self.cr ** (1.0 / r_scale)
            self.stage = REL

    @property
    def done(self):
        return self.stage == DONE

    def block(self, n):
        out = np.empty(n)
        i = 0
        while i < n:
            st = self.stage
            if st == DONE:
                out[i:] = 0.0
                break
            if st == SUS:
                out[i:] = self.s
                self.lvl = self.s
                break
            m = n - i
            k = np.arange(1, m + 1)
            if st == ATT:
                tgt, c = 1.3, self.ca
            elif st == DEC:
                tgt, c = self.s, self.cd
            else:
                tgt, c = 0.0, self.cr
            seg = tgt + (self.lvl - tgt) * c ** k
            if st == ATT:
                hit = seg >= 1.0
            elif st == DEC:
                hit = seg <= self.s + 1e-3
            else:
                hit = seg < 1e-4
            if hit.any():
                cut = int(np.argmax(hit)) + 1
                out[i:i + cut] = seg[:cut]
                if st == ATT:
                    out[i + cut - 1] = 1.0
                    self.lvl, self.stage = 1.0, DEC
                elif st == DEC:
                    out[i + cut - 1] = self.s
                    self.lvl = self.s
                    self.stage = DONE if self.s <= 1e-3 else SUS
                else:
                    out[i + cut - 1] = 0.0
                    self.lvl, self.stage = 0.0, DONE
                i += cut
            else:
                out[i:] = seg
                self.lvl = float(seg[-1])
                break
        return out


# -------------------------------------------------------------------- filter
def biquad_lp(fc, q):
    w0 = TWO_PI * fc / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    b0 = (1 - cw) / 2
    a0 = 1 + alpha
    b = np.array([b0, 1 - cw, b0]) / a0
    a = np.array([1.0, -2 * cw / a0, (1 - alpha) / a0])
    return b, a


# ------------------------------------------------------------------- effects
class Ring:
    def __init__(self, size):
        self.buf = np.zeros(size)
        self.size = size
        self.wp = 0

    def read(self, delay, n):
        assert delay >= n
        return self.buf[(self.wp - delay + np.arange(n)) % self.size]

    def read_frac(self, delay_arr, n):
        pos = self.wp + np.arange(n) - delay_arr
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        return self.buf[i0 % self.size] * (1 - fr) + self.buf[(i0 + 1) % self.size] * fr

    def write(self, x):
        n = len(x)
        self.buf[(self.wp + np.arange(n)) % self.size] = x
        self.wp = (self.wp + n) % self.size


class Chorus:
    def __init__(self):
        self.rl, self.rr = Ring(8192), Ring(8192)
        self.pl = 0.0
        self.pr = 0.25

    def process(self, x, mix):
        n = len(x)
        k = np.arange(n)
        dl = (0.018 + 0.004 * np.sin(TWO_PI * (self.pl + 0.60 * k / SR))) * SR
        dr = (0.022 + 0.004 * np.sin(TWO_PI * (self.pr + 0.47 * k / SR))) * SR
        self.pl = (self.pl + 0.60 * n / SR) % 1.0
        self.pr = (self.pr + 0.47 * n / SR) % 1.0
        wl = self.rl.read_frac(dl, n)
        wr = self.rr.read_frac(dr, n)
        self.rl.write(x[:, 0])
        self.rr.write(x[:, 1])
        wet = np.stack([wl, wr], axis=1)
        return x * (1.0 - 0.5 * mix) + wet * (0.75 * mix)


class PingPong:
    def __init__(self, time=0.34, fb=0.45, damp=0.35):
        self.D = int(time * SR)
        self.fb = fb
        self.damp = damp
        self.rl, self.rr = Ring(self.D + 2048), Ring(self.D + 2048)
        self.zl = np.zeros(1)
        self.zr = np.zeros(1)

    def process(self, x, mix):
        n = len(x)
        c = self.damp
        dl = self.rl.read(self.D, n)
        dr = self.rr.read(self.D, n)
        dl, self.zl = lfilter([1 - c], [1, -c], dl, zi=self.zl)
        dr, self.zr = lfilter([1 - c], [1, -c], dr, zi=self.zr)
        self.rl.write(x.mean(axis=1) + self.fb * dr)
        self.rr.write(self.fb * dl)
        return x + mix * np.stack([dl, dr], axis=1)


class _Comb:
    def __init__(self, d, rt60=2.2, damp=0.3):
        self.D = d
        self.g = float(np.exp(-3.0 * d / (SR * rt60)))
        self.damp = damp
        self.ring = Ring(d + 1024)
        self.z = np.zeros(1)

    def process(self, x):
        d = self.ring.read(self.D, len(x))
        d, self.z = lfilter([1 - self.damp], [1, -self.damp], d, zi=self.z)
        y = x + self.g * d
        self.ring.write(y)
        return y


class _Allpass:
    def __init__(self, d, g=0.5):
        self.D, self.g = d, g
        self.ring = Ring(d + 1024)

    def process(self, x):
        wd = self.ring.read(self.D, len(x))
        w = x + self.g * wd
        self.ring.write(w)
        return -self.g * w + wd


class Reverb:
    def __init__(self):
        self.cl = [_Comb(d) for d in (1215, 1293, 1390, 1476)]
        self.cr = [_Comb(d) for d in (1245, 1330, 1423, 1512)]
        self.al = [_Allpass(347), _Allpass(563)]
        self.ar = [_Allpass(359), _Allpass(577)]

    def process(self, x, mix):
        inp = x.mean(axis=1) * 0.25
        wl = sum(c.process(inp) for c in self.cl) * 0.25
        wr = sum(c.process(inp) for c in self.cr) * 0.25
        for a in self.al:
            wl = a.process(wl)
        for a in self.ar:
            wr = a.process(wr)
        return x + mix * 1.6 * np.stack([wl, wr], axis=1)
