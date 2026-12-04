import numpy as np
from lkplay.synth import Synth, MAX_VOICES
from lkplay.dsp import BLOCK, SR, Env, osc_block
from lkplay.presets import PRESETS


def render(s, seconds):
    return np.concatenate([s.render() for _ in range(int(seconds * SR / BLOCK))])


def peak_hz(x):
    w = np.hanning(len(x))
    sp = np.abs(np.fft.rfft(x * w))
    return np.argmax(sp) * SR / len(x)


def dry(s):
    s.fxmix.update(chorus=0.0, delay=0.0, reverb=0.0)


def test_pitch_is_accurate():
    for prog in (13, 14, 9):          # sine lead, sub bass, organ
        s = Synth(); s.set_program(prog); s._drain(); dry(s)
        s.note_on(57, 100)            # A3 = 220 Hz
        a = render(s, 1.0)[SR // 4:, 0]
        a = a[: 2 ** 15]
        f = peak_hz(a)
        assert abs(f - 220.0) < 3.0 or abs(f - 440.0) < 3.0 or abs(f - 110) < 3.0, (prog, f)


def test_fm_ep_fundamental():
    s = Synth(); s.set_program(5); s._drain(); dry(s)
    s.note_on(69, 100)
    a = render(s, 0.6)[SR // 10:, 0][:2 ** 14]
    assert abs(peak_hz(a) - 440.0) < 6.0


def test_no_nan_no_runaway_all_presets():
    for i in range(len(PRESETS)):
        s = Synth(); s.set_program(i)
        for n in (36, 48, 60, 72, 84, 96, 108):
            s.note_on(n, 127)
        s.pitch_bend(16383); s.cc(1, 127)
        a = render(s, 1.5)
        assert np.isfinite(a).all(), i
        assert np.abs(a).max() <= 1.0 + 1e-9


def test_release_goes_silent_and_voices_free():
    s = Synth(); s.set_program(11)
    for n in (60, 64, 67):
        s.note_on(n, 100)
    render(s, 0.5)
    assert len(s.voices) == 3
    for n in (60, 64, 67):
        s.note_off(n)
    render(s, 3.0)
    assert len(s.voices) == 0


def test_sustain_pedal_holds_then_releases():
    s = Synth(); s.set_program(13)
    s.cc(64, 127); s.note_on(60, 100); render(s, 0.3)
    s.note_off(60); render(s, 1.0)
    assert len(s.voices) == 1 and not s.voices[0].aenv.stage == 3
    s.cc(64, 0); render(s, 2.0)
    assert len(s.voices) == 0


def test_voice_stealing_caps_polyphony():
    s = Synth(); s.set_program(0)
    for n in range(30, 30 + MAX_VOICES + 8):
        s.note_on(n, 90)
    render(s, 0.1)
    assert len(s.voices) <= MAX_VOICES


def test_preset_change_resets_knobs():
    s = Synth()
    s.knob(0, 1.0); s.knob(5, 0.9); render(s, 0.05)
    assert s.g.cut_oct > 2.9 and s.fxmix["delay"] == 0.9
    s.set_program(3); render(s, 0.05)
    assert s.g.cut_oct == 0.0 and s.fxmix["delay"] == PRESETS[3]["fx"]["delay"]


def test_envelope_shape():
    e = Env(0.01, 0.1, 0.5, 0.2)
    a = np.concatenate([e.block(BLOCK) for _ in range(100)])
    assert abs(a.max() - 1.0) < 1e-9 and abs(a[-1] - 0.5) < 5e-3
    e.release()
    r = np.concatenate([e.block(BLOCK) for _ in range(100)])
    assert e.done and r[-1] == 0.0 and (np.diff(r) <= 1e-12).all()


def test_saw_is_bandlimited():
    # a 3 kHz saw aliases badly if naive; polyBLEP should keep alias energy low
    f = 3000.0
    n = 2 ** 15
    dt = np.full(n, f / SR)
    t = (np.cumsum(dt)) % 1.0
    x = osc_block("saw", t, dt)
    sp = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    harm = np.zeros_like(sp, bool)
    for h in range(1, 8):
        harm |= np.abs(freqs - h * f) < 60
    harm &= True
    alias_db = 20 * np.log10(sp[~harm & (freqs > 100)].max() / sp.max())
    assert alias_db < -35, alias_db


def test_block_never_exceeds_realtime():
    import time
    s = Synth(); s.set_program(0)
    for n in (36, 43, 48, 52, 55, 60, 64, 67, 72, 76):
        s.note_on(n, 100)
    render(s, 0.2)
    t0 = time.perf_counter(); render(s, 1.0); dt = time.perf_counter() - t0
    assert dt < 0.6, dt   # 10 saw-ensemble voices + full fx in < 60% of realtime


def _brightness(x):
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / SR)
    return (sp * f).sum() / sp.sum()


PURE_TONES = {"Soft Sine Lead", "Whistle", "Bubbles", "Thunder"}   # little/no content for a filter to remove


def test_cutoff_knob_works_on_every_preset():
    for prog, p in enumerate(PRESETS):
        if p["name"] in PURE_TONES:
            continue
        res = []
        for v in (0.0, 1.0):
            s = Synth(); s.set_program(prog); dry(s); s.knob(0, v)
            for n in (48, 55, 60):
                s.note_on(n, 100)
            a = render(s, 0.6)[int(0.03 * SR):int(0.3 * SR), 0]
            res.append(_brightness(a))
        assert res[1] > res[0] * 1.1, (p["name"], res)


def test_release_knob_is_live_for_held_notes():
    def tail(v):
        s = Synth(); s.set_program(13); s.note_on(60, 100); render(s, 0.5)
        s.knob(3, v); s.note_off(60)          # knob turned while note is held
        a = render(s, 1.5)[:, 0]
        return np.abs(a[int(0.4 * SR):int(0.8 * SR)]).mean()
    assert tail(1.0) > tail(0.0) * 3
