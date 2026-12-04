import numpy as np
import pytest

from lkplay import config
from lkplay.app import App
from lkplay.audio import AudioOut
from lkplay.clock import Clock, PPQN
from lkplay.dsp import BLOCK, SR


@pytest.fixture(autouse=True)
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))


def run(clock, seconds):
    n = int(seconds * SR / BLOCK)
    return np.concatenate([(lambda b: np.zeros(BLOCK, np.float32) if b is None else b)(clock.process(BLOCK)) for _ in range(n)])


def onsets(sig, gap=2000):
    idx = np.flatnonzero(np.abs(sig) > 0.02)
    out = []
    for i in idx:
        if not out or i - out[-1] > gap:
            out.append(int(i))
    return out


def test_click_spacing_is_sample_accurate_at_120():
    c = Clock(load=False); c.set(bpm=120, save=False); c.start()
    on = onsets(run(c, 4.0))
    assert len(on) == 8
    gaps = np.diff(on)
    assert abs(gaps - SR / 2).max() <= 90        # within ~2 ms (click onset detection slop), no drift
    assert abs(on[-1] - on[0] - 7 * SR / 2) < 120


def test_accent_on_one_and_beats_per_bar():
    c = Clock(load=False); c.set(bpm=240, beats=3, save=False); c.start()
    sig = run(c, 3.0)
    on = onsets(sig)
    peaks = [np.abs(sig[o:o + 400]).max() for o in on]
    assert len(on) == 12 and peaks[0] > peaks[1] and peaks[3] > peaks[4] and abs(peaks[1] - peaks[2]) < 1e-3
    c.set(accent=False, save=False); c.start()
    peaks = [np.abs(s).max() for s in np.split(run(c, 1.0)[:int(SR * 0.9)], 4)]
    assert max(peaks) - min(peaks) < 1e-3


def test_ticks_are_24_per_beat_and_bar_wraps():
    c = Clock(load=False); c.set(bpm=120, beats=4, save=False)
    ticks = []
    c.on_tick.append(lambda t, off: ticks.append(t))
    c.start(); run(c, 4.0)                        # 2 bars = 8 beats
    assert len(ticks) == 8 * PPQN and ticks[0] == 0 and ticks[PPQN * 4] == 0 and max(ticks) == PPQN * 4 - 1


def test_stop_is_silent_and_start_restarts_on_one():
    c = Clock(load=False); c.start(); run(c, 0.5); c.stop()
    assert not np.abs(run(c, 0.5)[int(SR * 0.1):]).any()
    c.start(); assert onsets(run(c, 0.1))[0] < 48


def test_click_tail_carries_across_blocks_without_cutting():
    c = Clock(load=False); c.start()
    out = [c.process(BLOCK) for _ in range(4)]
    assert all(o is not None for o in out)     # the 60 ms click spans several 5 ms blocks


def test_limits_tap_and_validation():
    c = Clock(load=False)
    c.set(bpm=9999, save=False); assert c.bpm == 300
    c.set(bpm=1, save=False); assert c.bpm == 20
    c.set(beats=99, save=False); assert c.beats == 12
    with pytest.raises(ValueError):
        c.set(route="nowhere", save=False)
    for t in (0.0, 0.5, 1.0, 1.5): c.tap(t)
    assert c.bpm == 120.0
    c.tap(10.0); assert c.bpm == 120.0          # a long gap starts over, no tempo change from one tap


def test_settings_persist_and_events_fire():
    ev = []
    c = Clock(lambda k, **kw: ev.append(k)); c.set(bpm=77, beats=5, sound="beep")
    again = Clock()
    assert (again.bpm, again.beats, again.sound) == (77, 5, "beep") and "clock" in ev


def test_api_and_launchkey_actions():
    app = App(controls_path=None)
    app.call("tempo", dict(bpm=90)); app.call("metro", {})
    assert app.clock.bpm == 90 and app.clock.running
    app.launchkey.run_action("tempo_up"); assert app.clock.bpm == 91
    app.launchkey.run_action("metro_toggle"); assert not app.clock.running
    app.call("clock_set", dict(beats=6, route="aux")); assert app.state()["clock"]["beats"] == 6
    with pytest.raises(ValueError):
        app.call("clock_set", dict(route="bogus"))


def test_audio_out_routes_click_to_the_right_channels():
    class Spy:
        underruns = 0
        def __init__(self): self.last = None
        def write(self, a): self.last = a.copy()
        def close(self): pass
    a = AudioOut("null", 30, 4)
    a.pcm.close(); a.pcm = Spy()
    main = np.full((BLOCK, 2), 0.1); click = np.full(BLOCK, 0.5, np.float32)
    a.write(main, click, "main")
    assert (a.pcm.last[:, 0] > 3276 + 16000).all() and (a.pcm.last[:, 2:] == 0).all()     # mixed into 1-2 only
    a.write(main, click, "aux")
    assert (abs(a.pcm.last[:, 0] - 3276) < 2).all() and (a.pcm.last[:, 2] > 16000).all() and (a.pcm.last[:, 3] > 16000).all()
    a.write(main, click, "device")                                                       # no device: falls back to main
    assert (a.pcm.last[:, 0] > 16000).all()
    a2 = AudioOut("null", 30, 2)
    a2.pcm.close(); a2.pcm = Spy()
    a2.write(main, click, "aux")                                                          # 2 channels: aux unavailable -> main
    assert a2.pcm.last.shape == (BLOCK, 2) and (a2.pcm.last[:, 0] > 16000).all()


def test_audio_out_runtime_channel_and_device_change():
    ev = []
    a = AudioOut("null", 30, 2, emit=lambda k, **kw: ev.append(k))
    a.request(channels=4, click_dev="null")
    a.write(np.zeros((BLOCK, 2)), None, "main")
    assert a.channels == 4 and a.click is not None and a.available("aux") and a.available("device") and "audio" in ev
    assert config.load()["audio_channels"] == 4 and config.load()["click_dev"] == "null"
    a.write(np.zeros((BLOCK, 2)), np.ones(BLOCK, np.float32), "device")
    a.request(channels=2, click_dev="")
    a.write(np.zeros((BLOCK, 2)), None, "main")
    assert a.channels == 2 and a.click is None and "audio_channels" not in config.load()
    a.close()


def test_nudge_snaps_fractional_tempo_to_whole_numbers():
    c = Clock(load=False)
    c.set(bpm=142.8, save=False); c.nudge(1); assert c.bpm == 143
    c.set(bpm=142.8, save=False); c.nudge(-1); assert c.bpm == 142
    c.set(bpm=120, save=False); c.nudge(1); assert c.bpm == 121
    c.nudge(-1); c.nudge(-1); assert c.bpm == 119
