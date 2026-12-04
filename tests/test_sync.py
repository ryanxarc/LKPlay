"""Clock sync with the looper: MIDI realtime parsing, clock out (boss), tempo + phase follow, modes."""
import time
import types

import pytest

from lkplay import alsa
from lkplay.dsp import SR
from lkplay.sync import Sync
from test_inputs import Rig, MPK, RC505

NAME = "RC-505MK2 MIDI 1"
BLOCK = 256


class OutPort:
    """Stands in for the output side of the looper's MIDI port."""
    def __init__(self, clock=None):
        self.sent, self.times, self.closed, self.clock = [], [], False, clock

    def write(self, d):
        self.sent.extend(bytes(d))
        self.times.append(self.clock() if self.clock else 0.0)

    def close(self):
        self.closed = True


class BadOut(OutPort):
    def write(self, d):
        raise alsa.AlsaError("unplugged")


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    r.app.inputs = r.inp
    r.t = [0.0]                                   # the sync clock is ours to wind
    r.app.sync._now = lambda: r.t[0]
    r.out = OutPort(lambda: r.t[0])
    r.app.sync._open = lambda hw: r.out
    yield r
    r.inp.stop()


def run_blocks(rig, seconds, pump=True):
    clk, s = rig.app.clock, rig.app.sync
    for i in range(int(seconds * SR / BLOCK)):
        rig.t[0] += BLOCK / SR
        clk.process(BLOCK)
        if pump:
            s.pump(rig.t[0])


# --------------------------------------------------------------------- parser
def test_parser_passes_realtime_only_when_asked():
    raw = bytes([0xF8, 0x90, 60, 0xF8, 100, 0xFA, 0xFE, 0xFC])
    assert alsa.MidiParser().feed(raw) == [(0x90, 60, 100)]
    assert alsa.MidiParser(realtime=True).feed(raw) == [(0xF8,), (0xF8,), (0x90, 60, 100), (0xFA,), (0xFC,)]


# ---------------------------------------------------------------------- modes
def test_auto_follows_a_looper_when_present_else_off_and_learning_forces_boss(rig):
    s = rig.app.sync
    rig.ports = MPK
    rig.inp.scan_once()
    assert s.mode == "auto" and s.effective() == "off"
    rig.ports = MPK + RC505
    rig.inp.scan_once()
    assert s.effective() == "follow" and s.target()["id"] == NAME
    s.force_boss(True)
    assert s.effective() == "boss" and s.snapshot()["forced"]
    s.force_boss(False)
    s.set(mode="off")
    assert s.effective() == "off"
    with pytest.raises(ValueError):
        s.set(mode="loud")


def test_picked_device_wins_and_a_missing_one_means_no_target(rig):
    s = rig.app.sync
    rig.ports = MPK + RC505
    rig.inp.scan_once()
    s.set(mode="follow", device="MPK mini 3 MIDI 1")
    assert s.target()["id"] == "MPK mini 3 MIDI 1"
    s.set(device="Not Plugged In")
    assert s.target() is None


# ------------------------------------------------------------------ clock out
def test_boss_sends_start_then_24_ticks_per_beat_then_stop(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode="boss")
    assert s._sending
    clk.set(bpm=120, save=False)
    clk.start()
    run_blocks(rig, 2.0)
    clk.stop()
    rig.t[0] += 0.1
    s.pump(rig.t[0])
    sent = rig.out.sent
    assert sent[0] == 0xFA and sent[-1] == 0xFC
    ticks = sent.count(0xF8)
    assert 95 <= ticks <= 97                                   # 2 s at 120 BPM = 96 ticks
    times = [t for b, t in zip(sent, rig.out.times) if b == 0xF8]
    assert (times[-1] - times[0]) / (len(times) - 1) == pytest.approx(60 / (120 * 24), abs=0.0004)


def test_start_always_goes_out_ahead_of_the_first_tick(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode="boss")
    clk.start()
    clk.process(BLOCK)                                         # the audio loop's very first block
    assert s._ctl[0][1] == 0xFA and s._q[0][1] == 0xF8
    assert s._ctl[0][0] <= s._q[0][0]


@pytest.mark.parametrize("mode", ["follow", "off"])
def test_nothing_is_sent_unless_lkplay_is_the_boss(rig, mode):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode=mode)
    clk.start()
    run_blocks(rig, 0.5)
    clk.stop()
    assert rig.out.sent == [] and not s._sending


def test_clock_out_is_delayed_by_audio_latency_plus_offset(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.app.audio_out = types.SimpleNamespace(latency_ms=30)
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode="boss", offset_ms=10)
    clk.start()
    clk.process(BLOCK)
    assert s._ctl[0][0] == pytest.approx(0.040) and s._q[0][0] >= 0.040
    s.set(offset_ms=-500)                                      # clamped, and a delay never goes negative
    assert s.offset_ms == -200.0 and s._delay == 0.0


def test_a_port_that_cannot_send_is_not_opened(rig):
    s = rig.app.sync
    rig.ports = [("hw:7,0,0", NAME, "I")]
    rig.inp.scan_once()
    s.set(mode="boss")
    assert s.target()["can_out"] is False and not s._sending


def test_a_dying_output_port_is_reported_once_and_dropped(rig):
    s, clk = rig.app.sync, rig.app.clock
    s._open = lambda hw: BadOut()
    q = rig.app.bus.subscribe()
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode="boss")
    clk.start()
    for _ in range(4):
        run_blocks(rig, 0.1)
        s.refresh()
    errors = []
    while not q.empty():
        k, p = q.get()
        if k == "error":
            errors.append(p["msg"])
    assert len(errors) == 1 and "lost" in errors[0]


def test_an_output_that_will_not_open_is_reported_once(rig):
    s = rig.app.sync
    q = rig.app.bus.subscribe()

    def boom(hw):
        raise alsa.AlsaError("busy")
    s._open = boom
    rig.ports = RC505
    rig.inp.scan_once()
    s.set(mode="boss")
    s.refresh()
    s.refresh()
    errs = [p["msg"] for k, p in (q.get() for _ in range(q.qsize())) if k == "error"]
    assert len(errs) == 1 and "busy" in errs[0]


# --------------------------------------------------------------------- follow
def test_follow_tracks_tempo_and_start_stop_and_ignores_other_devices(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = MPK + RC505
    rig.inp.scan_once()
    s.on_realtime("MPK mini 3 MIDI 1", 0xFA, 0.0)              # not the looper
    assert not clk.running
    s.on_realtime(NAME, 0xFA, 0.0)
    assert clk.running
    per = 60 / (133.0 * 24)
    for i in range(60):
        s.on_realtime(NAME, 0xF8, 0.1 + i * per)
    assert clk.bpm == pytest.approx(133.0, abs=0.1)
    rig.t[0] = 0.1 + 59 * per + 0.01
    snap = s.snapshot()
    assert snap["locked"] and snap["ext_bpm"] == pytest.approx(133.0, abs=0.1)
    s.on_realtime(NAME, 0xFC, 5.0)
    assert not clk.running and clk.trim == 0.0
    rig.t[0] += 2.0
    assert not s.snapshot()["locked"]                          # the clock went quiet


def test_follow_locks_phase_without_skipping_a_tick(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    clk.set(bpm=100, save=False)                               # starts well off the looper's 126
    per = 60 / (126.0 * 24)
    seen = []
    clk.on_tick.append(lambda k, off: seen.append(k))
    nxt, started = 0.5, False                                  # the looper starts half a second in
    for i in range(int(30 * SR / BLOCK)):
        t = i * BLOCK / SR
        rig.t[0] = t
        clk.process(BLOCK)
        while nxt <= t:
            if not started:
                s.on_realtime(NAME, 0xFA, nxt)
                started = True
            s.on_realtime(NAME, 0xF8, nxt)
            nxt += per
    per_bar = 24 * clk.beats
    assert all((b - a) % per_bar == 1 for a, b in zip(seen, seen[1:]))        # no jump, no skipped or repeated tick
    assert clk.bpm == pytest.approx(126.0, abs=0.2)
    assert abs((s._n) - clk._ticks) < 1.0                                    # within a tick (~20 ms) of the looper's beat
    assert abs(clk.trim) < 0.005                                              # and settled


def test_follow_realigns_after_a_big_slip(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.on_realtime(NAME, 0xFA, 0.0)
    per = 60 / (120.0 * 24)
    for i in range(40):
        s.on_realtime(NAME, 0xF8, i * per)
    clk._ticks = 500.0                                         # something knocked lkplay far off the beat
    s.on_realtime(NAME, 0xF8, 40 * per)
    assert abs(clk._ticks - s._n) < 1.0


def test_learning_mode_ignores_the_looper_clock(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.force_boss(True)
    s.on_realtime(NAME, 0xFA, 0.0)
    assert not clk.running


def test_clock_bytes_from_the_port_reach_sync_not_the_synth(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    rig.open["hw:7,0,0"].feed(0xFA, 0xF8, 0xF8, 0xF8)
    time.sleep(0.2)
    assert clk.running and not rig.app.synth.voices and not rig.app.synth.drum_voices


# ------------------------------------------------------------ config + the GUI
def test_settings_persist_and_load_back(rig):
    rig.app.sync.set(mode="boss", device="Some Port", offset_ms=12)
    again = Sync(rig.app)
    assert (again.mode, again.device, again.offset_ms) == ("boss", "Some Port", 12.0)


def test_state_and_api(rig):
    rig.ports = RC505
    rig.inp.scan_once()
    st = rig.app.state()["sync"]
    assert st["mode"] == "auto" and st["effective"] == "follow" and st["target_label"] == "Boss RC-505 mkII"
    assert st["devices"] == [dict(id=NAME, label="Boss RC-505 mkII", kind_label="Looper", can_out=True)]
    q = rig.app.bus.subscribe()
    rig.app.call("sync_set", dict(mode="boss", offset_ms=5))
    assert rig.app.state()["sync"]["effective"] == "boss" and rig.app.state()["sync"]["offset_ms"] == 5.0
    assert any(q.get()[0] == "sync" for _ in range(q.qsize()))
    with pytest.raises(ValueError):
        rig.app.call("sync_set", dict(mode="nope"))


def test_follow_bpm_stays_steady_with_jittery_usb_timing(rig):
    import random
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    rnd = random.Random(7)
    per = 60 / (119.0 * 24)
    s.on_realtime(NAME, 0xFA, 0.0)
    seen = []
    for i in range(1, 400):
        s.on_realtime(NAME, 0xF8, i * per + rnd.uniform(-0.003, 0.003))      # +-3 ms of USB / thread jitter
        if i > 150:
            seen.append(clk.bpm)
    assert max(seen) - min(seen) < 0.25 and abs(sum(seen) / len(seen) - 119.0) < 0.2


def test_beat_one_button_moves_the_bar_not_the_ticks(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.app.audio_out = types.SimpleNamespace(latency_ms=0)
    with pytest.raises(ValueError):
        s.set_downbeat()                                       # nothing to anchor to while stopped
    clk.set(bpm=120, beats=4, save=False)
    clk.start()
    beats, ticks = [], []
    clk.emit = lambda kind, **kw: beats.append(kw["n"]) if kind == "beat" else None
    clk.on_tick.append(lambda k, off: ticks.append(k))
    run_blocks(rig, 1.55, pump=False)                          # just after the 4th beat (index 3) sounded
    before = clk._ticks
    s.set_downbeat()
    assert clk.bar_shift % 24 == 0
    n0 = len(beats)
    run_blocks(rig, 1.1, pump=False)
    assert beats[n0] == 1 and beats[n0 + 1] == 2               # the next beat after the tap counts on from the new "1"
    assert clk._ticks > before                                 # nothing jumped or repeated
    assert all((b - a) % 96 == 1 for a, b in zip(ticks[len(ticks) - 40:], ticks[len(ticks) - 39:]))
    clk.stop(); clk.start()
    assert clk.bar_shift == 0                                  # a new Start begins a fresh bar


def test_downbeat_api(rig):
    rig.app.clock.start()
    rig.app.call("sync_downbeat", {})
    rig.app.clock.stop()
    with pytest.raises(ValueError):
        rig.app.call("sync_downbeat", {})


def test_stopping_by_hand_while_following_sticks_until_the_looper_stops(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.on_realtime(NAME, 0xFA, 0.0)
    assert clk.running
    clk.stop()                                                 # you press Stop in lkplay
    for i in range(5):
        s.on_realtime(NAME, 0xF8, 0.1 + i * 0.02)
    s.on_realtime(NAME, 0xFA, 1.0)                             # the looper restarts a loop pass
    s.on_realtime(NAME, 0xFB, 1.1)
    assert not clk.running
    s.on_realtime(NAME, 0xFC, 2.0)                             # the looper itself stops
    s.on_realtime(NAME, 0xFA, 3.0)
    assert clk.running                                         # now its Start counts again
    clk.stop()
    clk.start()                                                # pressing Start yourself clears the hold too
    assert not s._held and clk.running


def test_a_looper_stop_is_not_mistaken_for_a_hand_stop(rig):
    s, clk = rig.app.sync, rig.app.clock
    rig.ports = RC505
    rig.inp.scan_once()
    s.on_realtime(NAME, 0xFA, 0.0)
    s.on_realtime(NAME, 0xFC, 1.0)
    s.on_realtime(NAME, 0xFA, 2.0)
    assert clk.running and not s._held
