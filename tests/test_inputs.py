import queue
import time

import pytest

from lkplay import alsa
from lkplay.app import App
from lkplay.inputs import Inputs, Generic, describe, pad_for_note


class FakePort:
    """Stands in for RawMidi: feed() queues bytes, read() hands them out."""
    def __init__(self, hw, out=False):
        self.hw, self.out = hw, out
        self.q = queue.SimpleQueue()
        self.written, self.closed, self.unplugged = [], False, False

    def feed(self, *b):
        self.q.put(bytes(b))

    def read(self):
        if self.unplugged:
            raise alsa.AlsaError("gone")
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return b""

    def write(self, d):
        self.written.append(bytes(d))

    def close(self):
        self.closed = True


class Rig:
    def __init__(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        self.app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
        self.ports = []                      # what "amidi -l" would say
        self.open = {}
        self.inp = Inputs(self.app, scan=lambda: list(self.ports), opener=self._open, interval=0.05)

    def _open(self, hw, out=False):
        p = FakePort(hw, out)
        self.open[hw] = p
        return p

    def drain(self):
        time.sleep(0.15)
        self.app.synth.render()


LK = [("hw:2,0,0", "Launchkey MK3 37 MIDI", "IO"), ("hw:2,0,1", "Launchkey MK3 37 DAW", "IO")]
MPK = [("hw:3,0,0", "MPK mini 3 MIDI 1", "IO")]


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    yield r
    r.inp.stop()


def test_scan_finds_both_keyboards_and_lights_launchkey(rig):
    rig.ports = LK + MPK
    rig.inp.scan_once()
    snap = rig.inp.snapshot()
    assert [d["id"] for d in snap] == ["Launchkey MK3 37 MIDI", "MPK mini 3 MIDI 1"]   # DAW port hidden
    assert snap[0]["launchkey"] and snap[0]["role"] == "play" and snap[1]["role"] == "play"
    assert rig.app.info["launchkey"] is True
    assert rig.open["hw:2,0,1"].out and rig.open["hw:2,0,1"].written       # DAW mode + LEDs sent


def test_output_only_ports_are_skipped(rig):
    rig.ports = MPK + [("hw:4,0,0", "Some Synth MIDI Out", "O")]
    rig.inp.scan_once()
    assert list(rig.open) == ["hw:3,0,0"]


def test_two_keyboards_play_at_once_and_mpk_pads_hit_drums(rig):
    rig.ports = LK + MPK
    rig.inp.scan_once()
    rig.open["hw:2,0,0"].feed(0x90, 60, 100)
    rig.open["hw:3,0,0"].feed(0x90, 64, 100)           # MPK key, channel 1
    rig.open["hw:3,0,0"].feed(0x99, 36, 110)           # MPK pad bank A pad 1, channel 10
    rig.drain()
    s = rig.app.synth
    assert sorted(v.note for v in s.voices) == [60, 64]
    assert len(s.drum_voices) == 1


def test_trigger_role_turns_every_key_into_a_pad_hit_and_persists(rig, tmp_path):
    rig.ports = MPK
    rig.inp.scan_once()
    rig.inp.set_role("MPK mini 3 MIDI 1", "trigger")
    rig.open["hw:3,0,0"].feed(0x90, 60, 100)
    rig.open["hw:3,0,0"].feed(0x99, 40, 100)
    rig.drain()
    s = rig.app.synth
    assert len(s.voices) == 0 and len(s.drum_voices) == 2
    again = Inputs(rig.app, scan=lambda: [], opener=rig._open)
    assert again.roles["MPK mini 3 MIDI 1"] == "trigger"


def test_off_role_is_silent(rig):
    rig.ports = MPK
    rig.inp.scan_once()
    rig.inp.set_role("MPK mini 3 MIDI 1", "off")
    rig.open["hw:3,0,0"].feed(0x90, 60, 100)
    rig.drain()
    assert not rig.app.synth.voices


def test_bad_role_rejected(rig):
    with pytest.raises(ValueError):
        rig.inp.set_role("x", "nonsense")


def test_hotplug_in_and_out(rig):
    rig.ports = LK
    rig.inp.scan_once()
    assert len(rig.inp.snapshot()) == 1
    rig.ports = LK + MPK
    rig.inp.scan_once()
    assert len(rig.inp.snapshot()) == 2
    rig.ports = MPK                                      # Launchkey yanked
    rig.inp.scan_once()
    assert rig.open["hw:2,0,0"].closed and rig.open["hw:2,0,1"].closed
    assert rig.app.info["launchkey"] is False and rig.app.launchkey.daw_out is None
    assert [d["id"] for d in rig.inp.snapshot()] == ["MPK mini 3 MIDI 1"]


def test_unplug_detected_by_read_error(rig):
    rig.ports = MPK
    rig.inp.scan_once()
    rig.open["hw:3,0,0"].unplugged = True
    time.sleep(0.1)
    rig.inp.scan_once()                                   # port still listed, but the reader died -> reopened
    assert len(rig.inp.snapshot()) == 1 and rig.open["hw:3,0,0"].unplugged is False


def test_events_reach_gui_bus(rig):
    q = rig.app.bus.subscribe()
    rig.ports = MPK
    rig.inp.scan_once()
    kinds = []
    while not q.empty():
        kinds.append(q.get()[0])
    assert "inputs" in kinds
    rig.open["hw:3,0,0"].feed(0x90, 60, 100)
    time.sleep(0.15)
    assert any(q.get()[0] == "midiact" for _ in range(q.qsize()))


def test_state_and_api(rig):
    rig.app.inputs = rig.inp
    rig.ports = MPK
    rig.inp.scan_once()
    assert rig.app.state()["inputs"][0]["id"] == "MPK mini 3 MIDI 1"
    rig.app.call("midi_role", dict(id="MPK mini 3 MIDI 1", role="trigger"))
    assert rig.app.state()["inputs"][0]["role"] == "trigger"


def test_mpk_knobs_and_wheels():
    class S:
        def __init__(self): self.log = []
        def knob(self, i, v): self.log.append(("knob", i, round(v, 2)))
        def cc(self, n, v): self.log.append(("cc", n, v))
        def pitch_bend(self, v): self.log.append(("bend", v))
    s = S(); g = Generic(s)
    g.handle((0xB0, 70, 127), "play"); g.handle((0xB0, 77, 0), "play")
    g.handle((0xB0, 64, 127), "play"); g.handle((0xE0, 0, 64), "play")
    assert s.log == [("knob", 0, 1.0), ("knob", 7, 0.0), ("cc", 64, 127), ("bend", 8192)]


def test_pad_for_note_matches_launchkey_layout():
    assert pad_for_note(40) == 0 and pad_for_note(36) == 8 and pad_for_note(51) == 7
    assert 0 <= pad_for_note(97) < 16


# ------------------------------------------------------------------ friendly names (v5.4)
RC505 = [("hw:7,0,0", "RC-505MK2 MIDI 1", "IO")]
M4 = [("hw:1,0,0", "M4 MIDI 1", "IO")]


def test_describe_recognises_the_real_rig():
    assert describe("LAUNCHKEY MK3 37 LKMK3 MIDI OUT")["label"] == "Novation Launchkey 37 MK3"
    assert describe("MPK mini 3 MIDI 1") == dict(label="Akai MPK mini 3", kind="keyboard", role="play")
    assert describe("RC-505MK2 MIDI 1") == dict(label="Boss RC-505 mkII", kind="looper", role="off")
    assert describe("M4 MIDI 1") == dict(label="MOTU M4 (5-pin MIDI)", kind="interface", role="off")
    assert describe("Mystery Pad MIDI 1") == dict(label="Mystery Pad MIDI 1", kind="device", role="play")
    assert describe("Akai MPK mini MIDI 1")["label"] == "Akai MPK mini"        # original (no number)
    assert describe("Launchkey 49")["label"] == "Novation Launchkey 49"         # no MK number in the name


def test_snapshot_carries_label_and_kind_but_keeps_raw_id(rig):
    rig.ports = LK + MPK + RC505 + M4
    rig.inp.scan_once()
    snap = {d["id"]: d for d in rig.inp.snapshot()}
    assert snap["MPK mini 3 MIDI 1"]["label"] == "Akai MPK mini 3" and snap["MPK mini 3 MIDI 1"]["kind_label"] == "Keyboard"
    assert snap["RC-505MK2 MIDI 1"]["kind_label"] == "Looper" and snap["M4 MIDI 1"]["kind_label"] == "Interface"
    assert snap["Launchkey MK3 37 MIDI"]["label"] == "Novation Launchkey 37 MK3"
    assert not any(d["named"] for d in snap.values())


def test_looper_and_interface_start_off_and_stay_silent(rig):
    rig.ports = MPK + RC505 + M4
    rig.inp.scan_once()
    snap = {d["id"]: d["role"] for d in rig.inp.snapshot()}
    assert snap == {"MPK mini 3 MIDI 1": "play", "RC-505MK2 MIDI 1": "off", "M4 MIDI 1": "off"}
    rig.open["hw:7,0,0"].feed(0x90, 60, 100)
    rig.open["hw:1,0,0"].feed(0x90, 62, 100)
    rig.drain()
    assert not rig.app.synth.voices


def test_a_role_you_pick_beats_the_default(rig):
    rig.ports = RC505
    rig.inp.scan_once()
    rig.inp.set_role("RC-505MK2 MIDI 1", "play")
    rig.open["hw:7,0,0"].feed(0x90, 60, 100)
    rig.drain()
    assert [v.note for v in rig.app.synth.voices] == [60]
    assert Inputs(rig.app, scan=lambda: [], opener=rig._open).role_of("RC-505MK2 MIDI 1") == "play"


def test_midi_through_is_never_opened_or_listed(rig):
    rig.ports = MPK + [("hw:0,0,0", "Midi Through Port-0", "IO")]
    rig.inp.scan_once()
    assert list(rig.open) == ["hw:3,0,0"]
    assert [d["id"] for d in rig.inp.snapshot()] == ["MPK mini 3 MIDI 1"]


def test_rename_persists_trims_and_clears(rig):
    rig.ports = MPK
    rig.inp.scan_once()
    rig.inp.set_name("MPK mini 3 MIDI 1", "   little   keys  ")
    d = rig.inp.snapshot()[0]
    assert d["label"] == "little keys" and d["named"] and d["id"] == "MPK mini 3 MIDI 1"
    assert Inputs(rig.app, scan=lambda: [], opener=rig._open).names == {"MPK mini 3 MIDI 1": "little keys"}
    rig.inp.set_name("MPK mini 3 MIDI 1", "x" * 100)
    assert len(rig.inp.snapshot()[0]["label"]) == 40
    rig.inp.set_name("MPK mini 3 MIDI 1", "  ")                 # empty = automatic name again
    d = rig.inp.snapshot()[0]
    assert d["label"] == "Akai MPK mini 3" and not d["named"]
    assert Inputs(rig.app, scan=lambda: [], opener=rig._open).names == {}


def test_rename_through_the_api_announces_to_the_gui(rig):
    rig.app.inputs = rig.inp
    rig.ports = MPK
    rig.inp.scan_once()
    q = rig.app.bus.subscribe()
    rig.app.call("midi_name", dict(id="MPK mini 3 MIDI 1", name="Desk MPK"))
    assert rig.app.state()["inputs"][0]["label"] == "Desk MPK"
    assert any(q.get()[0] == "inputs" for _ in range(q.qsize()))
