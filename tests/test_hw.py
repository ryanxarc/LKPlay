import numpy as np
import pytest
from lkplay.alsa import MidiParser, PCM, AlsaError, list_audio_cards, list_midi_ports
from lkplay.launchkey import Launchkey, DAW_PAD_NOTES, DAW_MODE_ON, DAW_MODE_OFF
from lkplay.synth import Synth, to_int16
from lkplay.dsp import BLOCK, SR


class FakeOut:
    def __init__(self): self.sent = []
    def write(self, d): self.sent.append(bytes(d))


def drain(s): s.render()


def test_parser_running_status_and_split_chunks():
    p = MidiParser()
    msgs = p.feed(bytes([0x90, 60, 100, 64, 90]))          # running status
    msgs += p.feed(bytes([0xB0, 21]))                      # split across chunks
    msgs += p.feed(bytes([64]))
    assert msgs == [(0x90, 60, 100), (0x90, 64, 90), (0xB0, 21, 64)]


def test_parser_ignores_sysex_and_realtime():
    p = MidiParser()
    data = bytes([0xF8, 0xF0, 0x00, 0x20, 0x29, 0x7F, 0xF7, 0x90, 60, 1, 0xFE])
    assert p.feed(data) == [(0x90, 60, 1)]


def test_keys_play_notes_and_wheels_work():
    s = Synth(); ctl = Launchkey(s)
    ctl.handle((0x90, 60, 100), "main"); drain(s)
    assert len(s.voices) == 1
    ctl.handle((0x80, 60, 0), "main"); drain(s)
    assert not s.voices[0].held
    ctl.handle((0xE0, 0, 127), "main"); drain(s)
    assert s.g.bend > 1.9
    ctl.handle((0xB0, 1, 127), "main"); drain(s)
    assert s.g.mod == 1.0
    ctl.handle((0xB0, 64, 127), "main"); drain(s)
    assert s.sustain


def test_note_on_vel0_is_note_off():
    s = Synth(); ctl = Launchkey(s)
    ctl.handle((0x90, 60, 100), "main"); drain(s)
    ctl.handle((0x90, 60, 0), "main"); drain(s)
    assert not s.voices[0].held


def test_daw_pads_play_drums_not_notes_and_flash_leds():
    from lkplay.launchkey import pad_color, COLOR_HIT
    s = Synth(); out = FakeOut(); ctl = Launchkey(s, out); ctl.start()
    assert out.sent[0] == DAW_MODE_ON
    frame = out.sent[1]                                   # initial LED frame: 16 colours
    assert len(frame) == 48 and frame[2] == pad_color(0) and frame[8 * 3 + 2] == pad_color(8)
    ctl.handle((0x90, DAW_PAD_NOTES[8], 127), "daw"); drain(s)       # bottom-row pad 1 = kick
    assert len(s.drum_voices) == 1 and len(s.voices) == 0
    assert out.sent[-1] == bytes([0x90, DAW_PAD_NOTES[8], COLOR_HIT])  # white flash
    ctl.handle((0x90, DAW_PAD_NOTES[8], 0), "daw")                    # release restores colour
    assert out.sent[-1] == bytes([0x90, DAW_PAD_NOTES[8], pad_color(8)])
    ctl.stop()
    assert out.sent[-1] == DAW_MODE_OFF


def test_plain_mode_drum_pads_also_play():
    s = Synth(); ctl = Launchkey(s)
    ctl.handle((0x99, 36, 100), "main"); drain(s)       # 36 = bottom-left pad = Kick
    assert len(s.drum_voices) == 1 and len(s.voices) == 0
    assert s.drum_voices[0].s is s.kits[0].samples[8]


def test_knobs_map_to_eight_controls():
    s = Synth(); ctl = Launchkey(s)
    for i, cc in enumerate(range(21, 29)):
        ctl.handle((0xB0, cc, 127), "main")
    drain(s)
    assert s.g.cut_oct == 3.0 and s.fxmix["reverb"] == 1.0 and s.master > 1.1


def test_alsa_pcm_null_device_accepts_audio():
    try:
        pcm = PCM("null", SR, 2, 30000)
    except AlsaError as e:
        pytest.skip(f"no ALSA null device here: {e}")
    s = Synth(); s.note_on(60, 100)
    for _ in range(40):
        pcm.write(np.ascontiguousarray(to_int16(s.render(BLOCK))))
    pcm.close()


def test_discovery_does_not_crash():
    assert isinstance(list_audio_cards(), list)
    assert isinstance(list_midi_ports(), list)
