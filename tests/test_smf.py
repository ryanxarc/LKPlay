import pytest

from lkplay import smf
from smf_make import smf as mk, track, notes


def test_reads_notes_tempo_signature_and_track_names():
    cond = track([], name="Conductor", tempo_bpm=96, sig=(3, 2))
    right = track(notes([(0, 1, 60), (1, 0.5, 62), (1.5, 0.5, 64)]), name="Right hand")
    left = track(notes([(0, 3, 48)]), name="Left hand")
    s = smf.parse(mk([cond, right, left]))
    assert s.bpm == pytest.approx(96, abs=0.01) and (s.numerator, s.denominator) == (3, 4) and s.bar_beats == 3
    assert [t.name for t in s.tracks] == ["Right hand", "Left hand"]          # the empty conductor track is not a part
    assert s.tracks[0].notes[1][:3] == (1.0, 0.5, 62)
    assert s.length == pytest.approx(3.0)
    assert s.info()["tracks"][1] == dict(i=2, name="Left hand", count=1, low=48, high=48, drums=False, channel=1)


def test_running_status_and_velocity_zero_note_off():
    ppq = 96
    body = (b"\x00\xff\x51\x03\x07\xa1\x20"                    # 120 bpm
            b"\x00\x90\x3c\x64" b"\x30\x3e\x64"               # second note-on uses running status
            b"\x30\x3c\x00" b"\x30\x3e\x00"                    # note-offs as velocity-0 note-ons
            b"\x00\xff\x2f\x00")
    import struct
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq) + b"MTrk" + struct.pack(">I", len(body)) + body
    s = smf.parse(data)
    n = s.tracks[0].notes
    assert s.bpm == pytest.approx(120) and [(x[0], x[1], x[2]) for x in n] == [(0.0, 1.0, 60), (0.5, 1.0, 62)]


def test_drum_channel_and_unreleased_notes():
    ev = notes([(0, 1, 36), (1, 1, 38)], ch=9) + [(960, "on", 42, 90, 9)]
    s = smf.parse(mk([track(ev)]))
    assert s.tracks[0].is_drums and s.tracks[0].info()["count"] == 3
    assert s.tracks[0].notes[-1][1] > 0                                       # the never-released note got an end


def test_counts_tempo_changes_but_keeps_the_first_tempo():
    t = track(notes([(0, 1, 60)]), tempo_bpm=100)
    extra = bytes([0x83, 0x60, 0xFF, 0x51, 3]) + (300000).to_bytes(3, "big")          # a later tempo event
    body = t[8:-4] + extra + t[-4:]
    import struct
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body)) + body
    s = smf.parse(data)
    assert s.bpm == pytest.approx(100, abs=0.01) and s.tempo_changes == 1


@pytest.mark.parametrize("bad,msg", [
    (b"RIFFxxxxxxxxxxxxxxxx", "not a MIDI file"),
    (b"MThd" + b"\x00\x00\x00\x06\x00\x02\x00\x01\x01\xe0", "format 2"),
    (b"MThd" + b"\x00\x00\x00\x06\x00\x01\x00\x01\xe7\x28", "SMPTE"),
])
def test_clear_errors(bad, msg):
    with pytest.raises(smf.SmfError, match=msg):
        smf.parse(bad)


def test_file_with_no_notes_and_truncated_file():
    with pytest.raises(smf.SmfError, match="no notes"):
        smf.parse(mk([track([], tempo_bpm=100)]))
    data = mk([track(notes([(0, 1, 60), (1, 1, 62)]))])
    cut = smf.parse(data[:-9])                                                # a cut-off file keeps the notes that were complete
    assert cut.tracks[0].notes[0][2] == 60
