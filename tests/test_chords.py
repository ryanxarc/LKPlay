import pytest

from lkplay import chords


@pytest.mark.parametrize("pitches,expect", [
    ([60, 64, 67], "C"), ([57, 60, 64], "Am"), ([55, 59, 62, 65], "G7"), ([48, 52, 55, 59], "Cmaj7"),
    ([59, 62, 67], "G/B"), ([60, 64, 67, 70], "C7"), ([62, 65, 69, 72], "Dm7"), ([60, 67], "C5"),
    ([64], "E"), ([60, 64, 68], "Caug"), ([60, 62, 67], "Csus2"), ([71, 74, 77], "Bdim"), ([55, 60, 64], "C/G"),
    ([60, 61, 62], "C-Db-D"),                         # no clear chord: the plain notes, low to high
    ([60, 72, 64, 67], "C"),                          # octaves and order do not matter
])
def test_names(pitches, expect):
    assert chords.name(pitches) == expect


def test_hands_from_names_or_pitch():
    assert chords.hands([(1, "Right hand", 70), (2, "Left hand", 45)]) == {1: "R", 2: "L"}
    assert chords.hands([(1, "Piano", 70), (2, "Bass", 40)]) == {1: "R", 2: "L"}
    assert chords.hands([(1, "x", 40), (2, "y", 55), (3, "z", 70), (4, "w", 80)]) == {1: "L", 2: "L", 3: "R", 4: "R"}
    assert chords.hands([(1, "Piano", 60)]) == {1: None}


def test_blocks_group_chords_and_never_overlap_in_a_hand():
    notes = [(0.0, 2.0, 48, 90, 2), (0.0, 2.0, 52, 90, 2), (0.0, 2.0, 55, 90, 2),      # left: C for two beats (ids 0-2)
             (1.0, 1.0, 55, 90, 2), (1.0, 1.0, 59, 90, 2), (1.0, 1.0, 62, 90, 2),      # left: G arrives at beat 1, cutting the C short
             (0.0, 1.0, 72, 90, 1), (1.0, 1.0, 74, 90, 1)]                               # right: single notes
    b = chords.blocks(notes, {1: "R", 2: "L"})
    left = [x for x in b if x["h"] == "L"]
    assert [(x["n"], x["s"], x["d"]) for x in left] == [("C", 0.0, 1.0), ("G", 1.0, 1.0)]
    assert left[0]["ids"] == [0, 1, 2]
    assert [x["n"] for x in b if x["h"] == "R"] == ["C", "D"]


def test_single_track_splits_at_middle_c():
    notes = [(0.0, 1.0, 48, 90, 1), (0.0, 1.0, 64, 90, 1)]
    b = chords.blocks(notes, {1: None})
    assert {x["h"] for x in b} == {"L", "R"}


# ------------------------------------------------ the live "what am I playing" window
def test_playing_event_names_the_chord_you_hold_and_ignores_lesson_backing(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from lkplay.app import App
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    q = app.bus.subscribe()

    def last():
        out = None
        while not q.empty():
            k, p = q.get()
            if k == "playing":
                out = p
        return out
    for n in (57, 60, 64):
        app.synth.note_on(n, 100)
    assert last() == dict(notes=[57, 60, 64], name="Am")
    app.synth.note_off(64)
    assert last()["name"] == "A-C"
    app.synth.note_on(70, 100, tap=False)                       # lkplay's own backing note: not you
    app.synth.note_off(70, tap=False)
    assert last() is None
    app.call("panic", {})
    assert last() == dict(notes=[], name="")
