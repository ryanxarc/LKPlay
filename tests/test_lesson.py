"""Lessons: the clock is the song position, speed, loop, wait-for-me, judging and rushing / dragging."""
import types

import pytest

from lkplay.dsp import SR
from lkplay.lesson import Lesson
from smf_make import smf as mk, track, notes
from test_inputs import Rig

BLOCK = 256
BPM = 120.0                                          # 2 beats a second, so a beat is 0.5 s


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    r.app.inputs = r.inp
    r.app.audio_out = types.SimpleNamespace(latency_ms=0, snapshot=lambda: None)
    r.t = [0.0]
    r.app.lesson._now = lambda: r.t[0]
    r.app.sync._now = lambda: r.t[0]
    r.les = r.app.lesson
    yield r
    r.les.stop()
    r.inp.stop()


def song(right=((0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 65)), left=((0, 4, 48),), ppq=480):
    return mk([track([], name="meta", tempo_bpm=BPM, sig=(4, 2)),
               track(notes(list(right), ppq), name="Right"), track(notes(list(left), ppq), name="Left")], ppq=ppq)


def advance(rig, seconds):
    """Run audio blocks, calling step() each block like the 2 ms thread would."""
    for _ in range(int(round(seconds * SR / BLOCK))):
        rig.t[0] += BLOCK / SR
        rig.app.clock.process(BLOCK)
        rig.les.step()


def play(rig, note):
    rig.app.synth.note_on(note, 100)                 # a person's key: reaches the lesson through the synth's tap


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get())
    return out


def synth_events(rig):
    ev = []
    while not rig.app.synth.events.empty():
        ev.append(rig.app.synth.events.get())
    return ev


# --------------------------------------------------------------- loading
def test_load_picks_roles_and_saves_a_copy(rig):
    rig.les.load_bytes(song(), "My Song.mid")
    assert rig.les.roles == {1: "play", 2: "hear"}
    assert rig.les.list() == ["My Song"]
    again = Lesson(rig.app)
    again.open("My Song")
    assert again.song.bpm == pytest.approx(BPM)
    with pytest.raises(ValueError):
        again.open("nope")
    payload = rig.les.song_payload()
    assert payload["info"]["bar_beats"] == 4 and len(payload["notes"]) == 5


def test_bad_files_give_a_clear_error_and_keep_the_old_song(rig):
    rig.les.load_bytes(song(), "a")
    with pytest.raises(ValueError):
        rig.les.load_bytes(b"not midi", "b")
    assert rig.les.song is not None and rig.les.name == "a"


# ----------------------------------------------------------- transport
def test_start_takes_the_clock_counts_in_and_restores_everything(rig):
    clk, les = rig.app.clock, rig.les
    clk.set(bpm=77, beats=3, save=False)
    les.load_bytes(song(), "s")
    les.set(speed=0.5)
    les.start()
    assert rig.app.sync.forced and clk.running and clk.bpm == pytest.approx(60.0) and clk.beats == 4
    assert les._pos() == pytest.approx(-4.0)                       # one bar of count-in
    advance(rig, 8.1)                                              # 4 beats at 60 bpm = 4 s of count-in, then the song
    assert les._pos() == pytest.approx(4.1, abs=0.05)
    les.stop()
    assert not clk.running and not rig.app.sync.forced and clk.bpm == 77 and clk.beats == 3 and not clk.mute


def test_count_in_can_be_off_and_click_can_be_muted(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False, click=False)
    les.start()
    assert les._pos() == 0.0 and rig.app.clock.mute
    advance(rig, 0.5)
    assert rig.app.clock.process(BLOCK) is None                    # no click while muted


def test_the_song_plays_the_hear_tracks_in_time_and_ends(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    synth_events(rig)
    les.start()
    advance(rig, 0.1)
    assert ("on", 48, 90) in synth_events(rig)                      # the left hand starts with the song
    advance(rig, 7.0)                                               # 4 beats + 1 beat of tail = 2.5 s: finished by now
    assert les.state == "done" and not rig.app.clock.running
    assert ("off", 48) in synth_events(rig)


def test_speed_change_while_running_and_clamped(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.start()
    les.set(speed=0.75)
    assert rig.app.clock.bpm == pytest.approx(90.0)
    les.set(speed=9)
    assert les.speed == 1.5 and rig.app.clock.bpm == pytest.approx(180.0)


def test_pressing_the_metronome_button_ends_the_lesson(rig):
    rig.les.load_bytes(song(), "s")
    rig.les.start()
    rig.app.call("metro", {})
    assert rig.les.state == "idle" and not rig.app.clock.running
    rig.les.start()
    with pytest.raises(ValueError):
        rig.app.call("tempo", {"bpm": 90})


def test_pause_freezes_position_and_silences(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    advance(rig, 0.6)
    les.pause()
    p = les._pos()
    advance(rig, 1.0)
    assert les._pos() == p and les.state == "paused"
    les.pause(False)
    advance(rig, 0.5)
    assert les._pos() > p and les.state == "playing"


# --------------------------------------------------------------- judging
def run_to(rig, beat):
    """Advance until the HEARD position reaches `beat`."""
    while rig.les._heard() < beat:
        advance(rig, BLOCK / SR)


def test_hits_are_timed_and_reported_as_rushing_or_dragging(rig):
    les = rig.les
    q = rig.app.bus.subscribe()
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    run_to(rig, 0.0)
    play(rig, 60)                                                   # right on time
    run_to(rig, 1.1)                                                # 0.1 beat = 50 ms late
    play(rig, 62)
    run_to(rig, 2.2)                                                # 100 ms late
    play(rig, 64)
    hits = [p for k, p in drain(q) if k == "lessonhit"]
    assert [h["i"] for h in hits] == [0, 1, 2] or len(hits) == 3
    ms = [h["ms"] for h in hits]
    assert abs(ms[0]) < 15 and 40 <= ms[1] <= 65 and 90 <= ms[2] <= 115
    st = les.stats.summary()
    assert st["hits"] == 3 and st["mean_ms"] > 30                   # positive = dragging


def test_early_notes_read_as_rushing(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    run_to(rig, 0.9)
    play(rig, 60)                                                   # note is at beat 0: wrong, too early -> extra, not a hit
    run_to(rig, 0.9)
    play(rig, 62)                                                   # note at beat 1, 0.1 beat (50 ms) early
    assert les.stats.recent[-1] == pytest.approx(-50, abs=15)


def test_missed_and_wrong_notes_are_counted(rig):
    les = rig.les
    q = rig.app.bus.subscribe()
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    run_to(rig, 0.0)
    play(rig, 61)                                                   # a wrong key
    run_to(rig, 1.8)                                                # beats 0 and 1 passed unplayed
    ev = drain(q)
    assert sorted(p["i"] for k, p in ev if k == "lessonmiss") == [0, 1]
    assert any(k == "lessonextra" for k, p in ev)
    st = les.stats.summary()
    assert st["misses"] == 2 and st["extras"] == 1 and st["accuracy"] == 0


def test_audio_latency_is_compensated_so_a_player_who_hears_on_the_beat_scores_zero(rig):
    rig.app.audio_out = types.SimpleNamespace(latency_ms=60)
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    advance(rig, 0.5 + 0.06)                                         # beat 1 sounds in the headphones 60 ms after it is clocked
    play(rig, 62)
    assert abs(les.stats.recent[-1]) < 15


# ------------------------------------------------------------------ loop
def test_loop_wraps_without_a_gap_resets_notes_and_keeps_pass_summary(rig):
    les = rig.les
    q = rig.app.bus.subscribe()
    les.load_bytes(song(), "s")
    les.set(countin=False, loop=[0, 2])
    les.start()
    run_to(rig, 0.0)
    play(rig, 60)
    run_to(rig, 1.0)
    play(rig, 62)
    advance(rig, 0.52)                                               # just past beat 2: wrapped
    assert les._pos() < 0.2 and rig.app.clock.running
    assert les.last["hits"] == 2 and les.stats.hits == 0
    assert any(k == "lessonreset" for k, p in drain(q))
    play(rig, 60)                                                    # the first note can be hit again on the next pass
    assert les.stats.hits == 1
    with pytest.raises(ValueError):
        les.set(loop=[1, 1.2])
    les.set(loop=None)
    assert les.loop is None


def test_seek_moves_the_song_and_forgets_later_results(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    advance(rig, 0.3)
    les.seek(2.0)
    advance(rig, BLOCK / SR * 2)
    assert 1.99 < les._pos() < 2.2


# ------------------------------------------------------------ wait for me
def test_wait_mode_freezes_until_the_note_is_played_then_runs(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False, mode="wait")
    les.start()
    advance(rig, 0.8)
    assert les.state == "waiting" and rig.app.clock.hold          # the first note (beat 0) has not been played
    p = les._pos()
    advance(rig, 2.0)
    assert les._pos() == p
    play(rig, 62)                                                   # the wrong key does nothing
    assert les.state == "waiting" and les.stats.extras == 1
    play(rig, 60)
    assert les.state == "playing" and not rig.app.clock.hold
    advance(rig, 0.8)
    assert les.state == "waiting" and les._pos() == pytest.approx(1.0, abs=0.1)      # now waiting at beat 1


def test_wait_mode_chords_need_every_note_and_early_playing_never_stops_time(rig):
    les = rig.les
    les.load_bytes(song(right=((0, 1, 60), (0, 1, 64), (1, 1, 67))), "s")
    les.set(countin=False, mode="wait")
    les.start()
    advance(rig, 0.3)
    assert les.state == "waiting"
    play(rig, 60)
    assert les.state == "waiting"                                    # still needs the E
    play(rig, 64)
    assert les.state == "playing"
    run_to(rig, 0.85)
    play(rig, 67)                                                    # played a touch early: time never has to stop
    advance(rig, 0.6)
    assert les.state != "waiting"


# ----------------------------------------------------------------- misc
def test_roles_change_what_is_judged_and_heard(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(roles={"1": "hear", "2": "play"})
    assert [les._all[i][2] for i in les._play] == [48]
    with pytest.raises(ValueError):
        les.set(roles={"1": "dance"})
    les.set(roles={"1": "off", "2": "off"})
    with pytest.raises(ValueError):
        les.start()


def test_settings_persist(rig):
    rig.les.set(speed=0.6, mode="wait", countin=False)
    again = Lesson(rig.app)
    assert (again.speed, again.mode, again.countin) == (0.6, "wait", False)


def test_state_and_api(rig):
    rig.les.load_bytes(song(), "s")
    st = rig.app.state()["lesson"]
    assert st["loaded"] and st["song"]["notes"] and st["roles"] == {"1": "play", "2": "hear"}
    rig.app.call("lesson_set", dict(speed=0.5, loop=[0, 4], roles={"2": "off"}))
    rig.app.call("lesson_start", {})
    assert rig.les.active
    rig.app.call("lesson_pause", dict(on=True))
    rig.app.call("lesson_seek", dict(beat=1))
    rig.app.call("lesson_stop", {})
    assert not rig.les.active
    rig.app.call("lesson_delete", dict(name="s"))
    assert rig.les.list() == []


# --------------------------------------------------------------- the web
def test_midi_upload_over_http_loads_the_lesson_and_bad_files_are_refused(rig):
    import json
    import urllib.error
    import urllib.request
    from lkplay.server import start_server
    srv = start_server(rig.app, 0)
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        req = urllib.request.Request(base + "/lesson_upload?name=Moonlight%20Sonata.mid", data=song(), method="POST")
        assert json.load(urllib.request.urlopen(req))["ok"]
        assert rig.les.name == "Moonlight Sonata" and rig.les.song is not None
        assert json.load(urllib.request.urlopen(base + "/api/state"))["lesson"]["song"]["info"]["bar_beats"] == 4
        bad = urllib.request.Request(base + "/lesson_upload?name=x", data=b"nope", method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400 and "MIDI" in json.load(e.value)["error"]
    finally:
        srv.shutdown()


# ------------------------------------------------------- reaching the keys
def test_transpose_moves_what_is_shown_heard_and_judged(rig):
    les = rig.les
    les.load_bytes(song(right=((0, 1, 40), (1, 1, 43)), left=((0, 4, 36),)), "low")
    q = rig.app.bus.subscribe()
    les.set(transpose=12, countin=False)
    assert [n[2] for n in les.song_payload()["notes"]] == [52, 55, 48]        # right hand 40, 43 then left hand 36
    assert any(k == "lessonsong" for k, p in drain(q))
    synth_events(rig)
    les.start()
    advance(rig, 0.05)
    assert ("on", 48, 90) in synth_events(rig)                                 # the heard left hand moved too: harmony intact
    play(rig, 52)                                                              # the shifted note is the one that counts
    assert les.stats.hits == 1
    les.set(transpose=0)
    assert les._all[0][2] == 40
    with pytest.raises(ValueError):
        les.set(transpose=40)


def test_fit_picks_the_octave_that_puts_your_part_on_the_keyboard(rig):
    les = rig.les
    les.load_bytes(song(right=((0, 1, 36), (1, 1, 40), (2, 1, 43))), "low")   # C2..G2: below a Launchkey 37 (C3 and up)
    snap = les.snapshot()
    assert snap["reach"] == dict(below=3, above=0) and snap["suggest"] == 12 and snap["keys"] == [48, 84]
    rig.app.call("lesson_fit", {})
    assert les.transpose == 12 and les.snapshot()["reach"] == dict(below=0, above=0)
    les.load_bytes(song(right=((0, 1, 60), (1, 1, 72))), "ok")
    assert les.fit_shift() == 0                                                # already in reach: leave it
    les.load_bytes(song(right=((0, 1, 96), (1, 1, 100))), "high")
    assert les.fit_shift() == -24


def test_finishing_a_song_keeps_your_final_numbers_on_screen(rig):
    les = rig.les
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    advance(rig, 0.05)
    play(rig, 60)
    advance(rig, 7.0)
    assert les.state == "done"
    assert les.stats.hits == 1 and les.stats.misses == 3                     # not reset to zero
    assert les.last["hits"] == 1


def test_extra_keys_say_why_they_did_not_count(rig):
    les = rig.les
    q = rig.app.bus.subscribe()
    les.load_bytes(song(), "s")
    les.set(countin=False)
    les.start()
    run_to(rig, 0.0)
    play(rig, 72)                                                    # C5: the part wants C4 (60)
    play(rig, 61)                                                    # a plain wrong note
    advance(rig, 1.1)                                                # now about beat 2.2: the note at beat 1 is 1.2 beats gone
    play(rig, 62)                                                    # right key, but far too late for that note
    why = [p["why"] for k, p in drain(q) if k == "lessonextra"]
    assert "wrong octave" in why[0] and "C4" in why[0]
    assert why[1].startswith("wrong note")
    assert why[2].startswith("right note") and "late" in why[2]
