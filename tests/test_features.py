import http.client
import json
import threading

import numpy as np
import pytest

from lkplay import drums
from lkplay.app import App
from lkplay.controls import ACTIONS, ControlMap
from lkplay.dsp import BLOCK, SR
from lkplay.launchkey import Launchkey
from lkplay.presets import CATEGORIES, PRESETS
from lkplay.server import start_server
from lkplay.synth import MAX_DRUM_VOICES, Synth


def energy_frac(x, lo=0, hi=SR / 2):
    X = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return X[(f >= lo) & (f < hi)].sum() / X.sum()


# ----------------------------------------------------------------- library
def test_library_is_complete_and_well_formed():
    assert len(PRESETS) >= 40
    assert len({p["name"] for p in PRESETS}) == len(PRESETS)          # unique names
    for p in PRESETS:
        assert p["cat"] in CATEGORIES and p["desc"] and len(p["tags"]) >= 2, p["name"]
    for c in CATEGORIES:
        assert any(p["cat"] == c for p in PRESETS), c


def test_every_sound_is_audible_finite_and_not_clipping():
    for i, p in enumerate(PRESETS):
        s = Synth(); s.set_program(i)
        for n in ((36, 43) if p["cat"] == "bass" else (48, 55, 60, 64)):
            s.note_on(n, 100)
        a = np.concatenate([s.render() for _ in range(int(2.5 * SR / BLOCK))])
        assert np.isfinite(a).all(), p["name"]
        assert 0.15 < np.abs(a).max() <= 1.0, (p["name"], np.abs(a).max())


def test_stepping_walks_every_sound_then_wraps():
    s = Synth(); s.render()
    seen = []
    for _ in range(len(PRESETS)):
        seen.append(s.program); s.step_sound(1); s.render()
    assert sorted(seen) == list(range(len(PRESETS))) and s.program == seen[0]
    s.step_sound(-1); s.render()
    assert s.program == seen[-1]


def test_category_step_jumps_between_categories():
    s = Synth(); s.set_program(0); s.render()
    start = s.p["cat"]
    s.step_category(1); s.render()
    assert s.p["cat"] == CATEGORIES[(CATEGORIES.index(start) + 1) % len(CATEGORIES)]
    for _ in range(len(CATEGORIES) - 1):
        s.step_category(1); s.render()
    assert s.p["cat"] == start


# ------------------------------------------------------------------- drums
def test_kits_are_sane():
    kits = drums.get_kits()
    assert len(kits) == 3
    for k in kits:
        assert len(k.samples) == 16
        for i, smp in enumerate(k.samples):
            assert np.isfinite(smp).all() and 0.3 < np.abs(smp).max() <= 1.0, (k.name, i)
        for i in (8, 14, 15):                                   # kicks / sub live low
            assert energy_frac(k.samples[i], 0, 300) > 0.9, (k.name, drums.PAD_NAMES[i])
    for i in (12, 13):                                          # hats live high (clean kits)
        for k in kits[:2]:
            assert energy_frac(k.samples[i], 5000) > 0.8, (k.name, drums.PAD_NAMES[i])


def test_pad_hits_are_velocity_sensitive_and_audible():
    def peak(vel):
        s = Synth(); s.drum_hit(9, vel)
        return np.abs(np.concatenate([s.render() for _ in range(40)])).max()
    soft, hard = peak(20), peak(127)
    assert 0.02 < soft < hard * 0.6 and hard < 1.0


def test_hats_choke_each_other():
    s = Synth(); s.drum_hit(13, 100); s.render()                # open hat rings
    assert len(s.drum_voices) == 1
    s.drum_hit(12, 100); s.render(); s.render()                 # closed hat cuts it
    assert len(s.drum_voices) <= 1 and all(v.group is not None for v in s.drum_voices)
    # the open hat must be gone within a few blocks, only the (short) closed hat remains
    assert all(v.s is s.kits[0].samples[12] for v in s.drum_voices)


def test_drum_polyphony_is_capped_and_voices_free_themselves():
    s = Synth()
    for _ in range(MAX_DRUM_VOICES + 10):
        s.drum_hit(8, 100)
    s.render()
    assert len(s.drum_voices) <= MAX_DRUM_VOICES
    for _ in range(int(3 * SR / BLOCK)):
        s.render()
    assert s.drum_voices == []


def test_kit_switching_changes_the_sample():
    s = Synth(); s.set_kit(1); s.drum_hit(8, 100); s.render()
    assert s.drum_voices[0].s is drums.get_kits()[1].samples[8]
    s.step_kit(-1); s.step_kit(-1); s.render()
    assert s.kit == 2


# ------------------------------------------------------------------ learn
def test_learn_binds_and_persists_and_triggers(tmp_path):
    path = str(tmp_path / "controls.json")
    s = Synth(); cm = ControlMap(path); ctl = Launchkey(s, controls=cm)
    events = []
    ctl.emit = lambda kind, **kw: events.append((kind, kw))
    cm.start_learn("sound_next")
    ctl.handle((0xB0, 104, 127), "daw")                  # press a button
    assert cm.bindings == {"cc:104": "sound_next"} and events[0][1]["learned"] == "sound_next"
    start = s.program; s.render()
    ctl.handle((0xB0, 104, 0), "daw"); s.render()        # release does nothing
    assert s.program == start
    ctl.handle((0xB0, 104, 127), "daw"); s.render()      # press -> next sound
    assert s.program != start
    cm2 = ControlMap(path)                               # survives a restart
    assert cm2.bindings == {"cc:104": "sound_next"}


def test_knobs_wheels_and_pads_cannot_be_learned_as_buttons():
    s = Synth(); cm = ControlMap(None); ctl = Launchkey(s, controls=cm)
    for msg, src in (((0xB0, 21, 100), "main"), ((0xB0, 1, 100), "main"), ((0xB0, 64, 127), "main"),
                     ((0x90, 112, 100), "daw"), ((0x90, 60, 100), "main")):
        cm.start_learn("kit_next")
        ctl.handle(msg, src)
        assert cm.bindings == {}, msg
        assert cm.learning == "kit_next"                 # still waiting
    cm.start_learn("kit_next"); ctl.handle((0xB0, 105, 127), "main")
    assert cm.bindings == {"cc:105": "kit_next"}


def test_rebinding_replaces_old_binding_and_clear_works():
    cm = ControlMap(None)
    cm.bind("cc:104", "sound_next"); cm.bind("cc:104", "kit_next")      # same button, new job
    assert cm.bindings == {"cc:104": "kit_next"}
    cm.bind("cc:105", "kit_next")                                       # same job, new button
    assert cm.bindings == {"cc:105": "kit_next"}
    cm.clear("kit_next"); assert cm.bindings == {}
    assert set(cm.snapshot()) == set(ACTIONS)


def test_every_action_runs():
    s = Synth(); ctl = Launchkey(s, controls=ControlMap(None))
    for a in ACTIONS:
        ctl.run_action(a); s.render()


# --------------------------------------------------------------- web server
@pytest.fixture()
def server():
    app = App(controls_path=None)
    app.info.update(launchkey=True, audio="test")
    srv = start_server(app, port=0)
    yield app, srv.server_address[1]
    srv.shutdown()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, json.dumps(body) if body is not None else None, headers or {})
    r = c.getresponse()
    data = r.read()
    return r.status, data


def test_server_serves_page_and_state(server):
    app, port = server
    st, html = req(port, "GET", "/")
    assert st == 200 and b"lkplay" in html and b"EventSource" in html
    st, data = req(port, "GET", "/api/state")
    d = json.loads(data)
    assert st == 200 and len(d["sounds"]) == len(PRESETS) and len(d["pads"]) == 16 and len(d["knobs"]) == 8
    assert d["status"]["launchkey"] is True
    assert req(port, "GET", "/nope")[0] == 404


def test_server_api_drives_the_synth(server):
    app, port = server
    s = app.synth
    assert req(port, "POST", "/api/sound", {"id": 16})[0] == 200
    assert req(port, "POST", "/api/kit", {"id": 2})[0] == 200
    assert req(port, "POST", "/api/knob", {"i": 0, "v": 0.9})[0] == 200
    assert req(port, "POST", "/api/note", {"n": 60, "on": True, "v": 100})[0] == 200
    assert req(port, "POST", "/api/pad", {"i": 8, "v": 100})[0] == 200
    s.render()
    assert s.program == 16 and s.kit == 2 and abs(s.kv[0] - 0.9) < 1e-9
    assert len(s.voices) == 1 and len(s.drum_voices) == 1


def test_server_rejects_bad_requests(server):
    app, port = server
    assert req(port, "POST", "/api/bogus", {})[0] == 404
    assert req(port, "POST", "/api/sound", {"id": "abc"})[0] == 400
    assert req(port, "POST", "/api/sound", {})[0] == 404          # missing key
    st, _ = req(port, "POST", "/api/panic", {}, {"Origin": "http://evil.example"})
    assert st == 403                                               # cross-site POSTs refused
    st, _ = req(port, "POST", "/api/panic", {}, {"Origin": f"http://127.0.0.1:{port}"})
    assert st == 200


def test_server_streams_events(server):
    app, port = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/events")
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
    assert r.fp.readline().startswith(b": hello")
    r.fp.readline()
    req(port, "POST", "/api/sound", {"id": 3})
    app.synth.render()                                             # audio thread applies it + announces
    got = []
    while len(got) < 2:
        line = r.fp.readline().decode()
        if line.startswith("data: "):
            got.append(json.loads(line[6:]))
    assert got[0]["t"] == "sound" and got[0]["id"] == 3 and got[0]["name"] == "Dark Pad"
    assert got[1]["t"] == "knobs" and len(got[1]["knobs"]) == 8
    c.close()
