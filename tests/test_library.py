import http.server
import io
import json
import os
import tarfile
import threading
import time
import zipfile

import numpy as np
import pytest

from lkplay.app import App
from lkplay.dsp import BLOCK, SR
from lkplay.library import Library
from lkplay.sf2 import SF2, SF2Error
from sf2_make import make_sf2


def _wait(lib, id_, states=("done", "error"), t=15):
    end = time.time() + t
    while time.time() < end:
        j = lib.jobs.get(id_)
        if j and j["state"] in states:
            return j
        time.sleep(0.02)
    raise AssertionError(f"timed out: {lib.jobs.get(id_)}")


@pytest.fixture()
def web(tmp_path):
    """A local web server holding the test font in several packagings."""
    root = tmp_path / "www"
    root.mkdir()
    raw = make_sf2()
    (root / "plain.sf2").write_bytes(raw)
    with tarfile.open(root / "kit.tar.bz2", "w:bz2") as tf:
        ti = tarfile.TarInfo("pack/readme.txt"); ti.size = 2; tf.addfile(ti, io.BytesIO(b"hi"))
        ti = tarfile.TarInfo("pack/Font.sf2"); ti.size = len(raw); tf.addfile(ti, io.BytesIO(raw))
    with zipfile.ZipFile(root / "z.zip", "w") as z:
        z.writestr("deep/dir/font.SF2", raw)
    (root / "notes.sf2").write_bytes(b"<html>nope</html>" * 200)
    (root / "v3.sf2").write_bytes(make_sf2(version=3))
    (root / "fake.7z").write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\0" * 400)

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _lib(tmp_path, catalog):
    events, changed = [], []
    lib = Library(lambda kind, **kw: events.append((kind, kw)), lambda: changed.append(1),
                  root=str(tmp_path / "lib"), catalog=catalog)
    return lib, events, changed


def test_sf2_parse_and_zones(tmp_path):
    p = tmp_path / "t.sf2"
    p.write_bytes(make_sf2())
    sf = SF2(p)
    assert [(b, pr, n) for _, b, pr, n in sf.presets()] == [(0, 0, "Test Sine"), (128, 0, "Test Kit")]
    z = sf.zones(0)
    assert len(z) == 1 and z[0]["root"] == 60 and z[0]["mode"] == 1 and z[0]["klo"] == 0 and z[0]["khi"] == 127
    kz = sf.zones(1)
    assert sorted((a["klo"], a["khi"]) for a in kz) == [(36, 36), (38, 38)]


def test_sf2_rejects_bad_files(tmp_path):
    (tmp_path / "a.sf2").write_bytes(b"not a font at all" * 20)
    (tmp_path / "b.sf2").write_bytes(make_sf2(version=3))
    for name in ("a.sf2", "b.sf2"):
        with pytest.raises(SF2Error):
            SF2(tmp_path / name)


def test_sampled_instrument_plays_in_tune(tmp_path):
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    (tmp_path / "t.sf2").write_bytes(make_sf2())
    lib = app.library
    lib.import_file(str(tmp_path / "t.sf2"), "Test Font")
    _wait(lib, "my-test-font")
    time.sleep(0.2)
    s = app.synth
    s.render()                                         # drain the library event
    names = [p["name"] for p in s.sounds]
    assert "Test Sine" in names and any(k.name == "Test Kit" for k in s.kits)
    s.set_program(names.index("Test Sine"))
    s.render()
    s.note_on(69, 110)
    out = np.vstack([s.render() for _ in range(40)])
    assert np.abs(out).max() > 0.05
    freq = np.argmax(np.abs(np.fft.rfft(out[:, 0] * np.hanning(len(out))))) * SR / len(out)
    assert abs(freq - 440.0) < 5.0, freq
    s.note_off(69)
    tail = np.vstack([s.render() for _ in range(400)])
    assert np.abs(tail[-BLOCK:]).max() < 1e-3          # release finishes, voice is freed
    assert not s.voices


def test_sampled_kit_pads_and_choke(tmp_path):
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    (tmp_path / "t.sf2").write_bytes(make_sf2())
    app.library.import_file(str(tmp_path / "t.sf2"), "Kitty")
    _wait(app.library, "my-kitty")
    time.sleep(0.2)
    s = app.synth
    s.render()
    s.set_kit(next(i for i, k in enumerate(s.kits) if k.name == "Test Kit"))
    s.render()
    kit = s.kits[s.kit]
    assert kit.has[8] and kit.has[9] and not kit.has[12]       # kick + snare only
    assert kit.names[8] == "Kick" and kit.kinds[8] == "kick"
    s.drum_hit(8, 100)
    o = np.vstack([s.render() for _ in range(10)])
    assert np.abs(o).max() > 0.1 and o.shape[1] == 2
    s.drum_hit(12, 100)                                         # missing pad is silent, no crash
    s.render()
    st = app.state()
    k = next(k for k in st["kits"] if k["name"] == "Test Kit")
    assert k["sampled"] and k["has"][8] and len(k["names"]) == 16


def test_download_plain_tar_zip(tmp_path, web):
    cat = [dict(id=i, name=i, kind="piano", urls=[f"{web}/{f}"], license="x", credit="y")
           for i, f in (("p", "plain.sf2"), ("t", "kit.tar.bz2"), ("z", "z.zip"))]
    lib, events, changed = _lib(tmp_path, cat)
    for c in cat:
        lib.install(c["id"])
    for c in cat:
        assert _wait(lib, c["id"])["state"] == "done", lib.jobs[c["id"]]
    assert {m["id"] for m in lib.installed()} == {"p", "t", "z"}
    assert len(changed) == 3
    assert any(k == "dl" and kw["state"] == "downloading" for k, kw in events)
    sounds, kits = lib.build()
    assert len([s for s in sounds if s["name"] == "Test Sine"]) == 3 and len(kits) == 3
    snap = lib.snapshot()
    assert all(c["installed"] for c in snap["catalog"])
    time.sleep(0.3)
    assert not list((tmp_path / "lib").glob("lkplay-*"))          # temp dirs cleaned up
    lib.remove("t")
    assert {m["id"] for m in lib.installed()} == {"p", "z"}


@pytest.mark.parametrize("fname,needle", [("notes.sf2", "isn't a SoundFont"), ("v3.sf2", "SF3"),
                                          ("missing.sf2", "couldn't download"), ("fake.7z", "")])
def test_bad_downloads_report_errors(tmp_path, web, fname, needle):
    lib, events, changed = _lib(tmp_path, [dict(id="x", name="x", kind="piano", urls=[f"{web}/{fname}"])])
    lib.install("x")
    j = _wait(lib, "x")
    assert j["state"] == "error" and needle in j["msg"], j
    assert not lib.installed() and not changed
    time.sleep(0.3)
    assert [f for f in os.listdir(lib.root)] == []              # temp files cleaned up


def test_url_fallback_and_manual_entries(tmp_path, web):
    lib, *_ = _lib(tmp_path, [dict(id="f", name="f", kind="kit", urls=["http://127.0.0.1:9/nope.sf2", f"{web}/plain.sf2"]),
                              dict(id="m", name="m", kind="kit", manual=True)])
    lib.install("f")
    assert _wait(lib, "f")["state"] == "done"
    with pytest.raises(ValueError):
        lib.install("m")
    with pytest.raises(ValueError):
        lib.import_url("file:///etc/passwd")


def test_remove_rejects_path_tricks(tmp_path):
    lib, *_ = _lib(tmp_path, [])
    with pytest.raises(ValueError):
        lib.remove("../../etc/passwd")


def test_programs_filter_and_kit_force(tmp_path):
    lib, *_ = _lib(tmp_path, [])
    (tmp_path / "a.sf2").write_bytes(make_sf2())
    lib.import_file(str(tmp_path / "a.sf2"), "Sine As Kit", kind="kit")
    _wait(lib, "my-sine-as-kit")
    sounds, kits = lib.build()
    assert not sounds and len(kits) == 2                        # both presets forced to kits
    meta = lib.installed()[0]
    meta["programs"], meta["force"] = [5], None
    json.dump(meta, open(os.path.join(lib.root, meta["id"] + ".json"), "w"))
    sounds, kits = lib.build()
    assert not sounds and len(kits) == 1                        # program filter hides Test Sine (prog 0)


def test_upload_endpoint(tmp_path):
    from lkplay.server import start_server
    import urllib.request
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    srv = start_server(app, port=0)
    port = srv.server_address[1]
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/upload?name=Up%20Font&kind=sound",
                                     data=make_sf2(), method="POST")
        assert json.load(urllib.request.urlopen(req))["ok"]
        assert _wait(app.library, "my-up-font")["state"] == "done"
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/upload?name=zzz", data=b"", method="POST")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
    finally:
        srv.shutdown()
