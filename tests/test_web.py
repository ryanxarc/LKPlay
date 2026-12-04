import http.server
import json
import threading
import time
import urllib.parse

import numpy as np
import pytest

from lkplay import config, websearch
from lkplay.app import App
from lkplay.synth import Synth
from sf2_make import make_sf2

FONT = make_sf2()


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    """Stands in for musical-artifacts.com and archive.org."""
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _j(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/artifacts.json":
                assert q.get("q") == ["jazz kit"]
                self._j([dict(id=7, name="Brush Jazz Kit", description="soft\n brushes", license="CC0", formats=["sf2"]),
                         dict(id=8, name="Some synth preset", description="x", formats=["fxp"])])
            elif u.path == "/artifacts/7.json":
                self._j(dict(id=7, name="Brush Jazz Kit", file=dict(url="/uploads/7/Brush%20Kit.sf2")))
            elif u.path == "/uploads/7/Brush%20Kit.sf2":
                self.send_response(200); self.send_header("Content-Length", str(len(FONT))); self.end_headers(); self.wfile.write(FONT)
            elif u.path == "/advancedsearch.php":
                self._j(dict(response=dict(docs=[dict(identifier="jazzpack", title="Jazz Pack", description=["<b>big</b> jazz"], licenseurl="https://cc/by")])))
            elif u.path == "/metadata/jazzpack":
                self._j(dict(files=[dict(name="readme.txt", size="5"), dict(name="Piano Pack.sf2", size=str(len(FONT)), source="original"),
                                    dict(name="Piano Pack.mp3", size="5", source="derivative")]))
            elif u.path == "/download/jazzpack/Piano%20Pack.sf2":
                self.send_response(200); self.send_header("Content-Length", str(len(FONT))); self.end_headers(); self.wfile.write(FONT)
            else:
                self.send_response(404); self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setattr(websearch, "MA", base)
    monkeypatch.setattr(websearch, "IA", base)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    yield base
    srv.shutdown()


def _wait(app, id_, t=15):
    end = time.time() + t
    while time.time() < end:
        j = app.library.jobs.get(id_)
        if j and j["state"] in ("done", "error"):
            return j
        time.sleep(0.02)
    raise AssertionError(app.library.jobs)


def test_search_both_sites(fake):
    res = websearch.search("jazz kit")
    names = {(r["source"], r["name"]) for r in res["results"]}
    assert ("musical-artifacts", "Brush Jazz Kit") in names and ("archive", "Jazz Pack") in names
    assert not any(r["name"] == "Some synth preset" for r in res["results"])      # non-soundfont filtered out
    assert res["errors"] == []
    ma = next(r for r in res["results"] if r["source"] == "musical-artifacts")
    assert ma["desc"] == "soft brushes" and ma["license"] == "CC0"


def test_search_survives_one_site_down(fake, monkeypatch):
    monkeypatch.setattr(websearch, "IA", "http://127.0.0.1:9")
    res = websearch.search("jazz kit")
    assert any(r["source"] == "musical-artifacts" for r in res["results"])
    assert len(res["errors"]) == 1 and "Internet Archive" in res["errors"][0]


def test_web_install_both_sources(fake, tmp_path):
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    app.call("web_install", dict(source="musical-artifacts", ref="7", name="Brush Jazz Kit", license="CC0", page="p"))
    assert _wait(app, "my-brush-jazz-kit")["state"] == "done"
    files = app.call("web_files", dict(ref="jazzpack"))["files"]
    assert [f["name"] for f in files] == ["Piano Pack.sf2"]
    app.call("web_install", dict(source="archive", ref="jazzpack", name="Jazz Pack piano", pick="Piano Pack.sf2"))
    assert _wait(app, "my-jazz-pack-piano")["state"] == "done"
    meta = {m["id"]: m for m in app.library.installed()}
    assert meta["my-brush-jazz-kit"]["license"] == "CC0"


def test_folder_setting_persists_and_moves(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    from lkplay.library import Library
    lib = Library(lambda *a, **k: None, lambda: None)                 # no explicit root: follows config
    assert lib.root.startswith(str(tmp_path / "data"))
    (tmp_path / "x.sf2").write_bytes(FONT)
    lib.import_file(str(tmp_path / "x.sf2"), "Mine")
    end = time.time() + 10
    while time.time() < end and not lib.installed():
        time.sleep(0.02)
    new = tmp_path / "elsewhere" / "sounds"
    lib.set_dir(str(new), move=True)
    assert lib.root == str(new) and [m["id"] for m in lib.installed()] == ["my-mine"]
    assert (new / "my-mine.sf2").exists()
    assert config.load()["instrument_dir"] == str(new)
    again = Library(lambda *a, **k: None, lambda: None)               # a fresh start picks it up
    assert again.root == str(new) and len(again.installed()) == 1
    again.set_dir(lib.snapshot()["default_dir"], move=True)           # reset to default clears the setting
    assert "instrument_dir" not in config.load()
    with pytest.raises(ValueError):
        again.set_dir("/proc/nope/definitely")


def test_viz_event_shows_pitch_and_level():
    s = Synth()
    ev = []
    s.on_change = lambda k, p: ev.append(p) if k == "viz" else None
    s.note_on(69, 110)
    for _ in range(120):
        s.render()
    v = ev[-1]
    assert 0.02 < v["l"] <= 1.0 and v["rl"] > 0 and len(v["wave"]) == 128 and len(v["spec"]) > 40
    assert max(v["spec"]) > 60 and max(v["wave"]) > 0 > min(v["wave"])
    s.all_off()
    for _ in range(900):
        s.render()
    assert ev[-1]["l"] < 0.001 and max(ev[-1]["spec"]) == 0           # silence -> flat


def test_state_has_patch_vis_for_synth_not_sampled(tmp_path):
    app = App(controls_path=None, lib_dir=str(tmp_path / "lib"))
    st = app.state()
    assert all(x["vis"] and len(x["vis"]["amp"]) == 4 for x in st["sounds"])
    assert st["store"]["default_dir"]
