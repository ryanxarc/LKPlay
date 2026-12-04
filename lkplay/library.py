"""Instrument library: catalog, background downloads, install / remove / import.

Everything lives in ~/.local/share/lkplay/instruments/ as <id>.sf2 plus a small
<id>.json describing it (name, license, credit, which presets to show).
"""
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile

from .sampler import LazyKit, LazySound, Source
from .sf2 import SF2, SF2Error

UA = "lkplay/3 (local instrument downloader)"
MAX_BYTES = 2 * 1024 ** 3
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")

# General MIDI program -> browser category
_GM_CATS = ["piano", "keys", "keys", "keys", "bass", "pad", "pad", "horns", "horns", "horns",
            "lead", "pad", "sfx", "keys", "keys", "sfx"]


def gm_cat(bank, prog):
    return _GM_CATS[min(prog // 8, 15)]


def factory_dir():
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "lkplay", "instruments")


def default_dir():
    """The saved folder from config.json if there is one, else the standard place."""
    from . import config
    d = config.load().get("instrument_dir")
    return os.path.expanduser(d) if d else factory_dir()


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:48] or "instrument"


def load_catalog():
    with open(CATALOG_PATH, encoding="utf-8") as f:
        return json.load(f)


class DownloadError(Exception):
    pass


# ------------------------------------------------------------- file plumbing
def _sniff(path):
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"RIFF" and head[8:12] == b"sfbk":
        return "sf2"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:3] == b"BZh" or head[:2] == b"\x1f\x8b" or head[:6] == b"\xfd7zXZ\x00" or tarfile.is_tarfile(path):
        return "tar"
    return "unknown"


def _copy_stream(src, dest):
    with open(dest, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)


def _extract_sf2(path, kind, dest, workdir):
    """Pull the (largest) .sf2 out of an archive into dest."""
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            cands = [i for i in z.infolist() if i.filename.lower().endswith(".sf2") and not i.is_dir()]
            if not cands:
                raise DownloadError("that archive has no .sf2 file inside")
            best = max(cands, key=lambda i: i.file_size)
            with z.open(best) as src:
                _copy_stream(src, dest)
    elif kind == "tar":
        with tarfile.open(path, "r:*") as tf:
            best = None
            for m in tf:
                if m.isfile() and m.name.lower().endswith(".sf2") and (best is None or m.size > best.size):
                    best = m
            if best is None:
                raise DownloadError("that archive has no .sf2 file inside")
            src = tf.extractfile(best)
            _copy_stream(src, dest)
    elif kind == "7z":
        exe = next((p for p in (shutil.which(n) for n in ("7z", "7zz", "7zr", "7za")) if p), None)
        if not exe:
            raise DownloadError("this one is a .7z archive and needs 7-Zip: sudo apt install p7zip-full "
                                "(then press Install again)")
        out = os.path.join(workdir, "x7z")
        os.makedirs(out, exist_ok=True)
        r = subprocess.run([exe, "x", "-y", "-bd", f"-o{out}", path], capture_output=True, timeout=1800)
        if r.returncode != 0:
            raise DownloadError("7-Zip couldn't unpack the download")
        found = []
        for root, dirs, files in os.walk(out):
            for fn in files:
                p = os.path.join(root, fn)
                if fn.lower().endswith(".sf2") and not os.path.islink(p):
                    found.append(p)
        if not found:
            raise DownloadError("that archive has no .sf2 file inside")
        shutil.move(max(found, key=os.path.getsize), dest)
    else:
        raise DownloadError("that file isn't a SoundFont (.sf2) or an archive containing one")


def _download(urls, dest, progress):
    last_err = None
    for url in urls:
        if not url.lower().startswith(("http://", "https://")):
            raise DownloadError("only http(s) links are supported")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                got, last = 0, 0.0
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if got > MAX_BYTES:
                        raise DownloadError("download is bigger than 2 GB, giving up")
                    now = time.time()
                    if now - last > 0.2:
                        progress(got, total)
                        last = now
                progress(got, total)
            if got < 1024:
                raise DownloadError("the server sent an empty file")
            return
        except DownloadError:
            raise
        except Exception as e:                       # network / HTTP errors: try the next link
            last_err = e
    raise DownloadError(f"couldn't download it ({last_err}). Check your connection, or get the file "
                        "in your browser and use Add file")


# --------------------------------------------------------------------- Library
class Library:
    def __init__(self, emit, on_change, root=None, catalog=None):
        self.emit = emit                  # emit(kind, **payload) -> GUI event bus
        self.on_change = on_change        # called (from a worker thread) after the installed set changes
        self.fixed_root = root is not None      # tests / explicit folders ignore the saved setting
        self.root = root or default_dir()
        self.catalog = catalog if catalog is not None else load_catalog()
        self.jobs = {}                    # id -> dict(state, pct, msg)
        self.errors = {}                  # installed id -> why it can't load
        self._lock = threading.Lock()
        self._sources = {}
        os.makedirs(self.root, exist_ok=True)

    # ---------------------------------------------------------------- state
    def installed(self):
        out = []
        for fn in sorted(os.listdir(self.root)):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(self.root, fn), encoding="utf-8") as f:
                        meta = json.load(f)
                except (OSError, ValueError):
                    continue
                if os.path.exists(os.path.join(self.root, meta.get("file", ""))):
                    out.append(meta)
        return out

    def snapshot(self):
        have = {m["id"]: m for m in self.installed()}
        items = []
        for c in self.catalog:
            it = {k: c.get(k) for k in ("id", "name", "kind", "size_mb", "desc", "tags", "license",
                                       "credit", "homepage", "manual", "verified")}
            it["installed"] = c["id"] in have
            it["job"] = self.jobs.get(c["id"])
            it["error"] = self.errors.get(c["id"])
            items.append(it)
        mine = [dict(id=m["id"], name=m["name"], license=m.get("license", ""), credit=m.get("credit", ""),
                     catalog=any(c["id"] == m["id"] for c in self.catalog),
                     size_mb=round(os.path.getsize(os.path.join(self.root, m["file"])) / 1048576, 1),
                     error=self.errors.get(m["id"]))
                for m in have.values()]
        return dict(catalog=items, installed=mine, dir=self.root, default_dir=factory_dir(), jobs=dict(self.jobs))

    # ---------------------------------------------------- building sounds
    def build(self):
        """(sounds, kits) for everything installed. Cheap: only reads preset names."""
        sounds, kits = [], []
        for meta in self.installed():
            path = os.path.join(self.root, meta["file"])
            src = self._sources.get(path) or self._sources.setdefault(path, Source(path))
            try:
                presets = src.sf.presets()
                self.errors.pop(meta["id"], None)
            except (SF2Error, OSError, ValueError, KeyError) as e:
                self.errors[meta["id"]] = str(e)
                continue
            programs = set(meta["programs"]) if meta.get("programs") else None
            force = meta.get("force")
            for idx, bank, prog, name in presets:
                if not name or name.upper() == "EOP":
                    continue
                is_kit = force == "kit" or (force != "sound" and bank == 128)
                if is_kit:
                    label = name if re.search(r"kit|drum|traps|comp", name, re.I) else name + " Kit"
                    kits.append(LazyKit(src, idx, label, f"{meta['name']} (sampled)",
                                        key=f"{meta['id']}:{bank}:{prog}:{name}"))
                    continue
                if programs is not None and (bank != 0 or prog not in programs):
                    continue
                cat = meta.get("cat") or gm_cat(bank, prog)
                sounds.append(dict(
                    name=name, cat=cat, desc=f"{meta['name']} (sampled)", tags=["sampled", meta["name"].split()[0].lower()],
                    inst=LazySound(src, idx, name), key=f"{meta['id']}:{bank}:{prog}:{name}",
                    fx=dict(chorus=0.0, delay=0.0, reverb=0.14), gain=1.0))
        return sounds, kits

    # -------------------------------------------------------------- actions
    def _set(self, id_, state, pct=0, msg=""):
        self.jobs[id_] = dict(state=state, pct=pct, msg=msg)
        self.emit("dl", id=id_, state=state, pct=pct, msg=msg)

    def _busy(self, id_):
        j = self.jobs.get(id_)
        return bool(j and j["state"] in ("downloading", "unpacking"))

    def install(self, id_):
        entry = next((c for c in self.catalog if c["id"] == id_), None)
        if not entry or entry.get("manual"):
            raise ValueError("that one has to be downloaded by hand, then use Add file")
        if self._busy(id_):
            return
        self._set(id_, "downloading", 0, "starting")
        threading.Thread(target=self._run_install, args=(entry,), daemon=True).start()

    def _run_install(self, entry):
        id_ = entry["id"]
        work = tempfile.mkdtemp(prefix="lkplay-", dir=self.root)
        try:
            raw = os.path.join(work, "download")

            def prog(got, total):
                self._set(id_, "downloading", int(100 * got / total) if total else 0,
                          f"{got / 1048576:.0f} MB" + (f" of {total / 1048576:.0f} MB" if total else ""))

            _download(entry["urls"], raw, prog)
            self._finish(id_, raw, work, dict(
                id=id_, name=entry["name"], desc=entry.get("desc", ""), license=entry.get("license", ""),
                credit=entry.get("credit", ""), source=entry["urls"][0], programs=entry.get("programs"),
                cat=entry.get("cat"), force=entry.get("force")))
        except (DownloadError, SF2Error, OSError, zipfile.BadZipFile, tarfile.TarError, subprocess.SubprocessError) as e:
            self._set(id_, "error", 0, str(e))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _finish(self, id_, raw, work, meta):
        self._set(id_, "unpacking", 100, "checking the file")
        kind = _sniff(raw)
        final = os.path.join(work, "final.sf2")
        if kind == "sf2":
            final = raw
        else:
            self._set(id_, "unpacking", 100, "unpacking")
            _extract_sf2(raw, kind, final, work)
        SF2(final)                                     # validates (and rejects SF3)
        meta["file"] = meta["id"] + ".sf2"
        dest = os.path.join(self.root, meta["file"])
        shutil.move(final, dest + ".part")
        os.replace(dest + ".part", dest)
        with open(os.path.join(self.root, meta["id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        self._sources.pop(dest, None)
        self._set(id_, "done", 100, "installed")
        self.on_change()

    def import_file(self, path, name=None, kind=None, delete_after=False):
        """Add a SoundFont (or an archive holding one) from a local path."""
        path = os.path.expanduser(str(path))
        if not os.path.isfile(path):
            raise ValueError("couldn't find that file")
        name = (name or os.path.splitext(os.path.basename(path))[0]).strip() or "My instrument"
        id_ = "my-" + slug(name)
        if self._busy(id_):
            return id_
        self._set(id_, "unpacking", 100, "importing")
        threading.Thread(target=self._run_import, args=(id_, name, path, kind, delete_after), daemon=True).start()
        return id_

    def _run_import(self, id_, name, path, kind, delete_after):
        work = tempfile.mkdtemp(prefix="lkplay-", dir=self.root)
        try:
            raw = os.path.join(work, "download")
            shutil.copyfile(path, raw)
            force = kind if kind in ("kit", "sound") else None
            self._finish(id_, raw, work, dict(id=id_, name=name, desc="Imported from your computer",
                                              license="Your own file", credit="", source="local", force=force))
        except (DownloadError, SF2Error, OSError, zipfile.BadZipFile, tarfile.TarError, subprocess.SubprocessError) as e:
            self._set(id_, "error", 0, str(e))
        finally:
            shutil.rmtree(work, ignore_errors=True)
            if delete_after:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def import_url(self, url, name=None, kind=None, extra=None, resolve=None):
        """Download from a link. `resolve` (optional) is a function returning the real link list."""
        if not resolve and not url.lower().startswith(("http://", "https://")):
            raise ValueError("that doesn't look like a web link")
        base = os.path.basename((url or "").split("?")[0]) or "download"
        name = (name or os.path.splitext(base)[0]).strip() or "My instrument"
        id_ = "my-" + slug(name)
        if self._busy(id_):
            return id_
        self._set(id_, "downloading", 0, "starting")
        threading.Thread(target=self._run_url, args=(id_, name, url, kind, extra or {}, resolve), daemon=True).start()
        return id_

    def _run_url(self, id_, name, url, kind, extra, resolve):
        work = tempfile.mkdtemp(prefix="lkplay-", dir=self.root)
        try:
            raw = os.path.join(work, "download")

            def prog(got, total):
                self._set(id_, "downloading", int(100 * got / total) if total else 0, f"{got / 1048576:.0f} MB")

            urls = [url]
            if resolve:
                self._set(id_, "downloading", 0, "finding the download link")
                try:
                    urls = resolve()
                except Exception as e:
                    raise DownloadError(f"couldn't find the file: {str(e)[:120]}")
            _download(urls, raw, prog)
            force = kind if kind in ("kit", "sound") else None
            meta = dict(id=id_, name=name, desc=extra.get("desc") or "Added from a link",
                        license=extra.get("license") or "See the source", credit=extra.get("credit", ""),
                        source=extra.get("page") or urls[0], force=force)
            self._finish(id_, raw, work, meta)
        except (DownloadError, SF2Error, OSError, zipfile.BadZipFile, tarfile.TarError, subprocess.SubprocessError) as e:
            self._set(id_, "error", 0, str(e))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def set_dir(self, path, move=False):
        """Point the library at another folder and remember it (config.json)."""
        from . import config
        path = os.path.abspath(os.path.expanduser(str(path).strip()))
        if not str(path).strip():
            raise ValueError("type a folder path")
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".lkplay-write-test")
            open(probe, "w").close()
            os.remove(probe)
        except OSError as e:
            raise ValueError(f"can't use that folder ({e.strerror or e})")
        old = self.root
        if os.path.realpath(path) != os.path.realpath(old):
            if any(j["state"] in ("downloading", "unpacking") for j in self.jobs.values()):
                raise ValueError("wait for the running downloads to finish first")
            if move:
                for fn in os.listdir(old):
                    if fn.endswith((".sf2", ".json")):
                        shutil.move(os.path.join(old, fn), os.path.join(path, fn))
            self.root = path
            self._sources.clear()
            self.errors.clear()
        if path == factory_dir():
            config.save(instrument_dir=None)
        else:
            config.save(instrument_dir=path)
        self.on_change()
        return path

    def remove(self, id_):
        if not re.fullmatch(r"[a-z0-9-]+", id_):
            raise ValueError("bad id")
        for ext in (".sf2", ".json"):
            try:
                os.remove(os.path.join(self.root, id_ + ext))
            except FileNotFoundError:
                pass
        self._sources.pop(os.path.join(self.root, id_ + ".sf2"), None)
        self.jobs.pop(id_, None)
        self.errors.pop(id_, None)
        self.on_change()
