"""Search the web for SoundFonts (Musical Artifacts + the Internet Archive).

Both sites have public JSON APIs. Results are plain dicts the GUI can list:
    dict(source, ref, name, desc, license, size_mb, page)
and `resolve()` turns a chosen result into direct download links.
"""
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = "Mozilla/5.0 (X11; Linux x86_64) lkplay/3 soundfont-search"
MA = "https://musical-artifacts.com"
IA = "https://archive.org"
ARCHIVE_EXT = (".sf2", ".zip", ".7z", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".rar")
USABLE_EXT = tuple(e for e in ARCHIVE_EXT if e != ".rar")


def _get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


# ------------------------------------------------------- Musical Artifacts
def _ma_search(q, limit):
    url = f"{MA}/artifacts.json?formats=sf2&q={urllib.parse.quote(q)}"
    data = _get_json(url)
    items = data if isinstance(data, list) else data.get("artifacts") or data.get("results") or []
    out = []
    for it in items:
        if not isinstance(it, dict) or "id" not in it:
            continue
        blob = json.dumps(it).lower()
        out.append(dict(
            source="musical-artifacts", ref=str(it["id"]),
            name=str(it.get("name") or it.get("title") or f"Artifact {it['id']}"),
            desc=re.sub(r"\s+", " ", str(it.get("description") or ""))[:220],
            license=str(it.get("license") or it.get("license_name") or "see the page"),
            size_mb=None, page=f"{MA}/artifacts/{it['id']}", _sf2="sf2" in blob or "soundfont" in blob))
    sure = [r for r in out if r["_sf2"]]
    out = sure or out
    for r in out:
        r.pop("_sf2", None)
    return out[:limit]


def _ma_resolve(ref):
    data = _get_json(f"{MA}/artifacts/{int(ref)}.json")
    urls, names = [], []
    for s in _strings(data):
        low = s.lower().split("?")[0]
        if low.endswith(USABLE_EXT) and ("/" in s):
            urls.append(s if s.startswith("http") else MA + (s if s.startswith("/") else "/" + s))
        elif low.endswith(USABLE_EXT):
            names.append(s)
    for n in names:
        urls.append(f"{MA}/artifacts/{int(ref)}/{urllib.parse.quote(n)}")
    return list(dict.fromkeys(urls))


# ------------------------------------------------------------ Internet Archive
def _ia_search(q, limit):
    query = f'({q}) AND (soundfont OR sf2 OR "sound font") AND mediatype:(data OR audio)'
    url = (f"{IA}/advancedsearch.php?q={urllib.parse.quote(query)}&fl%5B%5D=identifier&fl%5B%5D=title"
           f"&fl%5B%5D=description&fl%5B%5D=licenseurl&rows={limit}&output=json")
    docs = _get_json(url).get("response", {}).get("docs", [])
    out = []
    for d in docs:
        ident = d.get("identifier")
        if not ident:
            continue
        desc = d.get("description") or ""
        if isinstance(desc, list):
            desc = " ".join(map(str, desc))
        out.append(dict(source="archive", ref=ident, name=str(d.get("title") or ident),
                        desc=re.sub(r"<[^>]+>|\s+", " ", str(desc)).strip()[:220],
                        license=str(d.get("licenseurl") or "see the page"), size_mb=None,
                        page=f"{IA}/details/{urllib.parse.quote(ident)}"))
    return out


def archive_files(ident):
    """Downloadable SoundFont-ish files inside one archive.org item: [(name, size_mb, url)]."""
    meta = _get_json(f"{IA}/metadata/{urllib.parse.quote(ident)}")
    files = []
    for f in meta.get("files", []):
        name = f.get("name", "")
        if name.lower().endswith(USABLE_EXT) and f.get("source") != "derivative":
            size = int(f.get("size") or 0)
            files.append((name, round(size / 1048576, 1),
                          f"{IA}/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(name)}"))
    files.sort(key=lambda x: (not x[0].lower().endswith(".sf2"), x[0].lower()))
    return files


# --------------------------------------------------------------------- public
def search(q, limit=15):
    """-> dict(results=[...], errors=[...]). Never raises; each site fails on its own."""
    q = q.strip()
    if len(q) < 2:
        return dict(results=[], errors=[])
    jobs = (("Musical Artifacts", _ma_search), ("Internet Archive", _ia_search))
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [(n, ex.submit(fn, q, limit)) for n, fn in jobs]
        for name, fut in futs:
            try:
                results.extend(fut.result(timeout=25))
            except Exception as e:
                errors.append(f"{name}: {str(e)[:90]}")
    return dict(results=results, errors=errors)


def resolve(source, ref, pick=None):
    """Direct download links for one search result."""
    if source == "musical-artifacts":
        urls = _ma_resolve(ref)
    elif source == "archive":
        files = archive_files(ref)
        if pick:
            files = [f for f in files if f[0] == pick]
        urls = [f[2] for f in files[:1]]
    else:
        raise ValueError("unknown source")
    if not urls:
        raise ValueError("couldn't find a download link on that page; open it and use Add from a link")
    return urls
