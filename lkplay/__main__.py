import argparse
import sys
import threading
import time
import wave

import numpy as np

from . import alsa, config, drums
from .audio import AudioOut
from .app import App
from .inputs import Inputs
from .dsp import BLOCK, SR
from .presets import CATEGORIES, CATEGORY_LABELS, PRESETS
from .server import start_server
from .synth import KNOB_NAMES, Synth, to_int16


def cmd_list(_):
    print("Audio cards (use  --audio plughw:N,0  or  --audio default):")
    for idx, sid, name in alsa.list_audio_cards():
        print(f"  {idx}: {sid:16s} {name}")
    print("\nMIDI ports:")
    for hw, desc in alsa.list_midi_ports():
        print(f"  {hw:10s} {desc}")
    main, daw = alsa.find_launchkey()
    print(f"\nLaunchkey guess: main={main} daw={daw}")
    print("\nSounds (keys):")
    for cat in CATEGORIES:
        names = [p["name"] for p in PRESETS if p["cat"] == cat]
        print(f"  {CATEGORY_LABELS[cat]:6s} ({len(names)}): " + ", ".join(sorted(names)))
    print("\nDrum kits (pads): " + ", ".join(k.name for k in drums.get_kits()))
    from .library import Library
    got = Library(lambda k, **kw: None, lambda: None).installed()
    print("Downloaded instruments: " + (", ".join(m["name"] for m in got) or "none yet (python3 -m lkplay install generaluser-gs)"))


def cmd_install(args):
    from .library import Library, load_catalog
    lib = Library(lambda k, **kw: None, lambda: None)
    ids = [c["id"] for c in load_catalog()]
    what = args.what
    if what in ids:
        lib.install(what)
        id_ = what
    elif what.lower().startswith(("http://", "https://")):
        id_ = lib.import_url(what, args.name)
    else:
        id_ = lib.import_file(what, args.name)
    last = None
    while True:
        j = lib.jobs.get(id_) or {}
        line = f"{j.get('state', '')} {j.get('pct', 0)}% {j.get('msg', '')}"
        if line != last:
            print(line, flush=True)
            last = line
        if j.get("state") in ("done", "error"):
            break
        time.sleep(0.3)
    if j["state"] == "error":
        sys.exit(1)
    print(f"installed in {lib.root}. Start lkplay and look under Piano / Kits.")


def cmd_search(args):
    from . import websearch
    res = websearch.search(" ".join(args.query))
    for r in res["results"]:
        print(f"[{r['source']}] {r['name']}  ({r['license']})\n    {r['page']}\n    {r['desc'][:100]}")
    for e in res["errors"]:
        print("search problem:", e)
    if not res["results"] and not res["errors"]:
        print("no results")


def cmd_check_links(_):
    import urllib.request
    from .library import UA, load_catalog
    for c in load_catalog():
        for url in c.get("urls", []):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    size = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length", "?")
                    print(f"OK    {c['id']:18s} {size:>11s} bytes  {url}")
            except Exception as e:
                print(f"FAIL  {c['id']:18s} {str(e)[:60]:60s} {url}")


def _open_midi(name, out=False):
    return alsa.RawMidi(name, inp=True, out=out)


def _reader(port, src, ctl, stop, show=False):
    parser = alsa.MidiParser()
    while not stop.is_set():
        chunk = port.read()
        if not chunk:
            time.sleep(0.0005)
            continue
        for msg in parser.feed(chunk):
            if show:
                print(f"[{src:4s}] " + " ".join(f"{b:02X}" for b in msg), flush=True)
            ctl.handle(msg, src)


def cmd_monitor(args):
    """Print every MIDI message so we can confirm the Launchkey's mapping."""
    main, daw = args.midi or alsa.find_launchkey()[0], args.daw_midi or alsa.find_launchkey()[1]
    if not main:
        sys.exit("No Launchkey found. Run `python -m lkplay list` and pass --midi hw:X,0,0")

    class Dummy:
        def handle(self, *_):
            pass
    stop = threading.Event()
    ports = [(_open_midi(main, out=bool(daw is None)), "main")]
    daw_out = None
    if daw:
        daw_out = _open_midi(daw, out=True)
        daw_out.write(bytes([0x9F, 0x0C, 0x7F]))
        ports.append((daw_out, "daw"))
    print(f"Monitoring {main}" + (f" + {daw}" if daw else "") + "  (Ctrl-C to quit)")
    for p, s in ports:
        threading.Thread(target=_reader, args=(p, s, Dummy(), stop, True), daemon=True).start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if daw_out:
            daw_out.write(bytes([0x9F, 0x0C, 0x00]))


def cmd_run(args):
    app = App()
    synth = app.synth
    synth.set_program(args.preset)
    cfg = config.load()
    channels = args.channels or int(cfg.get("audio_channels") or 2)
    click_dev = args.click_audio or cfg.get("click_dev")
    try:
        try:
            pcm = AudioOut(args.audio, args.latency, channels, click_dev, app.bus.emit)
        except alsa.AlsaError as e:
            if channels == 2:
                raise
            print(f"({channels}-channel audio failed: {e}; using 2)")
            pcm = AudioOut(args.audio, args.latency, 2, click_dev, app.bus.emit)
    except alsa.AlsaError as e:
        sys.exit(f"{e}\nTry `python -m lkplay list` and pick a card, e.g. --audio plughw:2,0")
    app.audio_out = pcm
    app.info.update(audio=args.audio)
    if not args.no_midi:
        app.inputs = Inputs(app, override=(args.midi, args.daw_midi))
        app.inputs.scan_once()                       # first look now, so the summary below is right
    ctl = app.launchkey

    # terminal feedback
    def printer():
        q = app.bus.subscribe()
        while True:
            kind, p = q.get()
            if kind == "sound":
                print(f"\u266a {p['name']}", flush=True)
            elif kind == "kit":
                print(f"\U0001F941 {p['name']}", flush=True)
    threading.Thread(target=printer, daemon=True).start()

    ctl.light_pads()
    if app.inputs:
        app.inputs.start()                           # keeps watching for keyboards plugged in later
    app.sync.start()                                 # clock out / follow for the looper (its own thread, never the audio loop)

    url = f"http://127.0.0.1:{args.port}"
    try:
        start_server(app, args.port)
    except OSError as e:
        sys.exit(f"Can't start the GUI on port {args.port}: {e}. Try --port 8766")
    print(f"Audio: {args.audio} @ {SR} Hz, block {BLOCK}, latency ~{args.latency} ms")
    devs = app.inputs.snapshot() if app.inputs else []
    print("MIDI : " + (", ".join(f"{d['id']} ({d['role']})" for d in devs)
                       if devs else "none yet (GUI + computer keyboard; keyboards plugged in later are picked up)"))
    print(f"GUI  : {url}")
    print("Pads play drums. Knobs: " + ", ".join(f"{i + 1}={n}" for i, n in enumerate(KNOB_NAMES)))
    if not args.no_browser:
        import webbrowser
        webbrowser.open(url)
    def _watch_underruns():                 # reports to the log, never from the audio thread
        seen = 0
        while True:
            time.sleep(2.0)
            n = pcm.underruns
            if n != seen:
                print(f"audio underruns: {n} (+{n - seen}) - the sound device ran dry; try --latency 80", flush=True)
                seen = n
    threading.Thread(target=_watch_underruns, daemon=True).start()
    paced = args.audio == "null"
    t_next = time.perf_counter()
    try:
        while True:
            pcm.write(synth.render(BLOCK), app.clock.process(BLOCK), app.clock.route)
            if paced:                       # the null device doesn't block: pace by hand
                t_next += BLOCK / SR
                time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        app.lesson.stop()
        app.sync.stop()
        if app.inputs:
            app.inputs.stop()
        ctl.stop()
        pcm.close()
        print(f"\nbye (underruns: {pcm.underruns})")


def cmd_render(args):
    """Offline render: play a chord on a preset (or all) into a WAV file."""
    notes = [int(x) for x in args.notes.split(",")]
    progs = range(len(PRESETS)) if args.preset < 0 else [args.preset]
    audio = []
    for i in progs:
        s = Synth()
        s.set_program(i)
        for n in notes:
            s.note_on(n, 100)
        hold = int(args.hold * SR / BLOCK)
        tail = int(args.tail * SR / BLOCK)
        for b in range(hold + tail):
            if b == hold:
                for n in notes:
                    s.note_off(n)
            audio.append(s.render(BLOCK))
    pcm = to_int16(np.concatenate(audio))
    with wave.open(args.out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"wrote {args.out}")


def cmd_beat(args):
    """Offline demo: a 4-bar groove on every drum kit (no hardware needed)."""
    step = int(SR * 60 / args.bpm / 4)               # samples per 16th note
    kick, snare, clap, rim, chat, ohat, kick2, sub = 8, 9, 10, 11, 12, 13, 14, 15
    tom_hi, tom_mid, tom_lo, crash = 2, 3, 4, 0
    audio = []
    for kit in range(len(drums.get_kits())):
        s = Synth()
        s.set_kit(kit)
        s.set_program(next(i for i, p in enumerate(PRESETS) if p["name"] == "Finger Bass"))
        events = {}
        def at(t, *ev):
            events.setdefault(int(t // BLOCK), []).append(ev)
        for bar in range(4):
            b0 = bar * 16 * step
            for k in range(16):
                t = b0 + k * step
                if k in (0, 7, 10) or (bar == 3 and k == 14):
                    at(t, "drum", kick if k != 10 else kick2, 115)
                if k in (4, 12):
                    at(t, "drum", snare, 112)
                if k == 12:
                    at(t, "drum", clap, 90)
                if k % 2 == 0:
                    at(t, "drum", chat, 100 if k % 4 == 0 else 70)
                if k == 15 and bar % 2 == 1:
                    at(t, "drum", ohat, 95)
                if bar == 3 and k in (12, 13, 14, 15):
                    at(t, "drum", (tom_hi, tom_mid, tom_lo, tom_lo)[k - 12], 105)
            if bar == 0:
                at(b0, "drum", crash, 100)
            if bar == 2:
                at(b0, "drum", sub, 110)
            for k, note, dur in ((0, 28, 6), (7, 28, 2), (10, 31, 5)):
                at(b0 + k * step, "on", note, 105)
                at(b0 + (k + dur) * step, "off", note)
        total = 4 * 16 * step + int(1.6 * SR)
        for b in range(total // BLOCK):
            for ev in events.get(b, []):
                if ev[0] == "drum":
                    s.drum_hit(ev[1], ev[2])
                elif ev[0] == "on":
                    s.note_on(ev[1], ev[2])
                else:
                    s.note_off(ev[1])
            audio.append(s.render(BLOCK))
    pcm = to_int16(np.concatenate(audio))
    with wave.open(args.out, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"wrote {args.out} ({len(pcm) / SR:.0f}s: " + ", ".join(k.name for k in drums.get_kits()) + ")")


def main():
    ap = argparse.ArgumentParser(prog="lkplay", description="Launchkey instrument for Linux")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show audio cards, MIDI ports, presets").set_defaults(fn=cmd_list)

    r = sub.add_parser("run", help="play!")
    r.add_argument("--audio", default="default", help="ALSA device (default: default)")
    r.add_argument("--midi", help="Launchkey main MIDI port, e.g. hw:2,0,0")
    r.add_argument("--daw-midi", help="Launchkey DAW port, e.g. hw:2,0,1 (pad lights)")
    r.add_argument("--channels", type=int, choices=(2, 4), help="open the audio device with 4 channels (click on outs 3-4)")
    r.add_argument("--click-audio", help="separate ALSA device for the metronome click, e.g. plughw:0,0")
    r.add_argument("--latency", type=float, default=30, help="audio latency in ms")
    r.add_argument("--preset", type=int, default=0, help="starting sound id")
    r.add_argument("--port", type=int, default=8765, help="GUI port")
    r.add_argument("--no-browser", action="store_true", help="don't auto-open the GUI")
    r.add_argument("--no-midi", action="store_true", help="GUI/computer keyboard only")
    r.set_defaults(fn=cmd_run)

    m = sub.add_parser("monitor", help="print raw MIDI from the Launchkey")
    m.add_argument("--midi")
    m.add_argument("--daw-midi")
    m.set_defaults(fn=cmd_monitor)

    o = sub.add_parser("render", help="render a chord to WAV (no hardware needed)")
    o.add_argument("out")
    o.add_argument("--preset", type=int, default=-1, help="-1 = all presets in a row")
    o.add_argument("--notes", default="48,55,60,64,67")
    o.add_argument("--hold", type=float, default=1.6)
    o.add_argument("--tail", type=float, default=1.4)
    o.set_defaults(fn=cmd_render)

    ins = sub.add_parser("install", help="download an instrument: a store id, a link, or a file on disk")
    ins.add_argument("what", help="e.g. generaluser-gs, https://…/x.sf2, ~/Downloads/x.sf2")
    ins.add_argument("--name")
    ins.set_defaults(fn=cmd_install)
    se = sub.add_parser("search", help="search the web for SoundFonts (same as the store's web search)")
    se.add_argument("query", nargs="+")
    se.set_defaults(fn=cmd_search)
    sub.add_parser("check-links", help="test every store download link from this computer").set_defaults(fn=cmd_check_links)

    bt = sub.add_parser("beat", help="render a demo groove on every drum kit to WAV")
    bt.add_argument("out")
    bt.add_argument("--bpm", type=float, default=92)
    bt.set_defaults(fn=cmd_beat)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
