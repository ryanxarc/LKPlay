"""Glue: one App object owns synth + controller + event bus; the web server
and the MIDI threads both talk to it."""
import queue
import threading
import time

from . import drums
from .clock import Clock
from .controls import ControlMap, default_path
from . import chords
from .launchkey import Launchkey
from .lesson import Lesson
from . import websearch
from .library import Library
from .presets import ALL_CATEGORIES, CATEGORY_LABELS
from .sync import Sync
from .synth import Synth, patch_vis


class Bus:
    """Fan-out of (kind, payload) events to any number of SSE listeners."""

    def __init__(self):
        self._subs = []
        self._lock = threading.Lock()

    def subscribe(self):
        q = queue.SimpleQueue()
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def emit(self, kind, **payload):
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            q.put((kind, payload))


class App:
    def __init__(self, controls_path="default", daw_out=None, lib_dir=None):
        self.bus = Bus()
        self.synth = Synth()
        self.synth.on_change = self._synth_event
        path = default_path() if controls_path == "default" else controls_path
        self.controls = ControlMap(path)
        self.launchkey = Launchkey(self.synth, daw_out, self.controls, self.bus.emit)
        self.clock = Clock(self.bus.emit)
        self.launchkey.clock = self.clock
        self.audio_out = None                          # AudioOut; created by `lkplay run`
        self.info = dict(launchkey=False, audio="", midi="")
        self.inputs = None                             # the MIDI input manager; started by `lkplay run`
        self.sync = Sync(self)                         # clock sync with the looper; its thread is started by `lkplay run`
        self.lesson = Lesson(self)                     # falling-notes lessons driven by the clock
        self.held = set()                              # keys a person is holding right now (not the lesson's backing notes)
        self._held_lock = threading.Lock()
        self.synth.tap = self._tap
        self.synth.tap_off = self._tap_off
        self.library = Library(self.bus.emit, self._library_changed, root=lib_dir)
        sounds, kits = self.library.build()          # audio isn't running yet, so apply directly
        self.synth.apply_library(sounds, kits)
        self._warm(sounds, kits)

    def _tap(self, note, vel, t):
        with self._held_lock:
            self.held.add(note)
        self._playing()
        self.lesson._on_tap(note, vel, t)

    def _tap_off(self, note):
        with self._held_lock:
            self.held.discard(note)
        self._playing()

    def _playing(self):
        with self._held_lock:
            ns = sorted(self.held)
        self.bus.emit("playing", notes=ns, name=chords.name(ns))

    def _synth_event(self, kind, payload):
        self.bus.emit(kind, **payload)
        if kind == "kit":                              # recolour the pad LEDs for this kit's layout
            threading.Thread(target=self.launchkey.light_pads, daemon=True).start()

    def _library_changed(self):
        sounds, kits = self.library.build()
        self.synth.set_library(sounds, kits)
        self._warm(sounds, kits)

    def _warm(self, sounds, kits):
        """Load sampled instruments in the background so the first note is instant."""
        def run():
            for item in [p["inst"] for p in sounds if "inst" in p] + list(kits):
                try:
                    item.get()
                except Exception:
                    pass
                time.sleep(0.02)
        if sounds or kits:
            threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------- snapshot
    def state(self):
        s = self.synth
        sounds, used = s.sounds, set()
        for p in sounds:
            used.add(p["cat"])
        return dict(
            sounds=[dict(id=i, name=sounds[i]["name"], cat=sounds[i]["cat"],
                         desc=sounds[i]["desc"], tags=sounds[i]["tags"], vis=patch_vis(sounds[i])) for i in s.order],
            cats=[dict(id=c, label=CATEGORY_LABELS[c]) for c in ALL_CATEGORIES if c in used],
            kits=[dict(id=i, name=k.name, desc=k.desc, names=list(k.names), kinds=list(k.kinds),
                       has=list(k.has), sampled=not hasattr(k, "samples"))
                  for i, k in enumerate(list(s.kits))],
            store=self.library.snapshot(),
            sound=s.program, kit=s.kit,
            knobs=s.knob_state(),
            pads=[dict(name=n, kind=k) for n, k in zip(drums.PAD_NAMES, drums.PAD_KIND)],
            controls=self.controls.snapshot(), learning=self.controls.learning,
            status=self.info,
            inputs=self.inputs.snapshot() if self.inputs else [],
            clock=self.clock.snapshot(),
            sync=self.sync.snapshot(),
            lesson=self.lesson.snapshot(with_song=True),
            audio=self.audio_out.snapshot() if self.audio_out else None,
        )

    # ---------------------------------------------------------------- calls
    def call(self, name, d):
        """Handle one API call from the GUI. Returns a JSON-able dict."""
        s = self.synth
        if name == "sound":
            s.set_program(int(d["id"]))
        elif name == "step":
            s.step_sound(1 if int(d["delta"]) >= 0 else -1)
        elif name == "cat":
            s.step_category(1 if int(d["delta"]) >= 0 else -1)
        elif name == "kit":
            s.set_kit(int(d["id"]))
        elif name == "knob":
            s.knob(int(d["i"]), float(d["v"]))
        elif name == "note":
            n = max(0, min(127, int(d["n"])))
            if d.get("on"):
                s.note_on(n, max(1, min(127, int(d.get("v", 100)))))
            else:
                s.note_off(n)
        elif name == "pad":
            s.drum_hit(int(d["i"]), max(1, min(127, int(d.get("v", 100)))))
        elif name == "learn":
            self.controls.start_learn(d["action"])
            self.bus.emit("controls", controls=self.controls.snapshot(), learning=self.controls.learning)
        elif name == "learn_cancel":
            self.controls.cancel_learn()
            self.bus.emit("controls", controls=self.controls.snapshot(), learning=None)
        elif name == "unbind":
            self.controls.clear(d["action"])
            self.bus.emit("controls", controls=self.controls.snapshot(), learning=self.controls.learning)
        elif name == "panic":
            s.all_off()
            with self._held_lock:
                self.held.clear()
            self._playing()
        elif name == "tempo":
            if self.lesson.active:
                raise ValueError("A lesson is running: change its speed instead")
            if "delta" in d:
                self.clock.nudge(int(d["delta"]))
            else:
                self.clock.set(bpm=float(d["bpm"]))
        elif name == "metro":
            if self.lesson.active:
                self.lesson.stop()
                return {"ok": True}
            (self.clock.start if d.get("on", not self.clock.running) else self.clock.stop)()
        elif name == "tap":
            self.clock.tap(time.monotonic())
        elif name == "clock_set":
            self.clock.set(**{k: d[k] for k in ("beats", "volume", "sound", "accent", "route") if k in d})
        elif name == "audio":
            if not self.audio_out:
                raise ValueError("audio isn't running")
            self.audio_out.request(channels=d.get("channels"), click_dev=d.get("click_dev", "keep"))
        elif name == "midi_role":
            if not self.inputs:
                raise ValueError("MIDI input isn't running")
            self.inputs.set_role(str(d["id"]), str(d["role"]))
        elif name == "sync_set":
            self.sync.set(mode=d.get("mode"), device=d.get("device"), offset_ms=d.get("offset_ms"))
        elif name == "lesson_set":
            self.lesson.set(speed=d.get("speed"), mode=d.get("mode"), countin=d.get("countin"), click=d.get("click"),
                            loop=d["loop"] if "loop" in d else "keep", roles=d.get("roles"), transpose=d.get("transpose"))
        elif name == "lesson_fit":
            self.lesson.fit()
        elif name == "lesson_start":
            self.lesson.start(begin=d.get("begin"))
        elif name == "lesson_stop":
            self.lesson.stop()
        elif name == "lesson_pause":
            self.lesson.pause(bool(d.get("on", True)))
        elif name == "lesson_seek":
            self.lesson.seek(float(d["beat"]))
        elif name == "lesson_open":
            self.lesson.open(str(d["name"]))
        elif name == "lesson_delete":
            self.lesson.delete(str(d["name"]))
        elif name == "sync_downbeat":
            self.sync.set_downbeat()
        elif name == "midi_name":
            if not self.inputs:
                raise ValueError("MIDI input isn't running")
            self.inputs.set_name(str(d["id"]), str(d.get("name", "")))
        elif name == "midi_rescan":
            if self.inputs:
                self.inputs.scan_once()
        elif name == "install":
            self.library.install(str(d["id"]))
        elif name == "remove":
            self.library.remove(str(d["id"]))
        elif name == "import_path":
            self.library.import_file(str(d["path"]), d.get("name"), d.get("kind"))
        elif name == "import_url":
            self.library.import_url(str(d["url"]), d.get("name"), d.get("kind"))
        elif name == "websearch":
            return dict(ok=True, **websearch.search(str(d.get("q", ""))))
        elif name == "web_files":
            files = websearch.archive_files(str(d["ref"]))
            return dict(ok=True, files=[dict(name=n, size_mb=m) for n, m, _ in files])
        elif name == "web_install":
            src, ref = str(d["source"]), str(d["ref"])
            pick = d.get("pick")
            self.library.import_url("", d.get("name") or ref, d.get("kind"),
                                    extra=dict(license=d.get("license"), page=d.get("page"), desc=d.get("desc", "")[:160]),
                                    resolve=lambda: websearch.resolve(src, ref, pick))
        elif name == "set_dir":
            return dict(ok=True, dir=self.library.set_dir(str(d["path"]), bool(d.get("move"))))
        else:
            raise KeyError(name)
        return {"ok": True}
