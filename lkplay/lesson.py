"""Lessons: a MIDI file as falling notes, driven by lkplay's clock.

The clock is the single source of time. While a lesson runs lkplay is the clock boss (Sync.force_boss), the
clock's position IS the song position (1 beat = 24 ticks), speed is just the clock's BPM, and the click and the
backing notes you asked lkplay to play come out of the same clock, so everything stays together.

Per track you choose a role: "play" (you play it: it falls toward the keys and is judged), "hear" (lkplay plays it
for you, e.g. the left hand), or "off". Two ways to practise:
  - play along: time runs, notes you miss turn red, and a readout tells you whether you rush or drag.
  - wait for me: time freezes at each note (or chord) until you play it.

Everything here runs off the audio thread: `step()` is called every 2 ms by a small thread and reads the clock.
"""
import bisect
import collections
import os
import threading
import time

from . import chords, config, smf
from .clock import PPQN

SPEED_MIN, SPEED_MAX = 0.25, 1.5
HIT_SECONDS = 0.30                  # a note counts as played if you are within this of its time...
HIT_BEATS = 0.5                     # ...or within half a beat, whichever is smaller
EARLY_BEATS = 0.25                  # wait mode: a chord you play this early counts, and time never has to stop
CHORD = 0.03                        # notes starting within this many beats of each other are one chord
RECENT = 8                          # the rushing / dragging readout looks at your last few notes
STEP = 0.002
ANCHOR_EVERY = 1.0
STATS_EVERY = 0.25
KEY_LOW, KEY_HIGH = 48, 84          # a Launchkey 37 at its default octave: C3 to C6
TRANSPOSE_MAX = 36
ROLES = ("play", "hear", "off")
MODES = ("play", "wait")


def lessons_dir():
    return os.path.join(os.path.dirname(config.path()), "lessons")


def _safe(name):
    name = "".join(c for c in os.path.basename(str(name)) if c.isalnum() or c in " ._-()") .strip(" .")
    return name or "lesson"


class Stats:
    def __init__(self):
        self.hits = self.misses = self.extras = 0
        self.recent = collections.deque(maxlen=RECENT)

    def hit(self, ms):
        self.hits += 1
        if ms is not None:
            self.recent.append(ms)

    def summary(self):
        r = list(self.recent)
        mean = sum(r) / len(r) if r else None
        sd = (sum((x - mean) ** 2 for x in r) / len(r)) ** 0.5 if r else None
        done = self.hits + self.misses
        return dict(hits=self.hits, misses=self.misses, extras=self.extras,
                    accuracy=round(100.0 * self.hits / done) if done else None,
                    mean_ms=round(mean) if mean is not None else None, spread_ms=round(sd) if sd is not None else None,
                    recent=[round(x) for x in r])


class Lesson:
    def __init__(self, app, now=time.monotonic):
        self.app = app
        self._now = now
        self._lock = threading.RLock()
        self.song = None
        self.name = ""
        self._base = []                   # the notes as written in the file
        self._all = []                    # id -> (start, dur, pitch, vel, track), after transposing
        self.transpose = 0
        self.roles = {}
        c = config.load().get("lesson") or {}
        self.speed = self._clamp_speed(c.get("speed", 1.0))
        self.mode = c.get("mode") if c.get("mode") in MODES else "play"
        self.countin = bool(c.get("countin", True))
        self.click = bool(c.get("click", True))
        self.loop = None                  # (a, b) in beats
        self.state = "idle"               # idle | playing | waiting | paused | done
        self.stats, self.last = Stats(), None
        self._res = {}                    # note id -> "hit" | "miss"
        self._play, self._hear = [], []   # ids, sorted by start
        self._hear_ev = []                # (time, 0 off / 1 on, pitch, vel) sorted
        self._cur = 0                     # next hear event
        self._mp = 0                      # next play note to check for a miss
        self._wg = 0                      # wait mode: the group being waited for
        self._groups = []                 # [(start, [ids])]
        self._pressed = set()
        self._sounding = set()
        self._saved = None
        self._begin = 0.0
        self._last_pos = 0.0
        self._last_anchor = 0.0
        self._last_stats = 0.0
        self._stats_dirty = False
        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _clamp_speed(v):
        return max(SPEED_MIN, min(SPEED_MAX, float(v)))

    @property
    def active(self):
        return self.state in ("playing", "waiting", "paused")

    @property
    def clock(self):
        return self.app.clock

    def _latency(self):
        a = getattr(self.app, "audio_out", None)
        return float(getattr(a, "latency_ms", 0) or 0) / 1000.0

    def _bps(self):
        """Song beats per second at the current speed."""
        return self.clock.bpm * (1.0 + self.clock.trim) / 60.0

    def _apply_bpm(self):
        self.clock.bpm = max(5.0, min(600.0, self.song.bpm * self.speed))

    def _pos(self):
        return self.clock._ticks / PPQN

    def _heard(self):
        return self._pos() - self._latency() * self._bps()

    # --------------------------------------------------------------- songs
    def list(self):
        try:
            return sorted(f[:-4] for f in os.listdir(lessons_dir()) if f.lower().endswith(".mid"))
        except OSError:
            return []

    def load_bytes(self, data, name, keep=True):
        song = smf.parse(data)
        if str(name).lower().endswith((".mid", ".midi")):
            name = str(name).rsplit(".", 1)[0]
        if keep:
            try:
                os.makedirs(lessons_dir(), exist_ok=True)
                with open(os.path.join(lessons_dir(), _safe(name) + ".mid"), "wb") as f:
                    f.write(bytes(data))
            except OSError:
                pass
        self._set_song(song, _safe(name))

    def open(self, name):
        try:
            with open(os.path.join(lessons_dir(), _safe(name) + ".mid"), "rb") as f:
                data = f.read()
        except OSError:
            raise ValueError(f"no saved lesson called {name!r}")
        self.load_bytes(data, name, keep=False)

    def delete(self, name):
        try:
            os.remove(os.path.join(lessons_dir(), _safe(name) + ".mid"))
        except OSError:
            pass
        self.app.bus.emit("lesson", **self.snapshot())

    def _set_song(self, song, name):
        with self._lock:
            self.stop()
            self.song, self.name = song, name
            flat = []
            for t in song.tracks:
                for s, d, p, v, ch in t.notes:
                    flat.append((s, d, p, v, t.index))
            self._base = flat
            self.transpose = 0
            self._apply_transpose()
            first = next((t for t in song.tracks if not t.is_drums), None)
            self.roles = {t.index: ("play" if t is first else ("off" if t.is_drums else "hear")) for t in song.tracks}
            self.loop = None
            self.state = "idle"
            self._rebuild()
            self.stats, self.last, self._res = Stats(), None, {}
        self.app.bus.emit("lessonsong", song=self.song_payload())
        self.app.bus.emit("lesson", **self.snapshot())

    def song_payload(self):
        if not self.song:
            return None
        melodic = [(t.index, t.name, sum(n[2] for n in t.notes) / len(t.notes)) for t in self.song.tracks if not t.is_drums]
        hand_of = chords.hands(melodic) if melodic else {}
        return dict(name=self.name, info=self.song.info(), notes=[[round(s, 4), round(d, 4), p, t] for s, d, p, v, t in self._all],
                    chords=chords.blocks(self._all, hand_of))

    def _apply_transpose(self):
        t = self.transpose
        self._all = [(s, d, max(0, min(127, p + t)), v, tr) for s, d, p, v, tr in self._base]

    def _reach(self, shift=None):
        """How many of the notes you play fall outside the keyboard, with the song moved by `shift` semitones."""
        t = self.transpose if shift is None else shift
        ps = [self._base[i][2] + t for i, n in enumerate(self._base) if self.roles.get(n[4]) == "play"]
        return sum(p < KEY_LOW for p in ps), sum(p > KEY_HIGH for p in ps)

    def fit_shift(self):
        """The whole-octave shift that puts the most of the part you play inside the keyboard (smallest move wins)."""
        best = None
        for sh in range(-TRANSPOSE_MAX, TRANSPOSE_MAX + 1, 12):
            lo, hi = self._reach(sh)
            key = (lo + hi, abs(sh))
            if best is None or key < best[0]:
                best = (key, sh)
        return best[1] if best else 0

    def _rebuild(self):
        self._play = sorted((i for i, n in enumerate(self._all) if self.roles.get(n[4]) == "play"), key=lambda i: self._all[i][0])
        self._hear = [i for i, n in enumerate(self._all) if self.roles.get(n[4]) == "hear"]
        ev = []
        for i in self._hear:
            s, d, p, v, _ = self._all[i]
            ev.append((s, 1, p, v))
            ev.append((s + d, 0, p, 0))
        self._hear_ev = sorted(ev, key=lambda e: (e[0], e[1]))             # at the same instant: off before on
        self._groups = []
        for i in self._play:
            s = self._all[i][0]
            if self._groups and s - self._groups[-1][0] <= CHORD:
                self._groups[-1][1].append(i)
            else:
                self._groups.append((s, [i]))

    # ------------------------------------------------------------ settings
    def set(self, speed=None, mode=None, countin=None, click=None, loop="keep", roles=None, transpose=None):
        moved = False
        with self._lock:
            if speed is not None:
                self.speed = self._clamp_speed(speed)
                if self.active and self.song:
                    self._apply_bpm()
            if mode is not None:
                if mode not in MODES:
                    raise ValueError(f"unknown lesson mode {mode!r}")
                self.mode = mode
                if self.state == "waiting" and mode != "wait":
                    self.clock.hold = False
                    self.state = "playing"
            if countin is not None:
                self.countin = bool(countin)
            if click is not None:
                self.click = bool(click)
                if self.active:
                    self.clock.mute = not self.click
            if loop != "keep":
                if loop in (None, []):
                    self.loop = None
                else:
                    a, b = float(loop[0]), float(loop[1])
                    if b - a < 0.5:
                        raise ValueError("the loop needs to be at least half a beat long")
                    self.loop = (max(0.0, a), b)
            if transpose is not None:
                if not self.song:
                    raise ValueError("load a MIDI file first")
                t = int(transpose)
                if abs(t) > TRANSPOSE_MAX:
                    raise ValueError(f"transpose is limited to +-{TRANSPOSE_MAX} semitones")
                if t != self.transpose:
                    self.transpose = t
                    self._apply_transpose()
                    moved = True
            if roles is not None:
                if not self.song:
                    raise ValueError("load a MIDI file first")
                for k, v in roles.items():
                    if int(k) in self.roles:
                        if v not in ROLES:
                            raise ValueError(f"unknown role {v!r}")
                        self.roles[int(k)] = v
                moved = True
            if moved:
                self._rebuild()
                self._res = {}
                if self.active:
                    self._release_all()
                    self._reposition(self._pos())
            try:
                config.save(lesson=dict(speed=self.speed, mode=self.mode, countin=self.countin, click=self.click))
            except OSError:
                pass
        if moved:
            self.app.bus.emit("lessonsong", song=self.song_payload())
        self.app.bus.emit("lesson", **self.snapshot())
        self._anchor_now()

    def fit(self):
        """Move the song by whole octaves so the part you play fits your keyboard."""
        if not self.song:
            raise ValueError("load a MIDI file first")
        self.set(transpose=self.fit_shift())

    # ---------------------------------------------------------- transport
    def start(self, begin=None):
        with self._lock:
            if not self.song:
                raise ValueError("load a MIDI file first")
            if not any(r in ("play", "hear") for r in self.roles.values()):
                raise ValueError("every track is off: pick one to play or hear")
            clk = self.clock
            if not self.active:
                self._saved = dict(bpm=clk.bpm, beats=clk.beats, mute=clk.mute)
            else:
                clk.stop()
                self._release_all()
            self.app.sync.force_boss(True)
            self._apply_bpm()
            clk.beats = max(1, min(12, int(round(self.song.bar_beats))))
            clk.mute = not self.click
            if begin is None:
                begin = self.loop[0] if self.loop else 0.0
            self._begin = max(0.0, float(begin))
            lead_in = self.song.bar_beats if self.countin else 0.0
            self.stats, self.last, self._res = Stats(), None, {}
            self._stats_dirty = True
            self.state = "playing"
            self._reposition(self._begin, restart=True)
            clk.start(at=(self._begin - lead_in) * PPQN)
            self._last_pos = self._pos()
            self._stop.clear()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
        self.app.bus.emit("lesson", **self.snapshot())
        self._anchor_now()

    def stop(self):
        with self._lock:
            if not self.active and self.state != "done":
                return
            was = self.active
            self._stop.set()
            self._release_all()
            clk = self.clock
            if was:
                clk.stop()                         # while still the boss, so Sync does not take it for a hand stop while following
                clk.hold = False
                if self._saved:
                    clk.bpm, clk.beats, clk.mute = self._saved["bpm"], self._saved["beats"], self._saved["mute"]
                self.app.sync.force_boss(False)
            if self.state != "done":
                self.state = "idle"
        self.app.bus.emit("lesson", **self.snapshot())
        self._anchor_now()

    def pause(self, on=True):
        with self._lock:
            if not self.active:
                return
            if on and self.state != "paused":
                self._paused_from = self.state
                self.state = "paused"
                self.clock.hold = True
                self._release_all()
            elif not on and self.state == "paused":
                self.state = "playing"
                self.clock.hold = False
                self._reposition(self._pos())
        self.app.bus.emit("lesson", **self.snapshot())
        self._anchor_now()

    def seek(self, beat):
        with self._lock:
            if not self.active:
                self._begin = max(0.0, float(beat))
                idle = True
            else:
                idle = False
        if idle:
            self.app.bus.emit("lesson", **self.snapshot())
            self._anchor_now()
            return
        with self._lock:
            if not self.active:
                return
            self._release_all()
            self._reposition(float(beat), restart=True)
            self.clock.seek(float(beat) * PPQN)
            self._last_pos = float(beat)
        self.app.bus.emit("lessonreset", frm=float(beat))
        self._anchor_now(pos=float(beat))

    def _reposition(self, beat, restart=False):
        """Point every cursor at `beat` and forget results from there on."""
        self._cur = bisect.bisect_left(self._hear_ev, (beat - 1e-6, -1, -1, -1))
        starts = [self._all[i][0] for i in self._play]
        self._mp = bisect.bisect_left(starts, beat - 1e-6)
        self._wg = bisect.bisect_left([g[0] for g in self._groups], beat - 1e-6)
        self._pressed = set()
        for i in list(self._res):
            if self._all[i][0] >= beat - 1e-6:
                del self._res[i]
        if self.clock.hold and self.state == "waiting":
            self.clock.hold = False
            self.state = "playing"

    def _release_all(self):
        for p in list(self._sounding):
            self.app.synth.note_off(p, tap=False)
        self._sounding.clear()

    # ------------------------------------------------------------ the loop
    def _run(self):
        while not self._stop.wait(STEP):
            try:
                self.step()
            except Exception as e:               # a lesson bug must never kill the audio or the app
                self.app.bus.emit("error", msg=f"Lesson stopped: {e}")
                self.stop()
                return

    def step(self):
        with self._lock:
            if not self.active:
                return
            clk = self.clock
            if not clk.running:                    # someone stopped the clock by hand
                self.stop()
                return
            pos = self._pos()
            now = self._now()
            if self.state != "paused":
                self._play_backing(pos)
            if self.loop and self.state != "paused" and pos >= self.loop[1]:
                self._wrap(pos)
                return
            if self.state != "paused":
                heard = pos - self._latency() * self._bps()
                if self.mode == "wait":
                    self._wait_step(pos)
                else:
                    self._miss_step(heard)
                end = max((n[0] + n[1] for n in self._all), default=0.0) + 1.0
                if not self.loop and pos >= end:
                    if self.stats.hits + self.stats.misses:
                        self.last = self.stats.summary()          # keep the final numbers on screen: do not zero them
                    self.stop()
                    self.state = "done"
                    self.app.bus.emit("lesson", **self.snapshot())
                    self._anchor_now()
                    return
            self._last_pos = pos
            if now - self._last_anchor >= ANCHOR_EVERY:
                self._anchor_now()
            if self._stats_dirty and now - self._last_stats >= STATS_EVERY:
                self._emit_stats(now)

    def _play_backing(self, pos):
        ev, n, syn = self._hear_ev, len(self._hear_ev), self.app.synth
        while self._cur < n and ev[self._cur][0] <= pos:
            _, kind, p, v = ev[self._cur]
            self._cur += 1
            if kind:
                syn.note_on(p, v, tap=False)
                self._sounding.add(p)
            else:
                syn.note_off(p, tap=False)
                self._sounding.discard(p)

    def _wrap(self, pos):
        a, b = self.loop
        self._finish_pass()
        self._release_all()
        new = a + (pos - b)
        self._reposition(a)
        self.clock.seek(new * PPQN)
        self._last_pos = new
        self.app.bus.emit("lessonreset", frm=a)
        self._emit_stats(self._now())
        self._anchor_now(pos=new)

    def _finish_pass(self):
        if self.stats.hits + self.stats.misses:
            self.last = self.stats.summary()
        self.stats = Stats()
        self._stats_dirty = True

    # ---------------------------------------------------- judging: play along
    def _miss_step(self, heard):
        win = self._window()
        while self._mp < len(self._play):
            i = self._play[self._mp]
            if self._all[i][0] + win >= heard:
                break
            self._mp += 1
            if i not in self._res:
                self._res[i] = "miss"
                self.stats.misses += 1
                self._stats_dirty = True
                self.app.bus.emit("lessonmiss", i=i)

    def _window(self):
        return max(0.25, min(HIT_BEATS, HIT_SECONDS * self._bps()))

    # -------------------------------------------------------- judging: wait
    def _wait_step(self, pos):
        while self._wg < len(self._groups):
            start, ids = self._groups[self._wg]
            if all(i in self._res for i in ids):
                self._wg += 1
                continue
            if pos >= start:
                if self.state != "waiting":
                    self.state = "waiting"
                    self.clock.hold = True
                    self.app.bus.emit("lesson", **self.snapshot())
                    self._anchor_now()
            break

    # ----------------------------------------------------------- key input
    def _on_tap(self, note, vel, t):
        """A person played `note` (called from whatever thread read the keyboard)."""
        with self._lock:
            if not self.active or self.state == "paused" or not self.song:
                return
            heard = self._heard() if self.state != "waiting" else self._pos()
            if heard < self._begin - 1.0:
                return                                        # still in the count-in
            if self.mode == "wait":
                self._tap_wait(note, heard)
            else:
                self._tap_play(note, heard)

    def _why(self, note, heard):
        """Plain words for a key that matched nothing, so the screen can say what to fix."""
        bps = self._bps()
        near = [(abs(self._all[i][0] - heard), i) for i in self._play if self._res.get(i) != "hit" and abs(self._all[i][0] - heard) <= 2.0]
        same = [(d, i) for d, i in near if self._all[i][2] == note]
        if same:
            d, i = min(same)
            ms = (heard - self._all[i][0]) / bps * 1000.0
            return f"right note, {abs(round(ms))} ms {'late' if ms > 0 else 'early'}: too far off the beat to count"
        octv = [(d, i) for d, i in near if self._all[i][2] % 12 == note % 12]
        if octv:
            d, i = min(octv)
            diff = (note - self._all[i][2]) // 12
            return f"right note, wrong octave ({abs(diff)} {'up' if diff > 0 else 'down'}): the lesson wants {chords.note_name(self._all[i][2])}{self._all[i][2] // 12 - 1}"
        if near:
            d, i = min(near)
            p = self._all[i][2]
            return f"wrong note: {chords.note_name(p)}{p // 12 - 1} is the next one due"
        return "nothing is due right now"

    def _tap_play(self, note, heard):
        win = self._window()
        starts = [self._all[i][0] for i in self._play]
        lo = bisect.bisect_left(starts, heard - win)
        best, bd = None, None
        for j in range(lo, len(self._play)):
            i = self._play[j]
            s = self._all[i][0]
            if s > heard + win:
                break
            if self._all[i][2] == note and i not in self._res:
                d = abs(s - heard)
                if bd is None or d < bd:
                    best, bd = i, d
        if best is None:
            self.stats.extras += 1
            self._stats_dirty = True
            self.app.bus.emit("lessonextra", n=note, why=self._why(note, heard))
            return
        ms = (heard - self._all[best][0]) / self._bps() * 1000.0
        self._res[best] = "hit"
        self.stats.hit(ms)
        self._stats_dirty = True
        self.app.bus.emit("lessonhit", i=best, ms=round(ms))

    def _tap_wait(self, note, heard):
        g = self._wg
        if g >= len(self._groups):
            return
        start, ids = self._groups[g]
        waiting = self.state == "waiting"
        due = ", ".join(sorted({chords.note_name(self._all[i][2]) + str(self._all[i][2] // 12 - 1) for i in ids if i not in self._res}))
        if not waiting and heard < start - EARLY_BEATS:
            self.stats.extras += 1
            self._stats_dirty = True
            self.app.bus.emit("lessonextra", n=note, why="too early: the next note is not due yet")
            return
        need = [i for i in ids if self._all[i][2] == note and i not in self._res and i not in self._pressed]
        if not need:
            self.stats.extras += 1
            self._stats_dirty = True
            self.app.bus.emit("lessonextra", n=note, why=f"wrong note: waiting for {due}")
            return
        self._pressed.add(need[0])
        ms = None if waiting else (heard - start) / self._bps() * 1000.0
        self._res[need[0]] = "hit"
        self.stats.hit(ms)
        self._stats_dirty = True
        self.app.bus.emit("lessonhit", i=need[0], ms=None if ms is None else round(ms))
        if all(i in self._res for i in ids):
            self._pressed = set()
            self._wg += 1
            if waiting:
                self.clock.hold = False
                self.state = "playing"
                self.app.bus.emit("lesson", **self.snapshot())
                self._anchor_now()

    # ----------------------------------------------------------------- GUI
    def anchor(self, pos=None):
        run = self.active and self.state == "playing" and self.clock.running and not self.clock.hold
        heard = self._begin
        if self.active:
            heard = pos if pos is not None else (self._pos() if self.clock.hold else self._heard())
        return dict(pos=round(heard, 4), rate=round(self._bps(), 5) if run else 0.0, state=self.state)

    def _anchor_now(self, pos=None):
        self._last_anchor = self._now()
        self.app.bus.emit("lessonpos", **self.anchor(pos))

    def _emit_stats(self, now):
        self._last_stats = now
        self._stats_dirty = False
        self.app.bus.emit("lessonstats", stats=self.stats.summary(), last=self.last)

    def snapshot(self, with_song=False):
        d = dict(loaded=self.song is not None, name=self.name, saved=self.list(),
                 info=self.song.info() if self.song else None, roles={str(k): v for k, v in self.roles.items()},
                 speed=self.speed, mode=self.mode, countin=self.countin, click=self.click,
                 loop=list(self.loop) if self.loop else None, state=self.state, anchor=self.anchor(), begin=self._begin,
                 stats=self.stats.summary(), last=self.last, transpose=self.transpose, keys=[KEY_LOW, KEY_HIGH],
                 reach=dict(zip(("below", "above"), self._reach())) if self.song else None,
                 suggest=self.fit_shift() if self.song else 0)
        if with_song:
            d["song"] = self.song_payload()
        return d
