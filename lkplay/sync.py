"""Tempo sync with a looper (the Boss RC-505 mkII).

Everything here stays off the audio thread. Modes:

  boss     lkplay owns time: it sends MIDI clock (24 ticks per beat) plus Start/Stop to the looper, so the
           looper's loops follow lkplay's tempo. Clock.on_tick runs on the audio thread, so it only drops a
           timestamped byte in a deque; a small sender thread does the real MIDI write.
  follow   the looper owns time: tempo is measured from its incoming clock, and a gentle phase lock trims
           the clock rate (never a jump, so no click is skipped) to stay on its beat. Start/Stop follow too.
  off      both clocks run on their own.
  auto     (default) follow the looper when one is plugged in, do nothing when it isn't.

Learning mode will call force_boss(True): slowing a song down, looping a section and waiting for you only
work when lkplay owns time, whatever is plugged in.

Timing: lkplay's sound reaches the speakers one audio buffer after it is rendered, so clock sent to the
looper is delayed by that latency (plus your offset trim) and the lock aims lkplay's rendering ahead by the
same amount. The offset (milliseconds) is for tuning by ear.
"""
import collections
import threading
import time

from . import alsa, config
from .clock import BPM_MAX, BPM_MIN, PPQN
from .dsp import SR

MODES = ("auto", "boss", "follow", "off")
OFFSET_MAX_MS = 200.0
TEMPO_WINDOW = 97           # ticks (four beats) the tempo estimate is averaged over
JUMP_TICKS = 12             # phase error beyond half a beat: re-align at once instead of slewing
STALE_AFTER = 0.5           # seconds without a tick before "locked" drops
LATE = 0.25                 # a queued byte older than this is dropped rather than sent in a burst
EMIT_EVERY = 0.5            # GUI updates while following, at most this often


class Sync:
    def __init__(self, app, opener=None, now=time.monotonic):
        self.app, self.clock = app, app.clock
        self._open = opener or (lambda hw: alsa.RawMidi(hw, inp=False, out=True))
        self._now = now
        c = config.load().get("sync") or {}
        self.mode = c.get("mode") if c.get("mode") in MODES else "auto"
        self.device = c.get("device") if isinstance(c.get("device"), str) else ""      # "" = auto-detect the looper
        try:
            self.offset_ms = max(-OFFSET_MAX_MS, min(OFFSET_MAX_MS, float(c.get("offset_ms", 0))))
        except (TypeError, ValueError):
            self.offset_ms = 0.0
        self.forced = False
        # sending (boss)
        self._q = collections.deque()       # (due, byte) clock ticks, appended by the audio thread
        self._ctl = collections.deque()     # (due, byte) start / stop
        self._port = self._port_hw = None
        self._sending = False
        self._delay = 0.0
        self._err = None
        # following
        self._seen = collections.deque(maxlen=TEMPO_WINDOW)
        self._n = -1                        # ticks since the looper's Start
        self._es = 0.0                      # smoothed phase error, in ticks
        self.ext_bpm = None
        self._last_tick = None
        self._held = False                  # you stopped the click by hand while following: ignore the looper's Start until it stops
        self._ext = False                   # True while a looper byte is what is starting/stopping the clock
        # GUI
        self._last_snap = None
        self._last_emit = 0.0
        self._stop = threading.Event()
        self._thread = None
        self.clock.on_tick.append(self._tick)
        self.clock.on_start.append(self._started)
        self.clock.on_stop.append(self._stopped)

    # ----------------------------------------------------------- lifecycle
    def start(self):
        self.refresh()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._close_port()

    def _run(self):
        last = 0.0
        while not self._stop.is_set():
            now = self._now()
            if now - last > 0.25:
                last = now
                try:
                    self.refresh()
                    self._push()
                except Exception as e:               # a flaky refresh must not stop the sender
                    self._report(f"Sync: {e}")
            self.pump(now)
            self._stop.wait(0.002 if self._sending else 0.05)

    # ------------------------------------------------------------ settings
    def set(self, mode=None, device=None, offset_ms=None):
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"unknown sync mode {mode!r}")
            self.mode = mode
        if device is not None:
            self.device = str(device)
        if offset_ms is not None:
            self.offset_ms = max(-OFFSET_MAX_MS, min(OFFSET_MAX_MS, float(offset_ms)))
        try:
            config.save(sync=dict(mode=self.mode, device=self.device, offset_ms=self.offset_ms))
        except OSError:
            pass
        self._es = 0.0
        self._held = False
        self.clock.trim = 0.0
        self.refresh()
        self._push(force=True)

    def set_downbeat(self):
        """\"This is beat 1\": make the beat you are hearing right now the start of the bar (nearest beat, so a late tap is fine)."""
        clk = self.clock
        if not clk.running:
            raise ValueError("Start the click first, then tap on the downbeat")
        lead = self._latency() * clk.bpm * PPQN / 60.0             # what you hear now was rendered this much ago
        beat = round((clk._ticks - lead) / PPQN) * PPQN
        clk.bar_shift = int((-beat) % (PPQN * clk.beats))
        self.app.bus.emit("clock", **clk.snapshot())

    def force_boss(self, on):
        """Learning mode: lkplay owns time while this is on, whatever mode you picked."""
        self.forced = bool(on)
        self._es = 0.0
        self.clock.trim = 0.0
        self.refresh()
        self._push(force=True)

    # ------------------------------------------------------------- who/what
    def candidates(self):
        return self.app.inputs.sync_candidates() if self.app.inputs else []

    def target(self):
        """The device we exchange clock with: the one you picked, else the first looper found."""
        devs = self.candidates()
        if self.device:
            return next((d for d in devs if d["id"] == self.device), None)
        return next((d for d in devs if d["kind"] == "looper"), None)

    def effective(self, tgt="?"):
        if tgt == "?":
            tgt = self.target()
        if self.forced:
            return "boss"
        if self.mode == "auto":
            return "follow" if tgt else "off"
        return self.mode

    def _latency(self):
        a = getattr(self.app, "audio_out", None)
        return float(getattr(a, "latency_ms", 0) or 0) / 1000.0

    # ------------------------------------------------------------- sending
    def refresh(self):
        """Open or close the output port to match the mode and what is plugged in (never on the audio thread)."""
        tgt = self.target()
        eff = self.effective(tgt)
        want = tgt["hw"] if (eff == "boss" and tgt and tgt["can_out"]) else None
        if want != self._port_hw:
            self._close_port()
            if want:
                try:
                    self._port = self._open(want)
                    self._port_hw = want
                except alsa.AlsaError as e:
                    self._report(f"Sync output {tgt['label']}: {e}")
        self._delay = max(0.0, self._latency() + self.offset_ms / 1000.0)
        self._sending = self._port is not None and eff == "boss"
        if not self._sending:
            self._q.clear()
            self._ctl.clear()

    def _close_port(self):
        p, self._port, self._port_hw = self._port, None, None
        self._sending = False
        if p is not None:
            try:
                p.close()
            except Exception:
                pass

    def _report(self, msg):
        if msg != self._err:                       # say it once, not every refresh
            self._err = msg
            self.app.bus.emit("error", msg=msg)

    def _tick(self, tick, off):
        """Audio thread: no locks, no I/O, just a timestamped byte."""
        if self._sending:
            self._q.append((self._now() + self._delay + off / SR, 0xF8))

    def _started(self):
        if not self._ext:
            self._held = False                      # you pressed Start yourself
        self.refresh()                              # a first Start can open the port itself
        if self._sending:
            self._ctl.append((self._now() + self._delay, 0xFA))

    def _stopped(self):
        if not self._ext and self.effective() == "follow":
            self._held = True                       # you pressed Stop: the looper's clock keeps running, but must not restart the click
        if self._sending:
            self._ctl.append((self._now() + self._delay, 0xFC))

    def pump(self, now):
        """Write every queued byte that is due, oldest first."""
        while True:
            a = self._q[0] if self._q else None
            b = self._ctl[0] if self._ctl else None
            if a is None and b is None:
                return
            src = self._ctl if (a is None or (b is not None and b[0] <= a[0])) else self._q
            due, byte = src[0]
            if due > now:
                return
            src.popleft()
            if now - due > LATE or self._port is None:
                continue
            try:
                self._port.write(bytes([byte]))
                self._err = None                     # a good write: the next failure is news again
            except (alsa.AlsaError, OSError) as e:
                self._close_port()
                self._report(f"Sync output lost: {e}")
                return

    # ----------------------------------------------------------- following
    def on_realtime(self, name, byte, now=None):
        """A clock / start / continue / stop byte arrived from device `name` (reader thread)."""
        if self.forced or self.mode in ("boss", "off"):
            return
        tgt = self.target()
        if tgt is None or tgt["id"] != name or self.effective(tgt) != "follow":
            return
        now = self._now() if now is None else now
        if byte == 0xF8:
            self._follow_tick(now)
        elif byte == 0xFA:
            self._n, self._es = -1, 0.0
            if not self._held:
                self._ext = True
                try:
                    self.clock.start()
                finally:
                    self._ext = False
        elif byte == 0xFB:
            if not self._held:
                self._n = int(round(self.clock._ticks)) - 1
                self.clock.resume()
        elif byte == 0xFC:
            self._held = False                      # the looper stopped: its next Start counts again
            self._ext = True
            try:
                self.clock.stop()
            finally:
                self._ext = False

    def _follow_tick(self, now):
        clk, seen = self.clock, self._seen
        if self._last_tick is not None and now - self._last_tick > STALE_AFTER:
            seen.clear()                            # the looper paused its clock: measure afresh
        self._last_tick = now
        self._n += 1
        seen.append(now)
        if len(seen) > 12:
            span = seen[-1] - seen[0]
            if span > 0:
                bpm = 60.0 / (span / (len(seen) - 1) * PPQN)
                if BPM_MIN <= bpm <= BPM_MAX:
                    cur = self.ext_bpm
                    if cur is None or abs(bpm - cur) > cur * 0.05:
                        self.ext_bpm = bpm                      # first reading, or a real tempo change: take it at once
                    else:
                        self.ext_bpm = cur + 0.08 * (bpm - cur)  # USB timing jitter: let it settle, the phase lock does the fine work
                    clk.bpm = self.ext_bpm
        if not (clk.running and self.ext_bpm):
            clk.trim = 0.0
            return
        lead = (self._latency() + self.offset_ms / 1000.0) * clk.bpm * PPQN / 60.0     # render ahead by the output latency
        err = (self._n + lead) - clk._ticks
        if abs(err) > JUMP_TICKS:
            clk._ticks = self._n + lead
            self._es = 0.0
            clk.trim = 0.0
        else:
            self._es += 0.15 * (err - self._es)
            clk.trim = max(-0.02, min(0.02, self._es * 0.01))

    # ----------------------------------------------------------------- GUI
    def snapshot(self):
        tgt = self.target()
        eff = self.effective(tgt)
        locked = eff == "follow" and self._last_tick is not None and self._now() - self._last_tick < STALE_AFTER
        return dict(mode=self.mode, effective=eff, forced=self.forced, device=self.device,
                    target=tgt["id"] if tgt else "", target_label=tgt["label"] if tgt else "",
                    can_out=bool(tgt and tgt["can_out"]), sending=self._sending, locked=locked,
                    ext_bpm=round(self.ext_bpm, 1) if (locked and self.ext_bpm) else None,
                    offset_ms=self.offset_ms,
                    devices=[dict(id=d["id"], label=d["label"], kind_label=d["kind_label"], can_out=d["can_out"])
                             for d in self.candidates()])

    def _push(self, force=False):
        now = self._now()
        snap = self.snapshot()
        if force or (snap != self._last_snap and now - self._last_emit >= EMIT_EVERY):
            self._last_snap, self._last_emit = snap, now
            self.app.bus.emit("sync", **snap)
            if snap["locked"]:
                self.clock.emit("clock", **self.clock.snapshot())
