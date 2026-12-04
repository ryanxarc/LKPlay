"""Every MIDI keyboard/controller, not just the Launchkey.

A background thread rescans the MIDI ports every couple of seconds, so devices
can be plugged in or pulled out while lkplay runs. Each input port gets its own
reader thread. What a device does is its *role* (saved by device name in
~/.config/lkplay/config.json):

  play     keys play the current sound, pads on channel 10 play drums,
           knobs / wheels / sustain work (the Launchkey is always "play")
  trigger  every key and pad hits a drum pad -- a trigger board. Sample pads
           (WAV on a pad) will hang off this later.
  off      ignored
"""
import re
import threading
import time

from . import alsa, config
from .launchkey import DRUM_CH, DRUM_PAD_NOTES, KNOB_CCS

ROLES = ("play", "trigger", "off")
DEFAULT_ROLE = "play"
ALT_KNOB_CCS = list(range(70, 78))      # Akai MPK mini knobs K1-K8 out of the box
SCAN_EVERY = 2.0
ACT_EVERY = 0.08                        # activity-dot throttle, seconds
HIDDEN = ("midi through",)              # system plumbing, never a real device
KIND_LABEL = {"keyboard": "Keyboard", "looper": "Looper", "interface": "Interface", "device": "Device"}
NAME_MAX = 40


def describe(name):
    """Friendly label, kind and default role for a MIDI port name.

    Recognised from the name the system gives the port ("RC-505MK2 MIDI 1", "M4 MIDI 1").
    The default role only applies until you pick one yourself in the Keyboards panel:
    a looper or an audio interface's MIDI jack should never play notes by accident.
    """
    n = name.lower()
    if "rc-505" in n or "rc505" in n:
        return dict(label="Boss RC-505 mkII", kind="looper", role="off")
    if re.search(r"\bm4\b", n):
        return dict(label="MOTU M4 (5-pin MIDI)", kind="interface", role="off")
    m = re.search(r"mpk\s*mini\s*(\d)?", n)
    if m:
        return dict(label="Akai MPK mini" + (" " + m.group(1) if m.group(1) else ""), kind="keyboard", role=DEFAULT_ROLE)
    if "launchkey" in n:
        size, mk = re.search(r"\b(25|37|49|61)\b", n), re.search(r"mk\s*(\d)", n)
        label = "Novation Launchkey" + (" " + size.group(1) if size else "") + (" MK" + mk.group(1) if mk else "")
        return dict(label=label, kind="keyboard", role=DEFAULT_ROLE)
    return dict(label=name, kind="device", role=DEFAULT_ROLE)


def is_hidden(desc):
    d = desc.lower()
    return any(h in d for h in HIDDEN)


def pad_for_note(note):
    """Trigger board: the Launchkey drum-pad layout where it applies, wrapped elsewhere."""
    if note in DRUM_PAD_NOTES:
        return DRUM_PAD_NOTES.index(note)
    return note % 16


class Generic:
    """Message handler for any non-Launchkey device."""

    def __init__(self, synth):
        self.synth = synth

    def handle(self, msg, role):
        if role == "off":
            return
        s = self.synth
        st, ch = msg[0] & 0xF0, msg[0] & 0x0F
        d1 = msg[1]
        d2 = msg[2] if len(msg) > 2 else 0
        if role == "trigger":
            if st == 0x90 and d2 > 0:
                s.drum_hit(pad_for_note(d1), d2)
            return
        if st in (0x90, 0x80):
            on = st == 0x90 and d2 > 0
            if ch == DRUM_CH and d1 in DRUM_PAD_NOTES:
                if on:
                    s.drum_hit(DRUM_PAD_NOTES.index(d1), d2)
            elif on:
                s.note_on(d1, d2)
            else:
                s.note_off(d1)
        elif st == 0xB0:
            if d1 in KNOB_CCS:
                s.knob(KNOB_CCS.index(d1), d2 / 127.0)
            elif d1 in ALT_KNOB_CCS:
                s.knob(ALT_KNOB_CCS.index(d1), d2 / 127.0)
            else:
                s.cc(d1, d2)
        elif st == 0xE0:
            s.pitch_bend((d2 << 7) | d1)


class Dev:
    def __init__(self, hw, name, kind):
        self.hw, self.name, self.kind = hw, name, kind     # kind: main | daw | generic
        self.port = None
        self.stop = threading.Event()
        self.dead = False
        self.last_act = 0.0


class Inputs:
    def __init__(self, app, scan=None, opener=None, override=(None, None), interval=SCAN_EVERY):
        self.app = app
        self.scan_fn = scan or alsa.list_midi_devices
        self.opener = opener or (lambda hw, out=False: alsa.RawMidi(hw, inp=True, out=out))
        self.override = override              # (main_hw, daw_hw) forced from the command line
        self.interval = interval
        self.generic = Generic(app.synth)
        self.devs = {}                        # hw -> Dev
        cfg = config.load()
        self.roles = {k: v for k, v in (cfg.get("midi_roles") or {}).items() if v in ROLES}
        self.names = {k: v for k, v in (cfg.get("midi_names") or {}).items() if isinstance(v, str) and v}   # your nicknames
        self._outs = set()                    # hw ports that can also send MIDI
        self.errors = {}                      # hw -> last open error (reported once)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None

    # ----------------------------------------------------------- lifecycle
    def start(self):
        self.scan_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._lock:
            for dev in list(self.devs.values()):
                self._close(dev)

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.scan_once()
            except Exception as e:             # a flaky scan must never kill hot-plug for good
                self.app.bus.emit("error", msg=f"MIDI scan: {e}")

    # ---------------------------------------------------------------- scan
    def _wanted(self):
        """hw -> (name, kind) for every port we should have open right now."""
        scanned = list(self.scan_fn())
        self._outs = {p[0] for p in scanned if "O" in (p[2] if len(p) > 2 else "IO")}     # ports that can take MIDI out (clock)
        ports = [p for p in scanned if "I" in (p[2] if len(p) > 2 else "I")]
        pairs = [(p[0], p[1]) for p in ports]
        main, daw = alsa.pick_launchkey(pairs)
        main = self.override[0] or main
        daw = self.override[1] or daw
        want = {}
        for hw, desc in pairs:
            if hw == main:
                want[hw] = (desc, "main")
            elif hw == daw:
                want[hw] = (desc, "daw")
            elif "launchkey" not in desc.lower() and not is_hidden(desc):
                want[hw] = (desc, "generic")
        for hw in (main, daw):                  # forced ports that amidi didn't list
            if hw and hw not in want:
                want[hw] = (hw, "main" if hw == main else "daw")
        return want

    def scan_once(self):
        want = self._wanted()
        changed = False
        with self._lock:
            for hw, dev in list(self.devs.items()):
                if dev.dead or hw not in want or want[hw] != (dev.name, dev.kind):
                    self._close(dev)
                    del self.devs[hw]
                    changed = True
            for hw, (name, kind) in want.items():
                if hw in self.devs:
                    continue
                dev = Dev(hw, name, kind)
                try:
                    dev.port = self.opener(hw, kind == "daw")
                except alsa.AlsaError as e:
                    if self.errors.get(hw) != str(e):
                        self.errors[hw] = str(e)
                        self.app.bus.emit("error", msg=f"{name}: {e}")
                    continue
                self.errors.pop(hw, None)
                self.devs[hw] = dev
                if kind == "daw":
                    self.app.launchkey.daw_out = dev.port
                    self.app.launchkey.start()
                threading.Thread(target=self._read, args=(dev,), daemon=True).start()
                changed = True
            lk = [d for d in self.devs.values() if d.kind == "main"]
            self.app.info.update(launchkey=bool(lk), midi=lk[0].hw if lk else "")
        if changed:
            self.app.synth.all_off()
            self.app.bus.emit("inputs", **self.snapshot_event())

    def _close(self, dev):
        dev.stop.set()
        if dev.kind == "daw" and self.app.launchkey.daw_out is dev.port:
            self.app.launchkey.daw_out = None
            self.app.launchkey.daw_mode = False
        if dev.port is not None:
            try:
                dev.port.close()
            except Exception:
                pass

    # ------------------------------------------------------------- reading
    def _read(self, dev):
        parser = alsa.MidiParser(realtime=True)
        try:
            while not dev.stop.is_set():
                chunk = dev.port.read()
                if not chunk:
                    time.sleep(0.0005)
                    continue
                for msg in parser.feed(chunk):
                    self.dispatch(dev, msg)
        except alsa.AlsaError:
            pass                                # unplugged: the next scan cleans up
        finally:
            dev.dead = True

    def dispatch(self, dev, msg):
        if msg[0] >= 0xF8:                    # clock / start / continue / stop: timing, not music. Sync decides what to do.
            self.app.sync.on_realtime(dev.name, msg[0])
            return
        now = time.monotonic()
        if now - dev.last_act > ACT_EVERY:
            dev.last_act = now
            self.app.bus.emit("midiact", id=dev.name)
        if dev.kind == "generic":
            self.generic.handle(msg, self.role_of(dev.name))
        else:
            self.app.launchkey.handle(msg, dev.kind)

    def role_of(self, name):
        """The role you picked, else the default for this kind of device (looper and interface start Off)."""
        return self.roles.get(name) or describe(name)["role"]

    # ----------------------------------------------------------- GUI state
    def snapshot(self):
        with self._lock:
            out, seen = [], set()
            for dev in sorted(self.devs.values(), key=lambda d: (d.kind == "generic", d.hw)):
                if dev.kind == "daw":
                    continue                    # the DAW port is plumbing, not a keyboard
                if dev.name in seen:
                    continue
                seen.add(dev.name)
                lk = dev.kind == "main"
                info = describe(dev.name)
                out.append(dict(id=dev.name, hw=dev.hw, launchkey=lk,
                                role="play" if lk else self.role_of(dev.name),
                                label=self.names.get(dev.name) or info["label"],
                                kind=info["kind"], kind_label=KIND_LABEL[info["kind"]],
                                named=dev.name in self.names))
            return out

    def sync_candidates(self):
        """Devices lkplay could exchange clock with: every non-Launchkey device (Off included), and whether it can take MIDI out."""
        with self._lock:
            out, seen = [], set()
            for dev in sorted(self.devs.values(), key=lambda d: d.hw):
                if dev.kind != "generic" or dev.name in seen:
                    continue
                seen.add(dev.name)
                info = describe(dev.name)
                out.append(dict(id=dev.name, hw=dev.hw, label=self.names.get(dev.name) or info["label"],
                                kind=info["kind"], kind_label=KIND_LABEL[info["kind"]], can_out=dev.hw in self._outs))
            return out

    def snapshot_event(self):
        return dict(inputs=self.snapshot(), status=dict(self.app.info))

    def set_role(self, name, role):
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        self.roles[name] = role
        try:
            config.save(midi_roles=self.roles)
        except OSError:
            pass
        self.app.synth.all_off()                # don't leave a held key ringing after a switch
        self.app.bus.emit("inputs", **self.snapshot_event())

    def set_name(self, name, nickname):
        """Your own name for a device, saved by port name. Empty puts the automatic name back."""
        nickname = " ".join(str(nickname).split())[:NAME_MAX]
        if nickname:
            self.names[name] = nickname
        else:
            self.names.pop(name, None)
        try:
            config.save(midi_names=self.names or None)
        except OSError:
            pass
        self.app.bus.emit("inputs", **self.snapshot_event())
