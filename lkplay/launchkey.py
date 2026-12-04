"""Launchkey controller logic: MIDI messages in -> Synth calls, pad LEDs out.

Layout assumptions come from Novation's Launchkey [MK3] programmer's reference.
Confirmed on a real Launchkey 37 MK3: DAW-mode pad notes (116 seen), pad LED
colours 3/5/13/45/53, knob CCs 21-28, keys on the main port.
Unconfirmed: plain-mode drum-pad notes and the green colour index.
"""
import time

from . import drums
from .controls import ControlMap

# --- constants you may need to tweak after running `lkplay monitor` ---------
DAW_PAD_NOTES = list(range(0x60, 0x68)) + list(range(0x70, 0x78))  # 96-103, 112-119
DRUM_CH = 9                       # pads in plain MIDI mode send on channel 10
DRUM_PAD_NOTES = [40, 41, 42, 43, 48, 49, 50, 51, 36, 37, 38, 39, 44, 45, 46, 47]
KNOB_CCS = list(range(21, 29))    # 8 encoders
DAW_MODE_ON = bytes([0x9F, 0x0C, 0x7F])
DAW_MODE_OFF = bytes([0x9F, 0x0C, 0x00])

COLOR = {"kick": 5, "snare": 13, "hat": 53, "cymbal": 53, "tom": 45, "perc": 21}
COLOR_HIT = 3  # white flash


def pad_color(i, kinds=None):
    return COLOR[(kinds or drums.PAD_KIND)[i]]


class Launchkey:
    def __init__(self, synth, daw_out=None, controls=None, emit=None):
        self.synth = synth
        self.daw_out = daw_out          # RawMidi opened for output, or None
        self.daw_mode = False
        self.controls = controls or ControlMap()
        self.emit = emit or (lambda kind, **kw: None)
        self.clock = None               # set by App

    # ------------------------------------------------------------- lifecycle
    def start(self):
        if self.daw_out:
            self.daw_out.write(DAW_MODE_ON)
            self.daw_mode = True
        self.light_pads()

    def stop(self):
        if self.daw_out and self.daw_mode:
            for n in DAW_PAD_NOTES:
                self.daw_out.write(bytes([0x90, n, 0]))
            self.daw_out.write(DAW_MODE_OFF)

    def light_pads(self):
        if not (self.daw_out and self.daw_mode):
            return
        data = bytearray()
        for i, note in enumerate(DAW_PAD_NOTES):
            data += bytes([0x90, note, pad_color(i, self._kinds())])
        self.daw_out.write(data)

    def _kinds(self):
        try:
            return self.synth.kits[self.synth.kit].kinds
        except (AttributeError, IndexError):
            return None

    def _led(self, pad, color):
        if self.daw_out and self.daw_mode:
            self.daw_out.write(bytes([0x90, DAW_PAD_NOTES[pad], color]))

    # --------------------------------------------------------------- input
    def handle(self, msg, src):
        """msg = (status, d1[, d2]); src = 'main' or 'daw'."""
        st, ch = msg[0] & 0xF0, msg[0] & 0x0F
        d1 = msg[1]
        d2 = msg[2] if len(msg) > 2 else 0

        # 1) button learning / bound buttons (CCs and DAW-port non-pad notes)
        key = ControlMap.key_for(msg, src, DAW_PAD_NOTES)
        if key:
            if self.controls.learning:
                action = self.controls.learning
                self.controls.cancel_learn()
                self.controls.bind(key, action)
                self.emit("controls", controls=self.controls.snapshot(), learned=action)
                return
            action = self.controls.bindings.get(key)
            if action:
                self.run_action(action)
                return

        if st in (0x90, 0x80):
            on = st == 0x90 and d2 > 0
            pad = self._pad_index(d1, ch, src)
            if pad is not None:
                if on:
                    self.synth.drum_hit(pad, d2)
                    self._led(pad, COLOR_HIT)
                else:
                    self._led(pad, pad_color(pad, self._kinds()))
                return
            if src == "main":
                (self.synth.note_on(d1, d2) if on else self.synth.note_off(d1))
        elif st == 0xB0:
            if d1 in KNOB_CCS:
                self.synth.knob(KNOB_CCS.index(d1), d2 / 127.0)
            else:
                self.synth.cc(d1, d2)
        elif st == 0xE0 and src == "main":
            self.synth.pitch_bend((d2 << 7) | d1)

    def run_action(self, action):
        s = self.synth
        if action == "sound_next":
            s.step_sound(1)
        elif action == "sound_prev":
            s.step_sound(-1)
        elif action == "cat_next":
            s.step_category(1)
        elif action == "cat_prev":
            s.step_category(-1)
        elif action == "kit_next":
            s.step_kit(1)
        elif action == "kit_prev":
            s.step_kit(-1)
        elif action == "panic":
            s.all_off()
        elif self.clock and action == "metro_toggle":
            self.clock.toggle()
        elif self.clock and action == "tap":
            self.clock.tap(time.monotonic())
        elif self.clock and action in ("tempo_up", "tempo_down"):
            self.clock.nudge(1 if action == "tempo_up" else -1)

    def _pad_index(self, note, ch, src):
        if src == "daw" and note in DAW_PAD_NOTES:
            return DAW_PAD_NOTES.index(note)
        if src == "main" and ch == DRUM_CH and note in DRUM_PAD_NOTES:
            return DRUM_PAD_NOTES.index(note)
        return None
