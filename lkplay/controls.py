"""Learnable button bindings (sound/kit navigation).

Click "Learn" next to an action in the GUI, press any Launchkey button, done.
Bindings are saved to ~/.config/lkplay/controls.json.
"""
import json
import os

ACTIONS = {
    "sound_prev": "Previous sound",
    "sound_next": "Next sound",
    "cat_prev": "Previous category",
    "cat_next": "Next category",
    "kit_prev": "Previous drum kit",
    "kit_next": "Next drum kit",
    "panic": "Stop all notes",
    "metro_toggle": "Metronome on / off",
    "tap": "Tap tempo",
    "tempo_up": "Tempo +1",
    "tempo_down": "Tempo -1",
}

# messages that must never be learned as buttons
_RESERVED_CC = set(range(21, 29)) | {1, 7, 64, 120, 121, 123}


def default_path():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "lkplay", "controls.json")


class ControlMap:
    def __init__(self, path=None):
        self.path = path
        self.bindings = {}      # "cc:104" -> action
        self.learning = None    # action waiting for a button press
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                self.bindings = {k: v for k, v in data.items() if v in ACTIONS}
            except (OSError, ValueError):
                pass

    # -------------------------------------------------------------- helpers
    @staticmethod
    def key_for(msg, src, pad_notes=()):
        """Return a binding key for a *button press* message, or None."""
        st = msg[0] & 0xF0
        d1 = msg[1]
        d2 = msg[2] if len(msg) > 2 else 0
        if st == 0xB0 and d2 > 0 and d1 not in _RESERVED_CC:
            return f"cc:{d1}"
        if st == 0x90 and d2 > 0 and src == "daw" and d1 not in pad_notes:
            return f"note:{d1}"
        return None

    def binding_for(self, action):
        for k, a in self.bindings.items():
            if a == action:
                return k
        return None

    def snapshot(self):
        return {a: dict(label=lbl, binding=self.binding_for(a)) for a, lbl in ACTIONS.items()}

    # ------------------------------------------------------------- mutation
    def start_learn(self, action):
        self.learning = action if action in ACTIONS else None

    def cancel_learn(self):
        self.learning = None

    def bind(self, key, action):
        for k in [k for k, a in self.bindings.items() if a == action or k == key]:
            del self.bindings[k]
        self.bindings[key] = action
        self.save()

    def clear(self, action):
        self.bindings = {k: a for k, a in self.bindings.items() if a != action}
        self.save()

    def save(self):
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(self.bindings, f, indent=1)
        except OSError:
            pass
