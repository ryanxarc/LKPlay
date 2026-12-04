"""Thin ctypes wrapper over libasound: PCM playback + raw MIDI in/out.

No third-party Python packages needed; libasound.so.2 ships with every desktop
Linux (and the PipeWire / JACK ALSA plugins route through it too).
"""
import ctypes
import ctypes.util
import os
import re
import shutil
import subprocess

_lib = ctypes.CDLL(ctypes.util.find_library("asound") or "libasound.so.2")

_lib.snd_strerror.restype = ctypes.c_char_p
_lib.snd_strerror.argtypes = [ctypes.c_int]
_lib.snd_pcm_writei.restype = ctypes.c_long
_lib.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
_lib.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.snd_rawmidi_read.restype = ctypes.c_ssize_t
_lib.snd_rawmidi_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.snd_rawmidi_write.restype = ctypes.c_ssize_t
_lib.snd_rawmidi_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]

SND_PCM_STREAM_PLAYBACK = 0
SND_PCM_FORMAT_S16_LE = 2
SND_PCM_ACCESS_RW_INTERLEAVED = 3
SND_RAWMIDI_NONBLOCK = 2
EAGAIN = 11


class AlsaError(RuntimeError):
    pass


def _check(err, what):
    if err < 0:
        raise AlsaError(f"{what}: {_lib.snd_strerror(err).decode()}")
    return err


class PCM:
    """Blocking interleaved int16 stereo playback."""

    def __init__(self, device="default", rate=48000, channels=2, latency_us=30000):
        self.h = ctypes.c_void_p()
        self.channels = channels
        _check(_lib.snd_pcm_open(ctypes.byref(self.h), device.encode(),
                                 SND_PCM_STREAM_PLAYBACK, 0),
               f"open audio device {device!r}")
        _check(_lib.snd_pcm_set_params(
            self.h, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
            channels, rate, 1, latency_us), "set audio params")
        self.underruns = 0

    def write(self, arr):
        """arr: C-contiguous int16 array shaped (frames, channels)."""
        frames = arr.shape[0]
        r = _lib.snd_pcm_writei(self.h, arr.ctypes.data, frames)
        if r < 0:
            self.underruns += 1
            _lib.snd_pcm_recover(self.h, int(r), 1)

    def close(self):
        if self.h:
            _lib.snd_pcm_drain(self.h)
            _lib.snd_pcm_close(self.h)
            self.h = None


class RawMidi:
    """One rawmidi port, opened for input and/or output."""

    def __init__(self, name, inp=True, out=False):
        self.name = name
        self.hin = ctypes.c_void_p() if inp else None
        self.hout = ctypes.c_void_p() if out else None
        _check(_lib.snd_rawmidi_open(
            ctypes.byref(self.hin) if inp else None,
            ctypes.byref(self.hout) if out else None,
            name.encode(), SND_RAWMIDI_NONBLOCK), f"open MIDI port {name!r}")
        self._buf = ctypes.create_string_buffer(256)

    def read(self):
        """Return bytes available now (maybe empty)."""
        n = _lib.snd_rawmidi_read(self.hin, self._buf, 256)
        if n == -EAGAIN or n == 0:
            return b""
        if n < 0:
            raise AlsaError(f"MIDI read {self.name}: {_lib.snd_strerror(int(n)).decode()}")
        return self._buf.raw[:n]

    def write(self, data):
        data = bytes(data)
        _lib.snd_rawmidi_write(self.hout, data, len(data))
        _lib.snd_rawmidi_drain(self.hout)

    def close(self):
        for h in (self.hin, self.hout):
            if h:
                _lib.snd_rawmidi_close(h)
        self.hin = self.hout = None


class MidiParser:
    """Byte stream -> list of complete channel messages (tuples of ints).

    Realtime bytes are ignored unless realtime=True, which passes clock (F8), start (FA),
    continue (FB) and stop (FC) through as one-byte tuples, even in the middle of another message.
    """
    LEN = {0x80: 3, 0x90: 3, 0xA0: 3, 0xB0: 3, 0xC0: 2, 0xD0: 2, 0xE0: 3}
    PASS = (0xF8, 0xFA, 0xFB, 0xFC)

    def __init__(self, realtime=False):
        self.status = 0
        self.data = []
        self.in_sysex = False
        self.realtime = realtime

    def feed(self, chunk):
        out = []
        for b in chunk:
            if b >= 0xF8:
                if self.realtime and b in self.PASS:
                    out.append((b,))
                continue                      # other realtime (active sensing, reset): ignore
            if b == 0xF0:
                self.in_sysex = True
                continue
            if b == 0xF7:
                self.in_sysex = False
                continue
            if b & 0x80:
                self.in_sysex = False
                self.status = b if b < 0xF0 else 0
                self.data = []
                continue
            if self.in_sysex or not self.status:
                continue
            self.data.append(b)
            if len(self.data) == self.LEN[self.status & 0xF0] - 1:
                out.append((self.status, *self.data))
                self.data = []
        return out


# ---------------------------------------------------------------- discovery
def list_audio_cards():
    """[(card_index, short_id, long_name)] from /proc/asound/cards."""
    out = []
    try:
        txt = open("/proc/asound/cards").read()
    except OSError:
        return out
    for m in re.finditer(r"^\s*(\d+)\s+\[(\S+)\s*\]:\s*(.*)$", txt, re.M):
        out.append((int(m.group(1)), m.group(2), m.group(3).strip()))
    return out


def list_midi_devices():
    """[(hw_name, description, dirs)] where dirs is 'I', 'O' or 'IO'."""
    ports = []
    if shutil.which("amidi"):
        try:
            res = subprocess.run(["amidi", "-l"], capture_output=True, text=True, timeout=3)
            for line in res.stdout.splitlines()[1:]:
                m = re.match(r"^(\S+)\s+(hw:\d+,\d+(?:,\d+)?)\s+(.*)$", line.strip())
                if m:
                    ports.append((m.group(2), m.group(3).strip(), m.group(1)))
            if ports:
                return ports
        except (OSError, subprocess.SubprocessError):
            pass
    for card, _sid, name in list_audio_cards():
        for dev in range(4):
            if os.path.exists(f"/proc/asound/card{card}/midi{dev}"):
                for sub in range(2):
                    ports.append((f"hw:{card},{dev},{sub}", f"{name} (port {sub})", "IO"))
    return ports


def list_midi_ports():
    """[(hw_name, description)]."""
    return [(hw, desc) for hw, desc, _d in list_midi_devices()]


def pick_launchkey(ports):
    """ports = [(hw, desc), ...] -> (main_port, daw_port), either may be None."""
    main = daw = None
    for hw, desc in ports:
        d = desc.lower()
        if "launchkey" in d or "lkmk" in d or "lk " in d:
            if "daw" in d or "incontrol" in d:
                daw = daw or hw
            elif "midi" in d or main is None:
                main = main or hw
    return main, daw


def find_launchkey():
    """Return (main_port, daw_port) hw names, either may be None."""
    return pick_launchkey(list_midi_ports())
