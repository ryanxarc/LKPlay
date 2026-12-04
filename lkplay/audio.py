"""Audio output: the main device (2 or 4 channels) plus an optional second device for the click.

The M4's headphone jack only ever mirrors outs 1-2, so a click that must stay out of the
RC-505 goes to outs 3-4 (into a headphone amp / small speaker) or to a separate sound
device (PC headphone jack, USB headphones). `request()` can be called from any thread;
the change is applied by the render loop, between blocks.
"""
import queue
import threading

import numpy as np

from . import alsa, config
from .dsp import BLOCK, SR


class ClickDevice:
    """Second sound device fed from a small queue by its own thread."""

    def __init__(self, device, latency_ms=60):
        self.device = device
        self.pcm = alsa.PCM(device, SR, 2, int(latency_ms * 1000))
        self.q = queue.Queue(maxsize=6)
        self.stop = threading.Event()
        self._silence = np.zeros((BLOCK, 2), np.int16)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def push(self, block):
        try:
            self.q.put_nowait(block)
        except queue.Full:                  # devices drift a little: drop the oldest, keep the newest
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(block)

    def _run(self):
        while not self.stop.is_set():
            try:
                blk = self.q.get(timeout=0.05)
            except queue.Empty:
                blk = self._silence         # keep the device fed so it doesn't underrun
            self.pcm.write(blk)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=0.5)
        self.pcm.close()


class AudioOut:
    def __init__(self, device, latency_ms=30, channels=2, click_dev=None, emit=None):
        self.device, self.latency_ms = device, latency_ms
        self.emit = emit or (lambda kind, **kw: None)
        self.pcm = alsa.PCM(device, SR, channels, int(latency_ms * 1000))
        self.channels = channels
        self.click = None
        self.click_dev = None
        self._pending = None
        self._lock = threading.Lock()
        self._int = np.zeros((BLOCK, channels), np.int16)
        if click_dev:
            try:
                self.click = ClickDevice(click_dev)
                self.click_dev = click_dev
            except alsa.AlsaError as e:
                self.emit("error", msg=f"Click device: {e}")

    @property
    def underruns(self):
        return self.pcm.underruns

    def request(self, channels=None, click_dev="keep"):
        """Ask for a change (None / '' for no click device). Applied on the next block."""
        with self._lock:
            p = self._pending or {}
            if channels is not None:
                p["channels"] = int(channels)
            if click_dev != "keep":
                p["click_dev"] = click_dev or None
            self._pending = p

    def snapshot(self):
        cards = [dict(id=f"plughw:{i},0", name=name) for i, _sid, name in alsa.list_audio_cards()]
        return dict(device=self.device, channels=self.channels, click_dev=self.click_dev, cards=cards,
                    aux_ok=self.channels >= 4, device_ok=self.click is not None)

    def available(self, route):
        return route == "main" or (route == "aux" and self.channels >= 4) or (route == "device" and self.click is not None)

    # ------------------------------------------------------------ render side
    def _apply(self):
        with self._lock:
            p, self._pending = self._pending, None
        if not p:
            return
        if "channels" in p and p["channels"] != self.channels:
            old = self.pcm
            try:
                new = alsa.PCM(self.device, SR, p["channels"], int(self.latency_ms * 1000))
            except alsa.AlsaError as e:
                self.emit("error", msg=f"{p['channels']}-channel audio isn't available on {self.device}: {e}")
            else:
                old.close()
                self.pcm, self.channels = new, p["channels"]
                self._int = np.zeros((BLOCK, self.channels), np.int16)
        if "click_dev" in p and p["click_dev"] != self.click_dev:
            if self.click:
                self.click.close()
                self.click = None
            self.click_dev = None
            if p["click_dev"]:
                try:
                    self.click = ClickDevice(p["click_dev"])
                    self.click_dev = p["click_dev"]
                except alsa.AlsaError as e:
                    self.emit("error", msg=f"Click device: {e}")
        try:
            config.save(audio_channels=self.channels if self.channels != 2 else None, click_dev=self.click_dev)
        except OSError:
            pass
        self.emit("audio", **self.snapshot())

    def write(self, main, click=None, route="main"):
        """main: (n, 2) float block. click: (n,) float32 or None. Writes one block to the hardware."""
        if self._pending:
            self._apply()
        if not self.available(route):
            route = "main"                  # asked-for output missing: better audible than silent
        n = main.shape[0]
        if self._int.shape[0] != n:
            self._int = np.zeros((n, self.channels), np.int16)
        mix = main
        if click is not None and route == "main":
            mix = main + click[:, None]
        buf = self._int
        buf[:, :2] = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
        if self.channels > 2:
            buf[:, 2:] = 0
            if click is not None and route == "aux":
                buf[:, 2] = buf[:, 3] = (np.clip(click, -1.0, 1.0) * 32767.0).astype(np.int16)
        if self.click is not None and route == "device":
            blk = np.zeros((n, 2), np.int16)
            if click is not None:
                blk[:, 0] = blk[:, 1] = (np.clip(click, -1.0, 1.0) * 32767.0).astype(np.int16)
            self.click.push(blk)
        self.pcm.write(np.ascontiguousarray(buf))

    def close(self):
        if self.click:
            self.click.close()
        self.pcm.close()
