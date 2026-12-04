"""Standard MIDI File reader, just enough for lessons: notes with their position in beats, per track.

Positions are in quarter-note beats (tick / ticks-per-quarter). Tempo changes are not applied to the
note positions (a lesson plays at one tempo, the song's first); they are only counted so the screen can say so.
"""
import struct

MAX_BYTES = 20 * 1024 * 1024


class SmfError(ValueError):
    pass


class Track:
    def __init__(self, index, name):
        self.index = index
        self.name = name
        self.notes = []                  # (start_beat, dur_beats, pitch, vel, channel), sorted by start
        self.channels = set()

    @property
    def is_drums(self):
        return bool(self.channels) and self.channels == {9}

    def info(self):
        pitches = [n[2] for n in self.notes]
        return dict(i=self.index, name=self.name or f"Track {self.index + 1}", count=len(self.notes),
                    low=min(pitches), high=max(pitches), drums=self.is_drums,
                    channel=(sorted(self.channels)[0] + 1) if self.channels else None)


class Song:
    def __init__(self):
        self.ppq = 480
        self.bpm = 120.0
        self.numerator, self.denominator = 4, 4
        self.tempo_changes = 0
        self.tracks = []                 # only tracks that have notes
        self.length = 0.0                # beats, end of the last note

    @property
    def bar_beats(self):
        return self.numerator * 4.0 / self.denominator

    def info(self):
        return dict(bpm=round(self.bpm, 2), numerator=self.numerator, denominator=self.denominator,
                    bar_beats=self.bar_beats, length=round(self.length, 3), tempo_changes=self.tempo_changes,
                    tracks=[t.info() for t in self.tracks])


def _vlq(d, p):
    v = 0
    for _ in range(4):
        if p >= len(d):
            raise SmfError("file ends in the middle of an event")
        b = d[p]
        p += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, p
    raise SmfError("bad delta time")


def parse(data):
    data = bytes(data)
    if len(data) > MAX_BYTES:
        raise SmfError("MIDI file is too large")
    if data[:4] != b"MThd" or len(data) < 14:
        raise SmfError("not a MIDI file (no MThd header)")
    hlen, = struct.unpack(">I", data[4:8])
    fmt, ntrks, div = struct.unpack(">HHH", data[8:14])
    if fmt not in (0, 1):
        raise SmfError(f"MIDI format {fmt} isn't supported (use a type 0 or 1 file)")
    if div & 0x8000 or div == 0:
        raise SmfError("this MIDI file uses SMPTE timing, which isn't supported")
    song = Song()
    song.ppq = div
    first_tempo = None
    first_sig = None
    p = 8 + hlen
    index = 0
    for _ in range(ntrks):
        if data[p:p + 4] != b"MTrk":
            break                                           # trailing junk: keep what we have
        n, = struct.unpack(">I", data[p + 4:p + 8])
        body = data[p + 8:p + 8 + n]
        p += 8 + n
        trk = _read_track(body, index, song)
        index += 1
        if trk.notes:
            song.tracks.append(trk)
        first_tempo = first_tempo if first_tempo is not None else trk.first_tempo
        first_sig = first_sig if first_sig is not None else trk.first_sig
    if not song.tracks:
        raise SmfError("this MIDI file has no notes")
    song.tempo_changes = max(0, song.tempo_changes - 1)       # the first tempo is the song's tempo, only the rest are changes
    if first_tempo:
        song.bpm = 60_000_000.0 / first_tempo
    if first_sig:
        song.numerator, song.denominator = first_sig
    song.length = max(s + d for t in song.tracks for s, d, *_ in t.notes)
    return song


def _read_track(d, index, song):
    trk = Track(index, "")
    trk.first_tempo = None
    trk.first_sig = None
    tick, p, status = 0, 0, 0
    open_notes = {}                                         # (channel, pitch) -> [(start_tick, vel)]
    tempos = 0
    while p < len(d):
        delta, p = _vlq(d, p)
        tick += delta
        if p >= len(d):
            break
        b = d[p]
        if b == 0xFF:                                       # meta
            if p + 1 >= len(d):
                break
            typ = d[p + 1]
            ln, p = _vlq(d, p + 2)
            m = d[p:p + ln]
            p += ln
            if typ == 0x03 and not trk.name:
                trk.name = m.decode("latin-1", "replace").strip()
            elif typ == 0x51 and len(m) == 3:
                tempos += 1
                if trk.first_tempo is None:
                    trk.first_tempo = (m[0] << 16) | (m[1] << 8) | m[2]
            elif typ == 0x58 and len(m) >= 2 and trk.first_sig is None:
                trk.first_sig = (max(1, m[0]), 1 << min(m[1], 6))
            elif typ == 0x2F:
                break
            continue
        if b in (0xF0, 0xF7):                               # sysex
            ln, p = _vlq(d, p + 1)
            p += ln
            continue
        if b & 0x80:
            status = b
            p += 1
        elif not status:
            raise SmfError("bad MIDI data (running status with no status)")
        kind, ch = status & 0xF0, status & 0x0F
        size = 1 if kind in (0xC0, 0xD0) else 2
        args = d[p:p + size]
        p += size
        if len(args) < size:
            break
        if kind == 0x90 and args[1] > 0:
            open_notes.setdefault((ch, args[0]), []).append((tick, args[1]))
        elif kind == 0x80 or (kind == 0x90 and args[1] == 0):
            q = open_notes.get((ch, args[0]))
            if q:
                st, vel = q.pop(0)
                trk.notes.append((st, tick - st, args[0], vel, ch))
    for (ch, pitch), q in open_notes.items():               # notes never released: end them with the track
        for st, vel in q:
            trk.notes.append((st, max(1, tick - st), pitch, vel, ch))
    ppq = float(song.ppq)
    trk.notes = sorted(((s / ppq, max(dur, 1) / ppq, pitch, vel, ch) for s, dur, pitch, vel, ch in trk.notes))
    trk.channels = {n[4] for n in trk.notes}
    song.tempo_changes += tempos
    return trk
