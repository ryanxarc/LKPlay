"""Chord names from MIDI notes, and grouping a song's notes into left / right hand chord blocks.

Naming is a best guess: an exact match against common chord shapes, preferring the bass note as the root
(otherwise a slash chord like G/B). Anything else falls back to plain note names, so a label is never wrong
about WHICH notes to press, only possibly fancy about what to call them.
"""
NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
SHAPES = [                                   # (intervals, suffix), simplest first
    ((0, 4, 7), ""), ((0, 3, 7), "m"), ((0, 7), "5"), ((0, 4, 7, 10), "7"), ((0, 4, 7, 11), "maj7"), ((0, 3, 7, 10), "m7"),
    ((0, 3, 6), "dim"), ((0, 4, 8), "aug"), ((0, 2, 7), "sus2"), ((0, 5, 7), "sus4"), ((0, 4, 7, 9), "6"), ((0, 3, 7, 9), "m6"),
    ((0, 3, 6, 10), "m7b5"), ((0, 3, 6, 9), "dim7"), ((0, 2, 4, 7), "add9"), ((0, 2, 3, 7), "madd9"), ((0, 5, 7, 10), "7sus4"),
    ((0, 3, 7, 11), "mMaj7"), ((0, 2, 4, 7, 10), "9"), ((0, 2, 4, 7, 11), "maj9"), ((0, 2, 3, 7, 10), "m9"),
    ((0, 4, 8, 10), "7#5"), ((0, 4, 6, 10), "7b5"), ((0, 1, 4, 7, 10), "7b9"),
]
SPLIT = 60                                   # a single-track song: below middle C is the left hand
CHORD_GAP = 0.06                             # notes this close (in beats) are struck together


def note_name(p):
    return NAMES[p % 12]


def name(pitches):
    """Chord name for a set of MIDI pitches, e.g. [48, 52, 55] -> "C"."""
    ps = sorted(set(int(p) for p in pitches))
    if not ps:
        return ""
    pcs = {p % 12 for p in ps}
    bass = ps[0] % 12
    if len(pcs) == 1:
        return note_name(ps[0])
    found = []
    for root in sorted(pcs, key=lambda r: (r != bass, r)):
        iv = tuple(sorted((pc - root) % 12 for pc in pcs))
        for shape, suffix in SHAPES:
            if iv == shape:
                found.append((root, suffix))
                break
        if found and found[0][0] == bass:
            break
    if found:
        root, suffix = found[0]
        return NAMES[root] + suffix + (("/" + NAMES[bass]) if root != bass else "")
    return "-".join(note_name(p) for p in ps)            # no clear chord: just say the notes, low to high


def hands(tracks):
    """track index -> "L" / "R" / None (None: a single track, split note by note at middle C).

    `tracks` is [(index, name, mean_pitch)] for the melodic tracks."""
    out = {}
    if len(tracks) == 1:
        out[tracks[0][0]] = None
        return out
    byname = {}
    for i, nm, _ in tracks:
        n = (nm or "").lower()
        if "left" in n or n in ("l", "lh") or "bass" in n:
            byname[i] = "L"
        elif "right" in n or n in ("r", "rh"):
            byname[i] = "R"
    order = sorted(tracks, key=lambda t: t[2])
    half = len(order) / 2.0
    for k, (i, _, _) in enumerate(order):
        out[i] = byname.get(i, "L" if k < half else "R")
    return out


def blocks(all_notes, hand_of):
    """all_notes: [(start, dur, pitch, vel, track)] indexed by note id. Returns chord blocks, sorted by start:
    dict(s, d, h, n, ids, p) - start, length (never runs into the next chord of the same hand), hand, name, note ids, pitches."""
    per = {"L": [], "R": []}
    for i, (s, d, p, v, t) in enumerate(all_notes):
        h = hand_of.get(t)
        if h is None:
            h = "L" if p < SPLIT else "R"
        per[h].append((s, d, p, i))
    out = []
    for h, notes in per.items():
        notes.sort()
        groups = []
        for s, d, p, i in notes:
            if groups and s - groups[-1][0] <= CHORD_GAP:
                groups[-1][1].append((d, p, i))
            else:
                groups.append((s, [(d, p, i)]))
        for k, (s, ns) in enumerate(groups):
            d = max(x[0] for x in ns)
            if k + 1 < len(groups):
                d = min(d, groups[k + 1][0] - s)
            ps = [x[1] for x in ns]
            out.append(dict(s=round(s, 4), d=round(max(d, 0.05), 4), h=h, n=name(ps), ids=[x[2] for x in ns], p=sorted(set(ps))))
    out.sort(key=lambda b: (b["s"], b["h"]))
    return out
