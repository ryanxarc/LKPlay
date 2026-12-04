# lkplay: Launchkey instrument for Linux

![lkplay main screen](docs/screenshots/main.png)

**Overview PDF:** [docs/lkplay_overview.pdf](docs/lkplay_overview.pdf) (what it is, why it was built, lessons, middle C and transposing).

## Install (Linux)
1. Go to the [latest release](../../releases/latest) and download `lkplay-<version>-linux-x64.tar.gz`.
2. Unpack it and run the installer:

       tar xzf lkplay-*-linux-x64.tar.gz
       cd lkplay
       ./install.sh

3. Open **lkplay** from your applications menu. The GUI opens in its own window.

If you hear crackling, the audio buffer is too small for your system: edit
`~/.local/share/lkplay/start.sh` and raise `LKPLAY_LATENCY` (default 80). To remove it: `./uninstall.sh`
(your saved songs and settings in `~/.config/lkplay` are kept). Linux only: it talks to ALSA directly.

## Screenshots

**Load any MIDI file as a lesson.** Each part (right hand, left hand, bass, drums) can be played by you or by lkplay.

![Loading a MIDI file](docs/screenshots/lesson-load.png)

**Falling notes** line up with the key to play. The note window in the upper right names what you are holding.

![Falling notes](docs/screenshots/lesson-falling-notes.png)

**3D highway**, like a rhythm game.

![3D highway](docs/screenshots/lesson-3d-highway.png)

**Chords, left and right**, for learning shapes.

![Chords view](docs/screenshots/lesson-chords.png)

**Song too low or too high for your keys?** Fit to my keyboard shifts the whole song (middle C is C4).

![Before and after Fit to my keyboard](docs/screenshots/reach-before.png) ![After](docs/screenshots/reach-after.png)

**Coming soon:** drag and drop sounds onto the drum pads.

## Running from source

Needs only Python 3 + numpy + scipy. Talks to ALSA directly (libasound). The GUI is a local web page
served by the app itself (stdlib only), so there is nothing else to install.

    python3 -m lkplay run                 # play! opens the GUI in your browser (http://127.0.0.1:8765)
    python3 -m lkplay run --no-midi       # GUI + computer keyboard only (no Launchkey needed)
    python3 -m lkplay run --audio plughw:1,0 --midi hw:5,0,0 --daw-midi hw:5,0,1
    python3 -m lkplay list                # audio cards, MIDI ports, all sounds and kits
    python3 -m lkplay monitor             # print raw MIDI from the Launchkey
    python3 -m lkplay render demo.wav     # every sound as a chord (no hardware needed)
    python3 -m lkplay beat beat.wav       # a groove on every drum kit (no hardware needed)
    python3 -m lkplay install generaluser-gs   # download an instrument from the terminal (or a link / file path)
    python3 -m lkplay check-links         # test every Instrument Store download link from this computer

## What does what
- **Keys** play the current sound (47 sounds: Pad, Keys, Piano, Lead, Bass, SFX).
- **Pads** play the drum kit (808 Classic, 909 Punch, Lo-Fi Dust). Hats choke each other. Pads flash white on hit.
- **Knobs 1-8**: Cutoff, Resonance, Attack, Release, Chorus, Delay, Reverb, Volume.
- **Wheels / pedal**: pitch +-2 st, mod = vibrato + filter, sustain.
- **GUI**: browse and search sounds, change kits, drag knobs, click pads/keys. It mirrors the hardware live.
  Computer keys A S D F... play notes, Z/X octave, Up/Down browse sounds.
- **Controller...** button: pick a job (next/previous sound, category, kit), press Learn, press any Launchkey button.
  Saved in ~/.config/lkplay/controls.json.

## Keyboards (v4)
**Keyboards...** in the header lists every MIDI keyboard lkplay can see (plug one in any time, it appears within ~2 seconds;
pull one out and it's dropped cleanly). Each non-Launchkey device has a role, saved by device name:
- **Play**: keys play the current sound; pads on MIDI channel 10 play drums (Akai MPK mini pads work as-is); knobs 1-8 work on CC 21-28 or CC 70-77; wheels and sustain work.
- **Trigger**: every key and pad hits a drum pad. This is the base for sample pads.
- **Off**: ignored. The dot next to a device blinks when it sends MIDI.

Devices get readable names and a type tag (Keyboard, Looper, Interface) instead of the raw port name, e.g. "Akai MPK mini 3",
"Boss RC-505 mkII", "MOTU M4 (5-pin MIDI)". Click a name to give it your own (saved in `config.json` as `midi_names`; clear the box
to go back to the automatic name). Loopers and audio interfaces start on **Off** so their MIDI ports can't play stray notes; a role you
pick always wins. System ports like Midi Through are hidden. To teach lkplay a new device, add it to `describe()` in `inputs.py`.

## Metronome (v5)
The strip under the sound banner: beat lamps (red = beat 1), BPM box with -/+, **Tap**, **Start/Stop**. **Click...** opens the settings
(beats per bar, wood/beep/tick, accent, volume, where the click goes). The click is sample-accurate and never shows up in the meters.
Four new learnable Controller jobs: Metronome on/off, Tap tempo, Tempo +1, Tempo -1.

Where the click goes (the M4's headphone jack only mirrors outs 1-2, which is also what feeds the RC-505):
- **Main mix**: simplest; the click also reaches whatever is plugged into outs 1-2.
- **Outs 3-4 only**: set "Main audio channels" to 4 first. Plug a headphone amp or small speaker into the M4's line outs 3-4.
- **Separate device**: pick another sound card (PC headphone jack, USB headphones) as the click device.
Also on the command line: `--channels 4`, `--click-audio plughw:0,0`. The clock already counts 24 ticks per beat for the looper / MIDI clock later.

## Looper sync (v5.5)

lkplay and a looper (the Boss RC-505 mkII, over USB) can share one tempo. Open the metronome drawer, "Looper sync":

- **Automatic** (default): if the looper is plugged in lkplay follows its clock, otherwise sync is off. Learning mode always makes lkplay the boss (`sync.force_boss(True)`).
- **lkplay is the boss**: lkplay sends MIDI Start, 24 clock ticks per beat, and Stop. Pressing Start in lkplay also starts the 505 (its All Start).
- **Follow the looper**: lkplay takes its tempo from the 505 (averaged over four beats and smoothed) and gently phase-locks its beat to the 505's, never skipping a tick. Manual BPM changes fight it while locked.
- **Clock offset (ms)**: the clock sent out is already delayed by the audio output latency so the 505 hears click and loop together; nudge this by ear.

On the 505: MENU > MIDI > SYNC CLOCK = AUTO makes it follow lkplay; SYNC OUT on makes it send clock to lkplay. Note the click on the main mix gets recorded into loops, so route it to outs 3-4 or a separate device (Metronome drawer).

If you press Stop in lkplay while following, it stays stopped even though the looper keeps sending clock and Start; it listens to the looper again after the looper itself stops or you press Start.

**Beat 1 button** (next to Tap): MIDI clock has no bar position, so if the click's 1 is not on your loop's first beat, tap Beat 1 on the loop's downbeat while it plays. lkplay moves its bar count to the nearest beat (no clicks or clock ticks skipped). A new Start resets it.

Code: `sync.py` (modes, clock out, follow/phase lock), `MidiParser(realtime=True)` in `alsa.py`, hooks `on_start`/`on_stop`/`trim` in `clock.py`. Tests: `tests/test_sync.py`. Only tested with fake ports so far.

## Lessons (v6)

Header > **Lesson...** opens the falling-notes screen. Load any Standard MIDI File (.mid, type 0 or 1; it is also kept in `~/.config/lkplay/lessons/` so you can pick it again later).

- **Per track you choose:** *You play* (the notes fall toward the keys and are judged), *lkplay plays* (it plays that part for you, e.g. the left hand) or *Off*.
- **Play along:** time runs; notes you miss turn red; the gauge and text say whether you are **rushing** (early) or **dragging** (late), judged on your last 8 notes and corrected for the audio output latency. The last loop pass is shown for comparison.
- **Wait for me:** time freezes at each note or chord until you play it (playing a touch early never stops time).
- **Show > 3D highway:** the same falling notes on a perspective road that narrows toward the horizon, each note a lane over its key, with a bright cap where it meets the keys.
- **Chord window:** top right of the screen (main and lesson): the chord name and notes of the keys you are holding right now (`App.held`, only keys a person plays, not lkplay's backing notes). It lingers dimmed for a moment after you let go.
- **Show > Chords, left and right:** two lanes (left hand, right hand) of chord blocks named like Am, G/B, Cmaj7, with the target keys marked on the keyboard. Names are a best guess (`chords.py`); the notes are listed under each name and judging still checks every note.
- **Reach:** the lesson says when notes you play are off the ends of your keyboard (assumed C3 to C6, a Launchkey 37; `KEY_LOW/KEY_HIGH` in `lesson.py`) and **Fit to my keyboard** moves the whole song by whole octaves so your part fits. **Transpose** does it by hand (-12/-1/+1/+12, limit 3 octaves); the part lkplay plays moves with it so the harmony stays right. The Launchkey's own octave buttons work too, since lessons go by the note you actually play.
- **Speed** 25-150%, **loop** a range of bars, **count-in** one bar, click track on/off, pause, drag the position bar to jump.
- Your keys count whether they come from a MIDI keyboard or the computer keyboard.
- While a lesson runs lkplay is the clock boss (the RC-505 follows it); closing the screen stops the lesson and gives the metronome its old tempo back.
- Limits: the file's first tempo is used throughout (a notice shows if it changes tempo); drum tracks can be heard but are not judged.

Code: `smf.py` (file reader), `chords.py` (chord names + hand split), `lesson.py` (engine, runs off the audio thread and reads the clock; `Clock` gained `start(at)`, `seek`, `hold`, `mute`), tests `test_smf.py`, `test_lesson.py`.

## Instrument Store (v3)
Click **Instrument Store** in the header or the left list. Search, press Install, and the instrument appears
in the normal lists: sampled pianos, vibes, bass and horns under their categories, and drum kits under Kits.
Pads relabel for each kit (the Jazz and Brush kits get Ride Bell, Side Stick, Hat Pedal, Swirl and so on).
- Real recorded instruments, played from SoundFont 2 (.sf2) files. SF3 (compressed) files aren't supported.
- Downloads land in ~/.local/share/lkplay/instruments/. Remove them from the store screen.
- "Add a file" takes a .sf2 (or a .zip/.tar/.7z holding one) from your computer, "Add from a link" takes a direct URL.
- .7z downloads need 7-Zip: sudo apt install p7zip-full
- The catalog lives in lkplay/catalog.json (id, name, kind, urls, license, credit); add your own entries there.

Pad layout for the built-in synth kits (top row, then bottom row, left to right):
Crash, Ride, Tom Hi, Tom Mid, Tom Lo, Conga, Shaker, Cowbell / Kick, Snare, Clap, Rim, Closed Hat, Open Hat, Kick 2, Sub 808

## Tests
    python3 -m pytest tests
