# private-replay

A Claude Code skill that turns a recorded group video call into a replay you can share with members
without exposing the people who attended.

- Attendees' faces are blurred. Hosts stay sharp.
- Attendee names and personal details are muted on the spoken word, not the whole sentence.
- Emails, phone numbers, API keys, passwords and secret share links on a shared screen get small blur
  boxes while they're on screen. Never a whole-screen blur unless an attendee shares their own screen.
- Dead air, fumbling and repeats can be trimmed, with a skeptic pass that keeps every teaching step.
- Chapter times and an FAQ built from the call chat.

It works on a Zoom cloud recording ("shared screen with speaker view") or any MP4. Everything runs on
your machine. Nothing is uploaded, nothing is posted.

## How it works

Your Claude Code session is the editor. It reads the transcript and decides what to mute, where to
cut, which screen text is private, the chapter titles and the FAQ. It writes those decisions as small
JSON files. The scripts check every decision strictly (line ids exist, muted words are really in that
line, FAQ links were really posted by a host, no attendee names in titles) and then do the video
work with ffmpeg, local OCR and local whisper.

There are no API keys and no model calls in the scripts.

## Install

As a plugin:

```
/plugin marketplace add zakkonanz-creator/private-replay
/plugin install private-replay@private-replay
```

Or copy the skill folder by hand:

```bash
cp -r skills/private-replay ~/.claude/skills/
```

Then ask Claude something like "make a shareable replay of this Zoom recording, hosts are Alex and
Jordan" and point it at the file.

## Requirements

- Python 3.9+ with `pillow` and `numpy`
- `ffmpeg` and `ffprobe`
- OCR: macOS uses Apple's Vision framework (needs `swiftc`, from the Xcode command line tools).
  Linux uses RapidOCR: `python3 -m pip install --user rapidocr onnxruntime`
- whisper.cpp: `whisper-cli` (macOS: `brew install whisper-cpp`) or the `pywhispercpp` Python module,
  plus a model file, by default `~/.cache/whisper.cpp/ggml-small.en.bin`:

```bash
mkdir -p ~/.cache/whisper.cpp && curl -L -o ~/.cache/whisper.cpp/ggml-small.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin
```

For calls in another language use a multilingual model (`ggml-small.bin`), set `whisper_model` and
`language` in the work folder's `config.json`.

Run `python3 skills/private-replay/scripts/replay.py doctor` to check. It prints the install command
for anything missing. The build refuses to run until everything is there.

## Quick start (by hand)

Claude normally runs these steps for you. To see the shape of it:

```bash
RP=skills/private-replay/scripts/replay.py
python3 "$RP" doctor
python3 "$RP" init --video call.mp4 --hosts "Alex,Jordan Rivera" --chat chat.txt --out ~/replays/call-01
# Claude reads transcript.txt and writes plan.json (and trims.json if you want it tighter)
python3 "$RP" trim ~/replays/call-01          # skeptic review of the proposed cuts
python3 "$RP" build ~/replays/call-01         # stops once so Claude can review screen.txt -> screen.json
python3 "$RP" build ~/replays/call-01         # encode, blur sheets, QA
python3 "$RP" chapters ~/replays/call-01      # Claude writes chapters.json
python3 "$RP" chapters ~/replays/call-01 --apply
python3 "$RP" faq-check ~/replays/call-01     # after Claude writes faq.json
```

The full workflow, the JSON formats and the editing rules are in
[skills/private-replay/SKILL.md](skills/private-replay/SKILL.md). Made-up examples of every JSON file
are in `skills/private-replay/examples/`.

Keep work folders out of git. They hold the raw call.

## The privacy rules, and why

- **Faces by name label.** Zoom draws each person's display name on their video. The skill reads
  those labels twice a second. An attendee whose camera fills the frame gets the whole frame blurred.
  An attendee in the small speaker tile gets just the tile blurred. Hosts are never blurred, and a
  slide is never blurred because of a face. An attendee name has to be read at least twice before it
  starts a blur, so one bad OCR read can't blur a host.
- **Unreadable tile fails closed.** If the speaker tile shows a person but the label can't be read for
  2 seconds, the tile is blurred.
- **Mute the name, not the line.** Muting whole caption lines kills 5 to 20 seconds of teaching per
  name. Whisper word timestamps find the spoken name, and only that is muted (three passes with
  shifted windows, because whisper's word times move with where the clip starts). If the word can't
  be found, the whole line stays muted. Contact details, money and personal matters always mute the
  whole line.
- **Small boxes only.** Screen text is read every 3 seconds. Emails, phones, keys, passwords and secret
  links are caught by patterns, and Claude reviews the readings for anything else. Each box is cut
  down to the matched words, and merged boxes are capped at 560x160 px, so a scrolling list can't turn
  into a screen-sized blur. Only an attendee's own screen share is blurred whole.
- **No squish.** The recording's real picture is found and scaled with its shape kept, then
  letterboxed to 1920x1080.
- **Sound from the first second.** No automatic cut in the first 2 minutes, and QA fails if the first
  5 seconds are silent or mostly muted.
- **Every blur is shown.** The blur sheets put the original frame (blurred area outlined in red) next
  to the final frame, for every blur moment, so a person can check them all.
- **QA holds, it doesn't guess.** QA re-reads the finished video: blurred tiles and boxes must not be
  readable, every mute must be silent, the picture must keep its shape, the length must match. Any
  failure marks the replay HELD.

## Known limits

- Attendees' voices stay. Only their names and personal details are muted.
- Faces are found through Zoom's name labels. In gallery view only one label position is read, and an
  attendee whose label is never readable on the main video is not blurred there. Other apps' layouts
  are not tuned.
- A host word that also matches an attendee's name (a shared first name or surname) keeps that
  attendee sharp. Choose host words with care.
- Screen text is checked every 3 seconds, so something on screen for less than that can slip through.
  Box sizes come from the character share of an OCR line, so a box can be a little off on
  proportional fonts. The box has a one-character margin each side.
- Name mutes depend on whisper hearing the name. Unusual names often fall back to the whole line.
- Long calls take a while. On a 4-minute test clip (2570x1084 Zoom recording, Apple Silicon laptop
  under load) the name labels took 14 s, the screen OCR 15 s and the encode with blur boxes about
  150 s. Plan for a build to take about as long as the call. The first `doctor` run compiles the OCR
  helper, which takes about a minute.
- At a layout change (a camera switching to a shared screen) a whole-frame blur can run half a second
  into the next shot. That errs on the safe side.
- Linux OCR (RapidOCR) has not been tested as much as macOS Vision.

**Check every blur yourself before posting.** This tool lowers the risk of exposing someone. It
doesn't remove it. Watch the start, open every blur sheet, and spot-check the mutes and the joins.

## Tests

```bash
python3 -m unittest discover -s skills/private-replay/scripts/tests
```

## License

MIT. Made by Zak Konanz.
