---
name: private-replay
description: Turn a recorded group video call (a Zoom cloud recording or any MP4) into a replay that is safe to share with members. Blurs attendees' faces while hosts stay sharp, mutes attendee names and personal details on the spoken word, blurs emails, phone numbers, keys and secret links on shared screens in small boxes, trims dead air, and builds chapter times and an FAQ from the call chat. Use when someone wants to share, post or publish a call recording or webinar replay, blur attendees, protect privacy in a zoom recording, clean up a recording, or make chapters or an FAQ for a replay.
---

# Private replay

You are the editor. The scripts do the video work. Every judgment call is yours: what to mute, where
to cut, which screen text is private, the chapter titles, the FAQ. You write those as JSON files in the
work folder, and the scripts check them strictly before they use them.

Everything runs on this machine. Nothing is uploaded. Nothing is posted. The output is a file a
person checks and then posts themselves.

Set this up once per session (the folder this SKILL.md is in):

```bash
RP="<this skill's folder>/scripts/replay.py"   # then run: python3 "$RP" <command>
```

## What you need from the user

- The video file (Zoom's "shared screen with speaker view" MP4 works best).
- The hosts: the people who may be seen and named. Ask if you don't know. Use words from their Zoom
  display names, like `"Alex,Jordan Rivera"`. Prefer first names of 3+ letters. Don't use a common
  surname an attendee might share: a host word that matches an attendee keeps that attendee sharp.
- Optional: Zoom's transcript VTT (audio transcript or closed captions). Without it, whisper makes one.
- Optional: Zoom's chat file, for the FAQ.
- Optional: anything they already know is private ("a client named X came up").

## Steps

### 1. Check the tools

```bash
python3 "$RP" doctor
```

If anything is missing, show the user the fix lines it prints and stop. The build refuses to run
without OCR, whisper and ffmpeg, because a weaker privacy pass is worse than no replay.

### 2. Start a work folder

```bash
python3 "$RP" init --video call.mp4 --hosts "Alex,Jordan Rivera" --out ~/replays/2026-01-15 \
        [--vtt transcript.vtt] [--chat chat.txt] [--team-words "Acme"]
```

`--team-words`: words in the display names of team members who aren't hosts, so their chat links
count as trusted. They are still blurred on camera unless they are hosts.

This writes `transcript.txt`: one line per caption, `id | start_s | end_s | speaker | text`. Keep the
work folder out of any git repo. It holds the raw call.

### 3. Write plan.json

Read all of `transcript.txt` (in chunks if it is long). Then write `plan.json`:

```json
{
  "start_line": 4,
  "end_line": 612,
  "mutes": [
    {"line": 57, "words": "Sam", "kind": "name", "what": "attendee greeted by name"},
    {"line": 230, "words": "Bright Bakery", "kind": "business", "what": "attendee's business"}
  ],
  "attendee_shares": [{"from_line": 300, "to_line": 341, "who": "an attendee"}],
  "private_screens": [{"from_line": 410, "to_line": 422, "what": "host's real inbox", "blur": "boxes"}],
  "screen_flags": ["Bright Bakery"],
  "hold": false,
  "hold_reason": "",
  "notes": ""
}
```

The rules:

- **start_line / end_line.** Start just before the session really begins: skip the lobby, mic checks,
  waiting for people, small talk before the welcome. End just after the last useful content and the
  sign-off. Keep the teaching and the Q&A. Cut only dead air, "can everyone leave", people saying bye,
  and unrelated chat after the sign-off. Ranges may use `from`/`to` in seconds (or "m:ss") instead of
  line ids.
- **mutes.** Every line between start and end that would expose an attendee if heard: their name said
  aloud (read out from chat, greeted, thanked, called on), their email, phone, address, website or
  business name tied to them, money about their business, their clients' or employees' names, health,
  family or personal situations, passwords, keys, login codes. A transcript speaker label doesn't
  count, nobody hears it. Hosts' own names and the hosts' public info are fine. A host's own numbers
  that are part of the teaching are fine.
  - `words` = the exact private words, copied as they appear in that line. For a name, just the name
    ("Sam" or "Casey Van Doren"), not the sentence. The script rejects words that aren't in the line.
  - `kind` is one of `name, contact, money, client, secret, personal, business, other`. Only `name`
    mutes are tightened to the spoken word. Every other kind mutes the whole caption line, on purpose.
  - A name split across two lines needs a mute on each line.
- **attendee_shares.** Ranges where an attendee shares their own screen ("can you see my screen", a
  host says "I can see your screen", they walk through their own account). The whole picture is
  blurred for those ranges.
- **private_screens.** Ranges where a host shows something private (a real inbox, real customer
  records). `"blur": "boxes"` marks those readings `[PRIVATE]` in screen.txt so you flag every personal
  item there. `"blur": "whole"` blurs the whole picture. Not private: the hosts' own course pages,
  community pages, slides, docs and demo accounts.
- **screen_flags.** Strings you already know are private (a business or client name said on the call
  that may also show on screen). Boxed wherever OCR reads them.
- **hold.** True only if muting and blurring can't fix it: a long stretch about one attendee's
  private situation, a heated or off-color exchange. Say why. A held replay still builds but is
  marked HELD.

Check it before building: `python3 "$RP" plan-check WORK`. Fix every error it lists.

### 4. Trims (optional, ask the user)

Ask whether they want it tightened and how much. Default to the `tighter` tier. Ask whether to cut
most of the Q&A (set `"qa_mode": "cut"` under `trim` in `config.json`).

Write `trims.json`. Propose cuts of things a member watching later doesn't need:

- `dead-air`: waiting for something to load or run, silence. Cut the wait, keep the moment the result
  shows up and what's said about it.
- `fumbling`: screen share, audio, sign-in or wrong-window trouble.
- `logistics`: live-only housekeeping ("drop it in the chat", "I'll post the link", breaks, recording
  reminders, scheduling chatter).
- `small-talk`: chit-chat, banter, greetings beyond a line.
- `run-up`: long wind-ups before a point.
- `repeat`: a point already made, said again with nothing new. Keep the clearer telling.
- `tangent`: off-topic stories or detours.
- `qa-repeat`: a Q&A answer that only repeats what was already taught.
- `qa` (only when qa_mode is cut): each question and its answer as its own cut, tier `tighter`, unless
  the answer is specifically valuable to most members (a new technique, the fix for a common problem,
  a short demo of something new). Q&A during the teaching that clarifies a step stays.

Never cut: a teaching step members need to follow along, an instruction or prompt to type, a demo's
result, a Q&A answer that teaches something new (in keep mode), homework or next steps, the opening
framing, or anything you're unsure about. No cut starts in the first 120 seconds of the replay (the
script drops those). Each cut is at least 4 seconds.

```json
{"cuts": [
  {"from_line": 88, "to_line": 95, "kind": "fumbling", "tier": "safe",
   "why": "screen share trouble", "first_words": "can you see my"},
  {"from": 1204.5, "to": 1251.0, "kind": "dead-air", "tier": "tighter",
   "why": "waiting for the page to generate", "first_words": "(silence)"}
]}
```

`from_line`/`to_line` removes those whole lines (up to where the next line starts). `from`/`to` in
seconds must sit on line boundaries (a line's start or end second from transcript.txt), which is how
you cut a silent wait between two lines. Tiers: `safe` = nobody would miss it, `tighter` = clearly
better without it, `tightest` = aggressive but still fine.

Then run `python3 "$RP" trim WORK` and read `trim-review.txt`. It shows each cut with the removed lines and the
kept lines on each side. **Now be the skeptic.** Reject a cut if removing it loses any of:

- a teaching step, instruction, prompt, setting or click members need,
- a Q&A answer that teaches something new (in qa cut mode: one that is specifically valuable),
- a demo's result (what came out, whether it worked),
- homework, next steps, where to find things,
- context the next kept line depends on (the join would make no sense),

or if it starts or ends mid-sentence. When unsure, reject. Add `"approved": true` or `false` and a
short `"skeptic"` reason to every cut in trims.json. Cuts without a verdict don't apply. Run
`python3 "$RP" trim WORK` again to see what applies. If the cuts would remove more than 45% of the replay (65% in
qa cut mode), only the `safe` ones apply.

If the user later asks for exact cuts ("cut 12:10 to 13:40"), put them in a JSON list and run
`python3 "$RP" trim WORK --hand cuts.json`. Hand cuts use replay-full.mp4 times and always apply.

### 5. Build

```bash
python3 "$RP" build WORK
```

The first run reads Zoom's name labels and the shared screen, then stops with exit code 3 and
`WAITING`. Read `screen.txt`: OCR readings of the shared screen, showing only text that is new since
the last few readings. OCR text is messy. Flag only things that need a small box:

- an email address that isn't the hosts' own or public,
- a phone number,
- an API key, token, password, login or 2FA code, or a share, invite or access link with a secret in it
  (`?key=`, `?sk=`, `token=`, a long random path),
- card or bank numbers, a street address,
- in `[PRIVATE]` rows: every personal item (names, emails, amounts, customer details).

Never flag: names on the hosts' own community, course or chat pages, app and menu text, the hosts'
names, demo data, headings, course text, money figures in the teaching, plain website addresses.
Emails, phones, keys and secret links are already caught by patterns, so flagging them is a backup.

```json
{"flags": [{"ids": [41], "text": "docs.example.test/share/Ab12Cd?sk=Zx81kLmQ", "why": "share link with a key"}]}
```

`text` must be copied as it appears in that reading (part of an item is fine). A flagged text is
boxed wherever OCR reads it in the replay. `{"flags": []}` is fine when nothing needs a box. Then run
`python3 "$RP" build WORK` again. Finished steps are cached, so a re-run only redoes what changed.

The build then: tightens name mutes to the spoken word with whisper, encodes `replay-full.mp4` (all
privacy edits, untrimmed), cuts `replay.mp4` (the trims, with short audio fades at each join), draws
blur sheets, and runs QA. QA checks: no attendee name readable on a blurred tile, no boxed text
readable, every mute silent, the picture not squished, replay.mp4 the expected length, and sound in
its first 5 seconds. Any failure, or `hold` in the plan, prints **HELD, do not post** and exits 1.

### 6. Look at the blur sheets yourself

Open every `blurqa/sheetNN.jpg` (or a spread across them on a long call: first, last and every
few in between). Left is the original frame with the blurred area outlined in red. Right is the final
frame. Check that:

- every attendee face that shows is blurred, and no host is,
- boxes cover the private text and nothing else of note (no big boxes over teaching content),
- nothing private on screen is left without a box.

Also grab a few frames of `replay.mp4` with ffmpeg from stretches with no blur at all (attendee
cameras can be missed if Zoom never shows their name label). If something is wrong, fix plan.json or
screen.json and build again. Tell the user what you checked and what you couldn't.

### 7. Chapters

```bash
python3 "$RP" chapters WORK
```

This writes `replay-lines.txt`: the lines that survive the trims, `T<id> | time in replay.mp4 | speaker
| text`. Pick chapter starts a viewer would use to jump around: about one every 3 to 8 minutes, each at
the line where that part really starts. Mark demos "Demo: ..." and question time "Q&A: <what was
asked>". Titles: plain words someone would search for, under 12 words, no dashes, no emoji, no
attendee names.

```json
{"chapters": [{"line": 0, "title": "Welcome and what we're building"}, {"line": 37, "title": "Demo: setting up the form"}]}
```

`line` is the number after T. Then `python3 "$RP" chapters WORK --apply`. Times come from the code, not from
you: the first chapter is 0:00, starts are at least 60 seconds apart, and the result is
`chapters.md`, ready for a YouTube description.

### 8. FAQ from the chat (if there is a chat file)

Read `chat-lines.txt` (`C<id> | time | sender | message`) and `replay-lines.txt`. Write `faq.json`:

1. **links**: every useful link a host or team member posted in the chat. The url exactly as it
   appears in the chat, and a short label saying what it is (plus any "sign in first" tip they gave).
   Skip duplicates, meeting links, and links an attendee posted.
2. **questions**: questions members asked in the chat that the team answered (in the chat or out
   loud), and that others would want answered too. Merge repeats. Rewrite each question in plain
   words with no names. The answer is what the team actually said, short and plain. Never add facts
   that are not in the chat or transcript. `refs` = the chat ids (`C3`) and transcript ids (`T12`)
   that hold the question and the answer. Skip one member's own account problem, thanks and hellos.

No attendee names or businesses anywhere, no dashes, no emoji. Up to 15 questions, most useful first.

```json
{"links": [{"url": "https://example.com/setup-guide", "label": "Setup guide (sign in first)"}],
 "questions": [{"q": "Is the extension free?", "a": "Yes, it comes with the plan.", "refs": ["C0", "C1"]}]}
```

Then `python3 "$RP" faq-check WORK`. It drops anything that fails a check and lists why (exit code 2). Fix and
re-run until nothing is dropped. Output: `faq.md` and `faq.html`.

### 9. Hand it over

Tell the user, plainly:

- where `replay.mp4`, `chapters.md`, `faq.md` and the blur sheets are,
- the QA result from `qa.txt`, and HELD reasons if any,
- what was muted, blurred and cut, in numbers,
- what you checked by eye and what you could not check,
- that **a person must watch it before posting**: every blur sheet, the first minute, a few mutes,
  a few joins, and a skim of the shared screen. The tool lowers the risk. It doesn't remove it.

Never upload or post the replay yourself.

## Files in the work folder

| File | Who writes it | What |
|---|---|---|
| `config.json` | init, then the user | hosts, team words, safe text, trim tier and mode |
| `transcript.txt`, `cues.json` | init | numbered caption lines |
| `chat-lines.txt` | init | numbered chat messages |
| `plan.json` | you | start, end, mutes, shares, private screens, hold |
| `trims.json`, `trim-review.txt` | you, then trim | proposed cuts with skeptic verdicts |
| `screen.txt`, `screen.json` | build, then you | OCR readings, then your flags |
| `labels.json`, `mask.json`, `state.json` | build | what was read and blurred, the cache |
| `replay-full.mp4`, `replay.mp4` | build | the privacy-edited cut, then the trimmed replay |
| `blurqa/` | build | blur sheets + index.txt |
| `qa.txt` | build | the verdict |
| `replay-lines.txt`, `chapters.json`, `chapters.md` | chapters, you | chapter list |
| `faq.json`, `faq.md`, `faq.html` | you, faq-check | the chat FAQ |

Exit codes: 0 ok, 1 HELD, 2 a JSON file needs fixing (the message lists every problem), 3 waiting for
your screen.json, 4 missing tools.

Examples with made-up data are in `examples/`.
