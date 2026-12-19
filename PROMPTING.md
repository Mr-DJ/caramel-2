# Caramel-2 Prompting & Expressiveness Guide

Caramel-2 is a **dialogue voice model**: it was trained to make written conversation sound like real people talking. It is not a narrator or a general style-transfer model. The way to get the expressive results from the official demo clips is to **write lines the way a person would actually say them, keep them short, choose the right tone, and audition takes**.

## The short version

1. **Write speech, not prose.** One to three sentences per line.
2. **Type the imperfections you want.** Hesitations (`um,`, `uh...`), trail-offs (`...`), and stutters (`I... I think so`, `Wait, wait.`) are plain text — no markup. Leave them out and the voice reads cleanly.
3. **Use pause hints where a person would breathe or think:** `<p:200>`, `<p:500>`, `<p:900>`. They are hints; exact length varies per take.
4. **Pick a tone:** `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`. This is the only emotion/style control; there is no free-form "say it angry" prompt.
5. **Punctuation is prosody.** Question marks, exclamation marks, commas, periods and ellipses all change the delivery.
6. **Spell out numbers, codes and initials** ("forty-two Maple Street", "B as in Bravo"). Digits and strings of letters are the model's weakest area.
7. **Audition takes.** The official samples are takes the authors picked by ear. Use `--all-takes` / the web checkbox "Also save every take" and listen to all four, or change `--seed`. For a final line use Best of 8 if you want more options.
8. **One line per generation.** For two voices, generate each speaker's lines separately with the chosen voice, then join them in an editor/ffmpeg. To make someone interrupt, start their line about a third of a second before the previous line ends.
9. **Do not paste chat markup.** Raw tokens like `<|tool_call|>`, `<|execute_start|>`, `<|execute_end|>`, `<|im_start|>` or `<s>` are treated as special tokens (the first three even map to the pause tokens). Only use the pause tags above if you type angle brackets.
10. **English only.** Laughs and breaths are not tagged; they come from the model when the line calls for them. Don't write stage directions like "(laughs)".

## What the model responds to (with official examples)

From the Caramel-2 release page, these are real lines used in the demo, with the trick each one shows:

| Input text | Voice / tone | What it demonstrates |
|---|---|---|
| `Honestly, you can make me say anything.` | female, normal | Clean baseline |
| `` `Wait, wait.` Can you do that with any word? `` | male, normal | Repeating a word gives an eager, natural double-take |
| `I have to tell you something. <p:500> I'm moving to Paris.` | female, normal | Medium pause shapes the words on both sides |
| `I have to tell you something. <p:900> I'm moving to Paris.` | female, normal | Longer pause before the reveal (length varies by take) |
| `Hey, Mom. Um... do you still have my old crib?` | female, normal | Hesitation + trail-off makes it hesitant and warm |
| `Um, I have to tell my mom something. Can I... can I practice on you?` | female, normal | Hesitation + stutter |
| `I can't believe you remembered.` | female, happy | Warm, smiling |
| `I can't believe you remembered.` | female, serious | Same text, completely different read |
| `Am I... am I gonna be a grandma?` (with `<p:200>` between) | female, normal | Disbelief/stutter |
| `No, but yeah, that's crazy. You're gonna be a dad.` | female, normal | Conversational filler and short fragments |
| `Damn, you're good at this.` | male, normal | Casual spoken rhythm |
| `Can I read them a bedtime story?` | female, normal | Soft question |
| `Yeah, something that'll put them both right to sleep.` | male, normal | Dry, affectionate delivery |
| `Oh... what was her name?` | female, normal | Trail-off + question |
| `Yeah. That's perfect.` | male, normal | Two short sentences with a full stop |

From the official phone-call scene (son calls his mom to say he's going to be a dad), the authors wrote **"I didn't… I didn't even get to tell him."** — repeating "I didn't" — and **Caramel added a laugh by itself**. Nothing in the text asked for the laugh. That is the kind of thing to lean into: write the emotional situation and the disfluency, not a description of the sound.

## Recipes

### A two-person phone call / scene
Write each line as its own generation, 1–3 sentences:

```
# speaker A (male)
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-male -o line01.wav "Hey, Mom. Um... do you have a second?"

# speaker B (female)
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-female --tone happy -o line02.wav "Of course I do. What's going on?"

# speaker A - the news, with a nervous stutter and a pause
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-male --all-takes -o line03.wav "I... I have to tell you something. <p:500> You're gonna be a grandma."
```

Then either join the WAVs (they are already 48 kHz 24-bit and mastered) or drop them into any editor:

```
ffmpeg -f concat -safe 0 -i list.txt -c copy conversation.wav
```
(`list.txt` has lines like `file 'line01.wav'` with absolute or relative paths.)
To make a natural interruption, place the next line in the editor so it starts ~0.3 s before the previous one finishes instead of waiting for silence.

### A bedtime story with a child's name
Use short calm sentences, `normal` or `happy`, `<p:500>` between story beats, and spell the name plainly (or write it the way it is pronounced):

```
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-female --tone happy -o story01.wav "Once upon a time, there was a very brave kid named Sam. <p:500> And Sam was not afraid of anything."
.\.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-female -o story02.wav "Well... okay. Maybe one tiny thing. <p:500> But only the dark."
```
Note: Caramel-2 only speaks English; for an unusual name, try spelling it phonetically.

### A tiny podcast / app voice / game character
- Write short spoken-style lines; use `thinking` for thoughtful hosts, `excited` for hooks, `serious` for stakes, `shout` for action callouts.
- Keep numbers spelled out: "in nineteen ninety-four", "three point five million", "call one eight hundred..."
- For an app/game, generate each line once, keep the best take (or Best of 8), and reuse the same `--seed` style you liked if you want consistency.

### Getting a specific performance
- **Want a laugh/breath?** Give the line a warm, amused context and disfluency; don't write "(laughs)". Try `happy`/`excited` and a couple of seeds.
- **Want a pause in a specific spot?** Put `<p:500>` or `<p:900>` there and audition takes; try another `--seed` if the timing misses.
- **Want a more tentative read?** Add `um,`, `uh...`, `I... I`, `Wait, wait.`, trailing `...`.
- **Want an intimate/urgent read?** Shorter lines, `normal` or `serious` tone, periods and commas; `shout` is really for projecting across distance, not emphasis.
- **Tone didn't land?** Try the same text with two seeds or the "crisp" schedule (`--schedule cosine130_185`); default `cosine125_180` is the tuned default.

## Settings that matter for quality

| Setting | Default | When to change |
|---|---|---|
| `--steps` | 16 | Keep 16 for best quality. 10 is faster for drafts. 24 costs 1.5x more for no consistent gain in our tests. |
| `--best-of` | 4 | Keep 4 for good lines; use 8 for final/hero lines (runs a second parallel batch, roughly double time). |
| `--all-takes` (web: "Also save every take") | off | Turn on to save every candidate as `name_take1.wav...` next to the best, then pick by ear — the official samples were hand-picked takes. |
| `--seed` | 697 | Change any time to get a fresh set of takes; re-roll when a word is mispronounced or the timing is off. |
| `--schedule` | `cosine125_180` | Leave default; `cosine130_185` (crisp) / `flat125` (relaxed) can change character if a line feels flat. |
| `--tone` | `normal` | Use the six built-in tones: normal, thinking, happy, excited, serious, shout. |
| `stream()` | — | Single quick take with 7 steps; great for live preview, lower quality than `generate()`. |

## Measured on this machine (see `.artifacts/quality_experiments.log`)

- All 11 experiment lines transcribed with **0% word error rate** by Whisper `small.en`.
- **Writing disfluency works:** `Um, I have to tell my mom something. Can I... can I practice on you?` produced 4.32 s with ASR keeping *"Um, ... Can I, can I ..."*, vs 3.04 s clean for the same line without markers.
- **Pause tags are hints:** `<p:200>` gave 3.68 s and `<p:900>` 4.00 s (≈0.55–0.59 s detected internal gap in these particular selected takes; upstream notes ~0.5 vs ~0.9 s across takes).
- **Steps:** 10 / 16 / 24 all transcribed correctly on the test line; 16 is the intended default and 24 gave no clear metric gain for 1.5× the time.
- **Tone changes the read:** `happy` and `serious` on "I can't believe you remembered." changed duration (1.6 → 2.4 / 2.56 s) and acoustics while keeping every word correct.
