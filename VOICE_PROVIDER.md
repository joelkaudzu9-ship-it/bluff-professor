# Professor voice

## How it works

1. `tools/render_voice.py` reads every spoken string straight from the game (the `Lines` library and `FIXED_LINES` in `index.html`, plus every claim in `claims.json`), speaks each one with Kokoro v1.0 (`bm_george`) and writes `voice/<hash>.mp3` plus `voice/manifest.json`.
2. In the browser `Voice.speak(text)` hashes the text (`clipHash`, identical to `key_hash` in the Python tool), looks it up in the manifest, fetches the small MP3, decodes it with Web Audio and plays it. A Web Audio analyser drives the professor's mouth.
3. Anything without a clip falls back to the browser's speech engine (`speechSynthesis`, preferring British male voices). If that is also unavailable, captions only.
4. Nothing is downloaded until the player has tapped (browsers require this); after that the clips are fetched gently in the background.

Delivery is tuned per line group in the render script (slightly brighter for praise, wearier for failures, `SPEED` and the `BRIGHT` / `WEARY` sets).

## Adding or changing lines

1. Edit `Lines` / `FIXED_LINES` in `index.html`, or `claims.json`.
2. Re-record (only new or changed lines are rendered):

```bash
pip install sherpa-onnx numpy soundfile num2words
curl -L -o kokoro.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2
tar xjf kokoro.tar.bz2            # ffmpeg must be on PATH
python3 tools/render_voice.py --model-dir kokoro-multi-lang-v1_0
```

3. `npm test` fails if any spoken line has no clip, so you cannot forget this step.

Other British male presets: `--voice bm_fable`, `bm_daniel`, `bm_lewis` (add `--force` to re-render everything). Change the text, not the clip: renaming a line means a new clip.

## Pronunciation

sherpa-onnx silently drops words missing from its lexicon, which would leave holes in the speech. The renderer derives inflected forms ("asked", "Today's") from base words and **stops with an error** listing any word it cannot pronounce. Add those to `tools/lexicon_extra.txt` using the phoneme set of `lexicon-gb-en.txt`. Digits, years, percentages and units are spelled out automatically.

## Licence note

Kokoro-82M is Apache-2.0. The recordings are generated speech; check the model's current licence terms before commercial use.
