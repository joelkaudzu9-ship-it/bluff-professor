#!/usr/bin/env python3
"""Render the professor's voice ONCE into small MP3 files that the game plays back.

Why: live in-browser neural TTS is heavy (a ~90 MB model, WebGPU, slow phones). Pre-recorded clips play
instantly everywhere and need no model, GPU or API key at play time.

Engine: Kokoro v1.0 (Apache-2.0) run locally through sherpa-onnx. British male voice `bm_george` by default.

Setup (one time):
    pip install sherpa-onnx numpy soundfile num2words
    curl -L -o kokoro.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2
    tar xjf kokoro.tar.bz2          # ffmpeg must be on PATH
Run:
    python3 tools/render_voice.py --model-dir kokoro-multi-lang-v1_0            # new or changed lines only
    python3 tools/render_voice.py --model-dir kokoro-multi-lang-v1_0 --voice bm_fable --force
"""
import argparse, json, os, re, subprocess, sys, tempfile, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SPEAKERS = {'bm_daniel': 24, 'bm_fable': 25, 'bm_george': 26, 'bm_lewis': 27}   # from the model's own metadata

# Delivery by line group: a touch brisker when pleased, slower and wearier when disappointed.
SPEED = {'default': .94, 'claim': .95, 'bright': 1.0, 'weary': .9}
BRIGHT = {'right', 'rightFast', 'rightComeback', 'streak3', 'streak5', 'streak8', 'end10', 'end9', 'perfect', 'hello', 'helloMorning', 'duel'}
WEARY = {'wrong', 'wrongFast', 'wrongRun', 'wrongBreak', 'end0', 'end3', 'timeout', 'helloNight', 'rightSlow'}

def key_hash(text):
    """Must match clipHash() in index.html: two 32-bit FNV-1a/djb2 style hashes over UTF-16 code units."""
    import struct
    raw = text.encode('utf-16-le')
    a, b = 0x811c9dc5, 5381
    for u in struct.unpack('<%dH' % (len(raw) // 2), raw):
        a ^= u; a = (a * 0x01000193) & 0xffffffff
        b = ((b * 33) ^ u) & 0xffffffff
    return '%08x%08x' % (a, b)

def spoken(text):
    """Normalise written text into something the TTS pronounces well (numbers, symbols, quotes)."""
    from num2words import num2words
    t = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').replace('–', ' to ').replace('—', ', ')
    t = re.sub(r"(?<![A-Za-z])'|'(?![A-Za-z])", '', t)   # drop quote marks and trailing apostrophes ("brothers'"); keep "don't"
    t = re.sub(r'(\d+(?:\.\d+)?)\s*%', lambda m: m.group(1) + ' percent', t)
    t = re.sub(r'(\d+(?:\.\d+)?)\s*°\s*C', lambda m: m.group(1) + ' degrees Celsius', t)
    t = re.sub(r'(\d+(?:\.\d+)?)\s*km\b', lambda m: m.group(1) + ' kilometres', t)
    t = re.sub(r'(\d+(?:\.\d+)?)\s*cm\b', lambda m: m.group(1) + ' centimetres', t)
    t = re.sub(r'(\d+(?:\.\d+)?)\s*kg\b', lambda m: m.group(1) + ' kilograms', t)
    t = re.sub(r'(\d+)(st|nd|rd|th)\b', lambda m: num2words(int(m.group(1)), to='ordinal'), t)
    def num(m):
        s = m.group(0).replace(',', '')
        if '.' in s: return num2words(float(s)).replace(',', '')
        n = int(s)
        return num2words(n, to='year') if 1100 <= n <= 2099 and len(s) == 4 and ',' not in m.group(0) else num2words(n).replace(',', '')  # years read naturally
    t = re.sub(r'\d+(?:,\d{3})*(?:\.\d+)?', num, t)
    t = t.replace('&', ' and ').replace(' ', ' ').replace('Dr.', 'Doctor')
    return re.sub(r'\s+', ' ', t).strip()


# ---- pronunciation safety net -------------------------------------------------------------------
# sherpa-onnx silently DROPS words that are missing from its lexicon (e.g. "asked", "Today's"), which
# would leave holes in the speech. We derive inflected forms from base words and fail loudly otherwise.
SIB = {'s', 'z', '\u0283', '\u0292', '\u02a7', '\u02a4', 't\u0283', 'd\u0292'}
VOICELESS = {'p', 't', 'k', 'f', '\u03b8', 's', '\u0283', '\u02a7', 't\u0283'}
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")

def load_lexicon(path):
    lex = {}
    with open(path, encoding='utf-8') as fh:
        for ln in fh:
            w, _, ph = ln.rstrip('\n').partition(' ')
            if w and w not in lex: lex[w] = ph
    return lex

def _last(ph): return ph.split()[-1].lstrip('\u02c8\u02cc')

def derive(w, lex):
    def look(b): return lex.get(b) or lex.get(b.title())
    def s_form(b):
        ph = look(b)
        if not ph: return None
        l = _last(ph); return ph + (' \u026a z' if l in SIB else ' s' if l in VOICELESS else ' z')
    def ed_form(b):
        ph = look(b)
        if not ph: return None
        l = _last(ph); return ph + (' \u026a d' if l in ('t', 'd') else ' t' if l in VOICELESS else ' d')
    def ing_form(b):
        ph = look(b); return ph + ' \u026a \u014b' if ph else None
    if w.endswith("'s"): return s_form(w[:-2])
    for suf, fn, alts in (('ies', s_form, lambda x: [x[:-3] + 'y']), ('es', s_form, lambda x: [x[:-2], x[:-1]]), ('s', s_form, lambda x: [x[:-1]]),
                          ('ied', ed_form, lambda x: [x[:-3] + 'y']), ('ed', ed_form, lambda x: [x[:-2], x[:-1], x[:-3] if len(x) > 4 and x[-3] == x[-4] else x[:-2]]),
                          ('ing', ing_form, lambda x: [x[:-3], x[:-3] + 'e', x[:-4] if len(x) > 5 and x[-4] == x[-5] else x[:-3]])):
        if w.endswith(suf):
            for b in alts(w):
                r = fn(b)
                if r: return r
    if w.endswith('ly'):
        ph = look(w[:-2]) or look(w[:-3] + 'le')
        if ph: return ph + ' l i'
    return None

def build_lexicon(texts, model_dir, extra_path):
    lex = load_lexicon(model_dir + 'lexicon-gb-en.txt'); extra = {}
    if os.path.exists(extra_path):
        for ln in open(extra_path, encoding='utf-8'):
            if ln.strip() and not ln.startswith('#'):
                w, _, ph = ln.strip().partition(' '); extra[w.lower()] = ph
    missing = []
    for t in texts:
        for m in WORD.finditer(t):
            w = m.group(0).lower()
            if w in lex or w in extra: continue
            ph = lex.get(w.title()) or derive(w, lex)
            if ph: extra[w] = ph
            elif w not in missing: missing.append(w)
    if missing:
        sys.exit('No pronunciation for: ' + ', '.join(missing) + '\nAdd lines like "word p h o n e m e s" to tools/lexicon_extra.txt (copy phonemes of a similar word from the model lexicon).')
    return extra

def collect():
    lines = json.loads(subprocess.check_output(['node', os.path.join(ROOT, 'tools', 'extract_lines.cjs')]))
    items = {}   # text -> speed
    for k, arr in lines['lines'].items():
        sp = SPEED['bright'] if k in BRIGHT else SPEED['weary'] if k in WEARY else SPEED['default']
        for t in arr: items.setdefault(t, sp)
    for t in lines['fixed'].values(): items.setdefault(t, SPEED['default'])
    for c in json.load(open(os.path.join(ROOT, 'claims.json'), encoding='utf-8')):
        items.setdefault(re.sub(r'[.!?]+$', '', c['t']) + '.', SPEED['claim'])   # same form the game speaks
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True); ap.add_argument('--voice', default='bm_george', choices=SPEAKERS)
    ap.add_argument('--out', default=os.path.join(ROOT, 'voice')); ap.add_argument('--force', action='store_true')
    ap.add_argument('--bitrate', default='56k'); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='render only the first N clips (testing)')
    a = ap.parse_args()
    import sherpa_onnx, numpy as np, soundfile as sf
    d = a.model_dir.rstrip('/') + '/'
    items = collect()
    extra = build_lexicon([spoken(t) for t in items], d, os.path.join(ROOT, 'tools', 'lexicon_extra.txt'))
    custom = os.path.join(tempfile.mkdtemp(), 'lexicon-custom.txt')
    with open(custom, 'w', encoding='utf-8') as fh:
        for w, ph in extra.items(): fh.write(f'{w} {ph}\n')
    print(f'{len(extra)} derived/extra pronunciations')
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=d + 'model.onnx', voices=d + 'voices.bin', tokens=d + 'tokens.txt', data_dir=d + 'espeak-ng-data', dict_dir=d + 'dict',
            lexicon=d + 'lexicon-gb-en.txt,' + custom + ',' + d + 'lexicon-zh.txt'), num_threads=a.threads),
        silence_scale=.35)
    tts = sherpa_onnx.OfflineTts(cfg)
    os.makedirs(a.out, exist_ok=True)
    mpath = os.path.join(a.out, 'manifest.json')
    old = json.load(open(mpath)) if os.path.exists(mpath) and not a.force else {'clips': {}}
    if old.get('voice') not in (None, a.voice): old = {'clips': {}}
    clips = {}; todo = 0; t0 = time.time(); done = 0
    for i, (text, speed) in enumerate(items.items()):
        h = key_hash(text); f = os.path.join(a.out, h + '.mp3'); prev = old['clips'].get(h)
        if prev and prev.get('speed') == speed and prev.get('say') == spoken(text) and os.path.exists(f):
            clips[h] = prev; continue
        if a.limit and todo >= a.limit: continue
        todo += 1
        audio = tts.generate(spoken(text), sid=SPEAKERS[a.voice], speed=speed)
        x = np.array(audio.samples, dtype=np.float32); sr = audio.sample_rate
        if len(x) < sr // 4: print('WARNING: suspiciously short clip for', repr(text)); continue
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, 'c.wav'); sf.write(wav, x, sr)
            # trim silence, gentle loudness match, tiny fades, small mono MP3
            af = ('silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse,'
                  'silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.12,areverse,'
                  'loudnorm=I=-18:TP=-2:LRA=9,afade=t=in:d=0.01,areverse,afade=t=in:d=0.04,areverse')
            subprocess.check_call(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-af', af, '-ac', '1', '-ar', '24000', '-c:a', 'libmp3lame', '-b:a', a.bitrate, f])
        dur = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).strip())
        clips[h] = {'t': text, 'say': spoken(text), 'd': round(dur, 2), 'b': os.path.getsize(f), 'speed': speed}
        done += 1
        if done % 10 == 0: print(f'{done} rendered, {i + 1}/{len(items)} checked, {time.time() - t0:.0f}s', flush=True)
        json.dump({'voice': a.voice, 'engine': 'Kokoro v1.0 via sherpa-onnx', 'format': 'mp3 mono 24 kHz', 'clips': clips}, open(mpath, 'w'), ensure_ascii=False)
    for h in set(old['clips']) - set(clips):   # drop clips for lines that no longer exist
        try: os.remove(os.path.join(a.out, h + '.mp3'))
        except OSError: pass
    json.dump({'voice': a.voice, 'engine': 'Kokoro v1.0 via sherpa-onnx', 'format': 'mp3 mono 24 kHz', 'clips': clips}, open(mpath, 'w'), ensure_ascii=False, indent=0)
    tb = sum(c['b'] for c in clips.values()); td_ = sum(c['d'] for c in clips.values())
    print(f'done: {len(clips)} clips, {td_ / 60:.1f} min of speech, {tb / 1e6:.2f} MB, {done} newly rendered in {time.time() - t0:.0f}s')

if __name__ == '__main__': main()
