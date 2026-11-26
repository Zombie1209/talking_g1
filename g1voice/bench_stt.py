"""STT benchmark: accuracy (WER/CER), language detection and speed, per language.

    source scripts/env.sh
    python -m g1voice.bench_stt --fetch 50        # once: download FLEURS clips
    python -m g1voice.bench_stt                   # run on them
    python -m g1voice.bench_stt --data DIR        # run on your own recordings

DIR holds manifest.tsv with one `audio_path<TAB>lang<TAB>reference text` per line
(paths relative to DIR, lang is kk/ru/en).
"""
import argparse
import json
import tarfile
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

from . import config as C

FLEURS_DIR = C.MODELS / "bench" / "fleurs"
FLEURS_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
FLEURS_LANGS = {"kk": "kk_kz", "ru": "ru_ru", "en": "en_us"}


def fetch(out: Path, n: int):
    """Save n dev-split clips (distinct sentences) per language from FLEURS (CC-BY-4.0).
    The archive is streamed and dropped after the last needed clip, so nothing big hits disk."""
    rows = []
    for lang, code in FLEURS_LANGS.items():
        (out / lang).mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{FLEURS_URL}/{code}/dev.tsv", timeout=60) as r:
            meta = {f[1]: (f[0], f[2]) for f in
                    (line.split("\t") for line in r.read().decode().splitlines())}
        seen, got = set(), 0
        with urllib.request.urlopen(f"{FLEURS_URL}/{code}/audio/dev.tar.gz", timeout=60) as r, \
                tarfile.open(fileobj=r, mode="r|gz") as tar:
            for m in tar:
                name = Path(m.name).name        # never trust paths from the archive
                if not m.isfile() or name not in meta or meta[name][0] in seen:
                    continue
                sid, text = meta[name]
                (out / lang / name).write_bytes(tar.extractfile(m).read())
                rows.append(f"{lang}/{name}\t{lang}\t{text}")
                seen.add(sid)
                got += 1
                if got >= n:
                    break
        print(f"[fetch] {lang}: {got} clips", flush=True)
    (out / "manifest.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_manifest(data: Path):
    items = []
    for no, line in enumerate((data / "manifest.tsv").read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or parts[1] not in C.LANGS:
            raise SystemExit(f"manifest.tsv line {no}: expected path<TAB>kk|ru|en<TAB>text")
        items.append((data / parts[0], parts[1], parts[2]))
    return items


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and symbols, treat ё as е. Numbers are left as written."""
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    text = "".join("" if c in "'’" else " " if unicodedata.category(c)[0] in "PS" else c
                   for c in text)
    return " ".join(text.split())


def edit_distance(ref, hyp) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def errors(ref: str, hyp: str):
    """(word errors, ref words, char errors, ref chars) after normalization."""
    r, h = normalize(ref), normalize(hyp)
    return edit_distance(r.split(), h.split()), len(r.split()), edit_distance(r, h), len(r)


def summarize(results):
    """Corpus-level rates (total errors / total reference length), not per-clip averages."""
    def rate(rs, key, i):
        return sum(r[key][i] for r in rs) / max(1, sum(r[key][i + 1] for r in rs))

    out = {}
    for lang in [*C.LANGS, "all"]:
        rs = [r for r in results if lang in ("all", r["lang"])]
        if not rs:
            continue
        times = [r["time"] for r in rs]
        out[lang] = {
            "clips": len(rs),
            "audio_s": sum(r["dur"] for r in rs),
            "lid_acc": sum(r["detected"] == r["lang"] for r in rs) / len(rs),
            "wer": rate(rs, "auto", 0), "cer": rate(rs, "auto", 2),
            "wer_forced": rate(rs, "forced", 0), "cer_forced": rate(rs, "forced", 2),
            "time_median": float(np.median(times)),
            "time_p90": float(np.percentile(times, 90)),
            "rtf": sum(times) / sum(r["dur"] for r in rs),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=FLEURS_DIR, help="folder with manifest.tsv")
    ap.add_argument("--fetch", type=int, metavar="N", help="download N FLEURS clips per language into --data, then exit")
    ap.add_argument("--limit", type=int, help="use at most this many clips per language")
    ap.add_argument("--clip", type=float, metavar="SEC",
                    help="keep only SEC seconds from where speech starts, to test short utterances "
                         "(compare language detection only; references stay full length)")
    ap.add_argument("--json", type=Path, help="also write summary and per-clip results here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every reference and hypothesis")
    a = ap.parse_args()

    if a.fetch:
        if (a.data / "manifest.tsv").exists() and a.data != FLEURS_DIR:
            raise SystemExit(f"{a.data}/manifest.tsv exists; not overwriting it")
        fetch(a.data, a.fetch)
        return
    if not (a.data / "manifest.tsv").exists():
        raise SystemExit(f"no manifest.tsv in {a.data}; run with --fetch 50 first, or pass --data")

    items, count = [], {}
    for item in load_manifest(a.data):
        count[item[1]] = count.get(item[1], 0) + 1
        if not a.limit or count[item[1]] <= a.limit:
            items.append(item)

    from .stt import STT       # imported late so --fetch and --help do not need CUDA
    stt = STT()
    stt.warmup()

    results = []
    for i, (path, lang, ref) in enumerate(items, 1):
        audio = decode_audio(str(path), sampling_rate=C.SAMPLE_RATE)
        if a.clip:
            on = np.flatnonzero(np.abs(audio) > 0.08 * np.abs(audio).max())
            start = on[0] if len(on) else 0
            audio = audio[start:start + int(a.clip * C.SAMPLE_RATE)]
        t0 = time.time()
        detected, hyp = stt.transcribe(audio)      # same call as the app
        dt = time.time() - t0
        forced = hyp if detected == lang else stt.transcribe(audio, lang)[1]
        res = {"file": str(path), "lang": lang, "detected": detected, "dur": len(audio) / C.SAMPLE_RATE,
               "time": dt, "ref": ref, "hyp": hyp, "hyp_forced": forced,
               "auto": errors(ref, hyp), "forced": errors(ref, forced)}
        results.append(res)
        if a.verbose:
            print(f"[{i}/{len(items)}] {path.name} {lang}->{detected} {dt:.2f}s\n  ref: {ref}\n  hyp: {hyp}", flush=True)
        elif i % 10 == 0 or i == len(items):
            print(f"[bench] {i}/{len(items)}", flush=True)

    if not results:
        raise SystemExit("no clips in manifest")
    summary = summarize(results)
    print(f"\n{'lang':5}{'clips':>6}{'audio':>8}{'LID':>7}{'WER':>7}{'CER':>7}"
          f"{'WER*':>7}{'CER*':>7}{'med s':>7}{'p90 s':>7}{'RTF':>7}")
    for lang, s in summary.items():
        print(f"{lang:5}{s['clips']:6d}{s['audio_s']:7.0f}s{s['lid_acc']:7.1%}{s['wer']:7.1%}{s['cer']:7.1%}"
              f"{s['wer_forced']:7.1%}{s['cer_forced']:7.1%}{s['time_median']:7.2f}{s['time_p90']:7.2f}{s['rtf']:7.2f}")
    print("WER/CER: as the app runs (detected language). WER*/CER*: true language given. "
          "LID: language detection accuracy.")
    if a.json:
        a.json.write_text(json.dumps({"summary": summary, "clips": results}, ensure_ascii=False, indent=1),
                          encoding="utf-8")


if __name__ == "__main__":
    main()
