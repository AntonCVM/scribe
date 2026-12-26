"""ASR stage with DiCoW for a batch of already diarized recordings (one model start-up).

DiCoW (BUT-FIT, https://github.com/BUTSpeechFIT/DiCoW) is Whisper large-v3-turbo conditioned
on diarization masks (silence / target / other / overlap): it transcribes the recording once
per speaker, so it recovers what each one says even when they talk over each other. The STNO
masks are built as in its `pipeline.py` (Apache-2.0).

It has its own environment because the remote code of DiCoW_v3_MLC requires transformers
4.42 and the main environment (NeMo) uses 5.x. The service launches it like this:

    uv run --project dicow python dicow/dicow_batch.py MANIFEST.json

MANIFEST: {"items": [{"wav": "...16 kHz mono...", "segments": [...], "language": "es",
"output": "x.json"}]}
Each `output` receives {"turns": [{"speaker", "start", "end", "text"}, ...]} sorted by start.
"""

import argparse
import functools
import json
import os
import time
from pathlib import Path

MODEL = "BUT-FIT/DiCoW_v3_MLC"  # fine-tuned on MLC-SLM (multilingual, includes Spanish)
REVISION = "99c64e8dc409a158816e808a1ee556cdfd0af51c"  # reviewed remote code
FPS = 50  # mask frames per second (output of the Whisper encoder)

print = functools.partial(print, flush=True)


def configure_caches():
    base = Path(os.environ.get("VOICE_MODELS_DIR") or "models").resolve()
    os.environ.setdefault("HF_HUB_CACHE", str(base))
    os.environ.setdefault("HF_XET_CACHE", str(base / ".xet-cache"))


def stno_masks(segments, speakers, n_frames):
    """Masks [speaker, 4, frames]: silence, target, other, overlap (as DiCoW does)."""
    import torch

    diar = torch.zeros(len(speakers), n_frames)
    for s in segments:
        i = speakers.index(s["speaker"])
        diar[i, round(s["start"] * FPS) : round(s["end"] * FPS)] = 1
    stno = []
    for i in range(len(speakers)):
        others = torch.ones(len(speakers), dtype=torch.bool)
        others[i] = False
        silence = (1 - diar).prod(0)
        nobody_else = (1 - diar[others]).prod(0)
        target = diar[i] * nobody_else
        other = (1 - diar[i]) * (1 - nobody_else)
        overlap = diar[i] - target
        stno.append(torch.stack([silence, target, other, overlap]))
    return torch.stack(stno)


def uppercase_map(tokenizer):
    """Like DiCoW's `create_lower_uppercase_mapping`: its decoding uses it."""
    tokenizer.upper_cased_tokens = {}
    vocab = tokenizer.get_vocab()
    for token, index in vocab.items():
        if not token:
            continue
        if token[0] == "Ġ" and len(token) > 1:
            lower = token[0] + token[1].lower() + token[2:]
        else:
            lower = token[0].lower() + token[1:]
        if lower != token and (i := vocab.get(lower)) is not None:
            tokenizer.upper_cased_tokens[i] = index


def load():
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True
    )
    fe = AutoFeatureExtractor.from_pretrained(MODEL, revision=REVISION)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    uppercase_map(tok)
    model.set_tokenizer(tok)
    model = model.to("cuda", dtype=torch.float16).eval()
    # generate() ends by repacking the segments into tokens with marks relative to 30 s
    # windows; that last step is skipped to keep the segments and their absolute times.
    model._fix_timestamps_from_segmentation = lambda output: output
    return model, fe, tok


def transcribe(model, fe, tok, wav, segments, language):
    import numpy as np
    import soundfile as sf
    import torch

    speakers = sorted({s["speaker"] for s in segments})
    audio, _ = sf.read(wav, dtype="float32")
    # Whisper takes no less than a 30 s window, and gives its segments only above one:
    # silence up to 31 s.
    if (short := 31 * 16000 - len(audio)) > 0:
        audio = np.concatenate([audio, np.zeros(short, dtype="float32")])
    feats = fe(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
        truncation=False,
        padding="longest",
    )
    x = feats["input_features"]  # [1, mel, T]
    n = len(speakers)
    inputs = {
        "input_features": x.repeat(n, 1, 1).to("cuda", torch.float16),
        "attention_mask": torch.ones(n, x.shape[-1], dtype=torch.bool, device="cuda"),
        "stno_mask": stno_masks(segments, speakers, x.shape[-1] // 2).to("cuda", torch.float16),
    }
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            return_timestamps=True,
            return_segments=True,
            language=language,
            task="transcribe",
        )
    turns = []
    for i, segs in enumerate(output["segments"]):
        for s in segs:
            text = tok.decode(s["tokens"], skip_special_tokens=True).strip()
            if text:
                turns.append(
                    {
                        "speaker": speakers[i],
                        "start": float(s["start"]),
                        "end": float(s["end"]),
                        "text": text,
                    }
                )
    del inputs, output
    torch.cuda.empty_cache()
    return sorted(turns, key=lambda t: t["start"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    configure_caches()
    items = json.loads(args.manifest.read_text())["items"]

    t0 = time.time()
    model, fe, tok = load()
    print(f"[dicow] model loaded, {time.time() - t0:.0f} s")
    for it in items:
        t0 = time.time()
        turns = transcribe(model, fe, tok, it["wav"], it["segments"], it.get("language") or "es")
        Path(it["output"]).write_text(json.dumps({"turns": turns}, ensure_ascii=False))
        print(f"[dicow] {Path(it['wav']).stem}: {len(turns)} segments, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
