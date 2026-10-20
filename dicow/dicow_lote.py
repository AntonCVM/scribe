"""Etapa ASR con DiCoW para un lote de grabaciones ya diarizadas (un solo arranque del modelo).

DiCoW (BUT-FIT, https://github.com/BUTSpeechFIT/DiCoW) es Whisper large-v3-turbo condicionado
por máscaras de diarización (silencio / objetivo / otro / solape): transcribe la grabación una
vez por hablante, así que recupera lo que dice cada uno aunque se pisen. Las máscaras STNO se
construyen como en su `pipeline.py` (Apache-2.0).

Va en su propio entorno porque el código remoto de DiCoW_v3_MLC exige transformers 4.42 y el
entorno principal (NeMo) usa 5.x. El programa principal lo lanza así:

    uv run --project dicow python dicow/dicow_lote.py MANIFIESTO.json

MANIFIESTO: {"items": [{"wav": "...16 kHz mono...", "segments": [...], "salida": "x.json"}]}
Cada `salida` recibe {"turns": [{"speaker", "start", "end", "text"}, ...]} ordenados por inicio.
"""

import argparse
import functools
import json
import os
import time
from pathlib import Path

MODELO = "BUT-FIT/DiCoW_v3_MLC"  # afinado en MLC-SLM (multilingüe, incluye español)
REVISION = "99c64e8dc409a158816e808a1ee556cdfd0af51c"  # código remoto revisado
FPS = 50  # tramas por segundo de las máscaras (salida del encoder de Whisper)

print = functools.partial(print, flush=True)


def configurar_caches():
    base = Path(os.environ.get("VOICE_MODELS_DIR") or "models").resolve()
    os.environ.setdefault("HF_HUB_CACHE", str(base))
    os.environ.setdefault("HF_XET_CACHE", str(base / ".xet-cache"))


def mascaras_stno(segmentos, hablantes, n_tramas):
    """Máscaras [hablante, 4, tramas]: silencio, objetivo, otro, solape (como DiCoW)."""
    import torch

    diar = torch.zeros(len(hablantes), n_tramas)
    for s in segmentos:
        i = hablantes.index(s["speaker"])
        diar[i, round(s["start"] * FPS) : round(s["end"] * FPS)] = 1
    stno = []
    for i in range(len(hablantes)):
        otros = torch.ones(len(hablantes), dtype=torch.bool)
        otros[i] = False
        silencio = (1 - diar).prod(0)
        nadie_mas = (1 - diar[otros]).prod(0)
        objetivo = diar[i] * nadie_mas
        otro = (1 - diar[i]) * (1 - nadie_mas)
        solape = diar[i] - objetivo
        stno.append(torch.stack([silencio, objetivo, otro, solape]))
    return torch.stack(stno)


def mapa_mayusculas(tokenizer):
    """Como `create_lower_uppercase_mapping` de DiCoW: lo usa su decodificación."""
    tokenizer.upper_cased_tokens = {}
    vocab = tokenizer.get_vocab()
    for token, index in vocab.items():
        if not token:
            continue
        if token[0] == "Ġ" and len(token) > 1:
            minus = token[0] + token[1].lower() + token[2:]
        else:
            minus = token[0].lower() + token[1:]
        if minus != token and (i := vocab.get(minus)) is not None:
            tokenizer.upper_cased_tokens[i] = index


def cargar():
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

    modelo = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODELO, revision=REVISION, trust_remote_code=True
    )
    fe = AutoFeatureExtractor.from_pretrained(MODELO, revision=REVISION)
    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
    mapa_mayusculas(tok)
    modelo.set_tokenizer(tok)
    modelo = modelo.to("cuda", dtype=torch.float16).eval()
    # generate() acaba reempaquetando los segmentos en tokens con marcas relativas a ventanas de
    # 30 s; se omite ese último paso para quedarse con los segmentos y sus tiempos absolutos.
    modelo._fix_timestamps_from_segmentation = lambda salida: salida
    return modelo, fe, tok


def transcribir(modelo, fe, tok, wav, segmentos):
    import soundfile as sf
    import torch

    hablantes = sorted({s["speaker"] for s in segmentos})
    audio, _ = sf.read(wav, dtype="float32")
    feats = fe(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
        truncation=False,
        padding="longest",
    )
    x = feats["input_features"]  # [1, mel, T]
    n = len(hablantes)
    entrada = {
        "input_features": x.repeat(n, 1, 1).to("cuda", torch.float16),
        "attention_mask": torch.ones(n, x.shape[-1], dtype=torch.bool, device="cuda"),
        "stno_mask": mascaras_stno(segmentos, hablantes, x.shape[-1] // 2).to(
            "cuda", torch.float16
        ),
    }
    with torch.inference_mode():
        salida = modelo.generate(
            **entrada,
            return_timestamps=True,
            return_segments=True,
            language="es",
            task="transcribe",
        )
    turnos = []
    for i, segs in enumerate(salida["segments"]):
        for s in segs:
            texto = tok.decode(s["tokens"], skip_special_tokens=True).strip()
            if texto:
                turnos.append(
                    {
                        "speaker": hablantes[i],
                        "start": float(s["start"]),
                        "end": float(s["end"]),
                        "text": texto,
                    }
                )
    del entrada, salida
    torch.cuda.empty_cache()
    return sorted(turnos, key=lambda t: t["start"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifiesto", type=Path)
    args = ap.parse_args()
    configurar_caches()
    items = json.loads(args.manifiesto.read_text())["items"]

    t0 = time.time()
    modelo, fe, tok = cargar()
    print(f"[dicow] modelo cargado, {time.time() - t0:.0f} s")
    for it in items:
        t0 = time.time()
        turnos = transcribir(modelo, fe, tok, it["wav"], it["segments"])
        Path(it["salida"]).write_text(json.dumps({"turns": turnos}, ensure_ascii=False))
        print(f"[dicow] {Path(it['wav']).stem}: {len(turnos)} segmentos, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
