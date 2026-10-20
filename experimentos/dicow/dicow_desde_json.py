"""Experimento: transcribir con DiCoW usando la diarización de Nemotron ya calculada.

DiCoW (BUT-FIT, https://github.com/BUTSpeechFIT/DiCoW) es Whisper large-v3-turbo condicionado
por máscaras de diarización (silencio / objetivo / otro / solape): transcribe la grabación una
vez por hablante, así que recupera lo que dice cada uno aunque se pisen. Las máscaras STNO se
construyen como en su `pipeline.py` (Apache-2.0).

Uso (desde esta carpeta):
    uv run python dicow_desde_json.py AUDIO.m4a ../../salida/AUDIO.json --out ../../salida
Escribe `<nombre>.dicow.md` y `<nombre>.dicow.json` (turnos con el mismo formato que el
pipeline principal) para compararlos.
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

MODELO = "BUT-FIT/DiCoW_v3_MLC"  # afinado en MLC-SLM (multilingüe, incluye español)
REVISION = "99c64e8dc409a158816e808a1ee556cdfd0af51c"  # código remoto revisado
FPS = 50  # tramas por segundo de las máscaras (salida del encoder de Whisper)


def configurar_caches():
    base = Path(os.environ.get("VOICE_MODELS_DIR") or "models").resolve()
    os.environ.setdefault("HF_HUB_CACHE", str(base))
    os.environ.setdefault("HF_XET_CACHE", str(base / ".xet-cache"))


def leer_audio(ruta, tmp):
    import soundfile as sf

    wav = Path(tmp) / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(ruta),
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )  # fmt: skip
    audio, _ = sf.read(str(wav), dtype="float32")
    return audio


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("diarizacion", type=Path, help="JSON del pipeline principal (segments)")
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    configurar_caches()

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

    segmentos = json.loads(args.diarizacion.read_text())["segments"]
    hablantes = sorted({s["speaker"] for s in segmentos})

    t0 = time.time()
    modelo = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODELO, revision=REVISION, trust_remote_code=True
    )
    fe = AutoFeatureExtractor.from_pretrained(MODELO, revision=REVISION)
    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
    mapa_mayusculas(tok)
    modelo.set_tokenizer(tok)
    modelo = modelo.to("cuda", dtype=torch.float16).eval()

    with tempfile.TemporaryDirectory(prefix="dicow-") as tmp:
        audio = leer_audio(args.audio, tmp)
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
    stno = mascaras_stno(segmentos, hablantes, x.shape[-1] // 2)
    entrada = {
        "input_features": x.repeat(n, 1, 1).to("cuda", torch.float16),
        "attention_mask": torch.ones(n, x.shape[-1], dtype=torch.bool, device="cuda"),
        "stno_mask": stno.to("cuda", torch.float16),
    }
    print(
        f"[dicow] {n} hablantes, {len(audio) / 16000 / 60:.0f} min, carga {time.time() - t0:.0f} s"
    )

    # generate() acaba reempaquetando los segmentos en tokens con marcas relativas a ventanas de
    # 30 s; se omite ese último paso para quedarse con los segmentos y sus tiempos absolutos.
    modelo._fix_timestamps_from_segmentation = lambda salida: salida
    t0 = time.time()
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
    turnos.sort(key=lambda t: t["start"])
    print(f"[dicow] {len(turnos)} segmentos, {time.time() - t0:.0f} s")

    nombre = args.diarizacion.stem
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{nombre}.dicow.json").write_text(
        json.dumps({"turns": turnos}, ensure_ascii=False, indent=1)
    )
    numeros = {}
    lineas = [f"# {nombre} (DiCoW)", ""]
    for t in turnos:
        k = numeros.setdefault(t["speaker"], len(numeros) + 1)
        s = int(t["start"])
        lineas += [
            f"**Hablante {k}** [{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}]: {t['text']}",
            "",
        ]
    (args.out / f"{nombre}.dicow.md").write_text("\n".join(lineas))
    print(f"[ok] {args.out / f'{nombre}.dicow.md'}")


if __name__ == "__main__":
    main()
