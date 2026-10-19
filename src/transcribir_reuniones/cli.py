"""Transcribe reuniones en español distinguiendo hablantes, 100 % en local.

- Quién habla: nvidia/Nemotron-3-Diarization (hasta 8 hablantes).
- Qué se dice: nvidia/canary-1b-v2 (ASR en español con marcas de tiempo por palabra).
Cada palabra se asigna al hablante cuyo segmento la solapa más.
"""

import argparse
import gc
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

DIAR_MODEL = "nvidia/Nemotron-3-Diarization"
ASR_MODEL = "nvidia/canary-1b-v2"


def configurar_caches():
    """Todas las descargas de modelos van a VOICE_MODELS_DIR (por defecto ./models).

    Se llama antes de importar NeMo o huggingface_hub, que leen estas variables al cargarse.
    """
    base = Path(os.environ.get("VOICE_MODELS_DIR") or "models").resolve()
    base.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(base))
    os.environ.setdefault("HF_XET_CACHE", str(base / ".xet-cache"))
    os.environ.setdefault("NEMO_CACHE_DIR", str(base / "nemo"))
    return base


def a_wav(origen, carpeta):
    """Convierte cualquier audio a WAV mono 16 kHz, que es lo que esperan los modelos."""
    destino = Path(carpeta) / f"{origen.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(origen),
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destino)],
        check=True,
    )  # fmt: skip
    return destino


def liberar(modelo):
    import torch

    del modelo
    gc.collect()
    torch.cuda.empty_cache()


def diarizar(wavs):
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    modelo = SortformerEncLabelModel.from_pretrained(DIAR_MODEL)
    modelo.eval()
    # Configuración "offline" (latencia muy alta) de la ficha del modelo.
    m = modelo.sortformer_modules
    m.chunk_len = 340
    m.chunk_right_context = 40
    m.fifo_len = 40
    m.spkcache_update_period = 300
    m.spkcache_len = 264
    modelo._check_streaming_parameters()

    resultado = {}
    for wav in wavs:
        t = time.time()
        with torch.inference_mode():
            pred = modelo.diarize(audio=[str(wav)], batch_size=1)
        segmentos = []
        for s in pred[0]:
            inicio, fin, hablante = str(s).replace(",", " ").split()[:3]
            segmentos.append({"start": float(inicio), "end": float(fin), "speaker": hablante})
        resultado[wav] = segmentos
        n = len({s["speaker"] for s in segmentos})
        print(f"[diar] {wav.stem}: {len(segmentos)} segmentos, {n} hablantes, {time.time() - t:.0f} s")
    liberar(modelo)
    return resultado


def transcribir(wavs):
    import torch
    from nemo.collections.asr.models import ASRModel

    modelo = ASRModel.from_pretrained(model_name=ASR_MODEL)
    modelo.eval()
    resultado = {}
    for wav in wavs:
        t = time.time()
        with torch.inference_mode():
            out = modelo.transcribe([str(wav)], source_lang="es", target_lang="es", timestamps=True)
        palabras = [
            {
                "word": w.get("word", ""),
                "start": float(w.get("start", w.get("start_offset", 0.0))),
                "end": float(w.get("end", w.get("end_offset", 0.0))),
            }
            for w in out[0].timestamp["word"]
        ]
        resultado[wav] = palabras
        print(f"[asr] {wav.stem}: {len(palabras)} palabras, {time.time() - t:.0f} s")
    liberar(modelo)
    return resultado


def hablante_de(palabra, segmentos):
    mejor, solape_max = None, 0.0
    for s in segmentos:
        solape = min(palabra["end"], s["end"]) - max(palabra["start"], s["start"])
        if solape > solape_max:
            mejor, solape_max = s["speaker"], solape
    if mejor is None and segmentos:  # palabra fuera de cualquier segmento: el más cercano
        medio = (palabra["start"] + palabra["end"]) / 2
        mejor = min(
            segmentos, key=lambda s: min(abs(medio - s["start"]), abs(medio - s["end"]))
        )["speaker"]
    return mejor or "?"


def hhmmss(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def a_markdown(nombre, palabras, segmentos):
    numeros = {}  # speaker_0 → Hablante 1, en orden de aparición
    turnos = []
    for p in palabras:
        h = hablante_de(p, segmentos)
        numeros.setdefault(h, len(numeros) + 1)
        if turnos and turnos[-1]["speaker"] == h:
            turnos[-1]["words"].append(p["word"])
        else:
            turnos.append({"speaker": h, "start": p["start"], "words": [p["word"]]})
    lineas = [f"# {nombre}", ""]
    for t in turnos:
        texto = " ".join(t["words"])
        lineas += [f"**Hablante {numeros[t['speaker']]}** [{hhmmss(t['start'])}]: {texto}", ""]
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audios", type=Path, nargs="+", help="audios de entrada (m4a, mp3, wav…)")
    ap.add_argument("--out", type=Path, default=Path("salida"), help="carpeta de salida")
    args = ap.parse_args()

    modelos = configurar_caches()
    print(f"[modelos] {modelos}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Los WAV intermedios viven en un directorio temporal que se borra al salir,
    # también si algo falla: son audio de clientes y no deben quedar copias.
    with tempfile.TemporaryDirectory(prefix="transcribir-") as tmp:
        wavs = {a_wav(a.resolve(), tmp): a for a in args.audios}
        diar = diarizar(list(wavs))
        asr = transcribir(list(wavs))
        for wav, original in wavs.items():
            base = args.out / original.stem
            datos = {"segments": diar[wav], "words": asr[wav]}
            base.with_suffix(".json").write_text(json.dumps(datos, ensure_ascii=False, indent=1))
            base.with_suffix(".md").write_text(a_markdown(original.stem, asr[wav], diar[wav]))
            print(f"[ok] {base.with_suffix('.md')}")


if __name__ == "__main__":
    main()
