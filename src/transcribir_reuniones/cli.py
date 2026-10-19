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


def comprobar_gpu(minimo_gb=12):
    """Para antes de empezar si no hay GPU CUDA o no tiene VRAM libre suficiente.

    Mejor un mensaje claro al principio que caer en la CPU sin avisar o un OOM a mitad.
    """
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No se detecta GPU CUDA (¿driver o LD_LIBRARY_PATH?). Abortando.")
    libre, total = (b / 2**30 for b in torch.cuda.mem_get_info())
    print(f"[gpu] {torch.cuda.get_device_name(0)}: {libre:.1f} de {total:.1f} GB libres")
    if libre < minimo_gb:
        raise SystemExit(
            f"Solo hay {libre:.1f} GB de VRAM libres y hacen falta ~{minimo_gb}. "
            "Libera la GPU (p. ej. `ollama-ctl pin off`) y vuelve a lanzarlo."
        )


def cargar_en_gpu(clase, nombre):
    return clase.from_pretrained(nombre).to("cuda").eval()


def vaciar_gpu():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def diarizar(wavs):
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    modelo = cargar_en_gpu(SortformerEncLabelModel, DIAR_MODEL)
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
        print(
            f"[diar] {wav.stem}: {len(segmentos)} segmentos, {n} hablantes, {time.time() - t:.0f} s"
        )
    del modelo
    vaciar_gpu()
    return resultado


def turnos_de(segmentos, hueco_max=1.0, duracion_max=30.0):
    """Une segmentos seguidos del mismo hablante y parte los turnos largos.

    Canary procesa cada turno de una vez: con trozos de ≤30 s la memoria de GPU queda acotada
    sea cual sea la duración de la grabación.
    """
    turnos = []
    for s in sorted(segmentos, key=lambda s: s["start"]):
        ultimo = turnos[-1] if turnos else None
        if (
            ultimo
            and ultimo["speaker"] == s["speaker"]
            and s["start"] - ultimo["end"] <= hueco_max
            and s["end"] - ultimo["start"] <= duracion_max
        ):
            ultimo["end"] = max(ultimo["end"], s["end"])
        else:
            turnos.append(dict(s))
    partidos = []
    for t in turnos:
        inicio = t["start"]
        while t["end"] - inicio > duracion_max:
            partidos.append(
                {"start": inicio, "end": inicio + duracion_max, "speaker": t["speaker"]}
            )
            inicio += duracion_max
        partidos.append({"start": inicio, "end": t["end"], "speaker": t["speaker"]})
    return [t for t in partidos if t["end"] - t["start"] >= 0.2]


def transcribir(wavs, diar, margen=0.15):
    import numpy as np
    import soundfile as sf
    import torch
    from nemo.collections.asr.models import ASRModel

    modelo = cargar_en_gpu(ASRModel, ASR_MODEL)
    resultado = {}
    for wav in wavs:
        t = time.time()
        audio, sr = sf.read(str(wav), dtype="float32")
        turnos = turnos_de(diar[wav])
        trozos = [
            np.ascontiguousarray(
                audio[max(0, int((x["start"] - margen) * sr)) : int((x["end"] + margen) * sr)]
            )
            for x in turnos
        ]
        with torch.inference_mode():
            out = modelo.transcribe(trozos, source_lang="es", target_lang="es", batch_size=8)
        for turno, hipotesis in zip(turnos, out, strict=True):
            turno["text"] = (
                hipotesis.text if hasattr(hipotesis, "text") else str(hipotesis)
            ).strip()
        resultado[wav] = [x for x in turnos if x["text"]]
        print(f"[asr] {wav.stem}: {len(resultado[wav])} turnos, {time.time() - t:.0f} s")
    del modelo
    vaciar_gpu()
    return resultado


def hhmmss(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def a_markdown(nombre, turnos):
    numeros = {}  # speaker_0 → Hablante 1, en orden de aparición
    bloques = []  # turnos seguidos del mismo hablante se unen en un párrafo
    for t in turnos:
        numeros.setdefault(t["speaker"], len(numeros) + 1)
        if bloques and bloques[-1]["speaker"] == t["speaker"]:
            bloques[-1]["text"] += " " + t["text"]
        else:
            bloques.append(dict(t))
    lineas = [f"# {nombre}", ""]
    for b in bloques:
        lineas += [f"**Hablante {numeros[b['speaker']]}** [{hhmmss(b['start'])}]: {b['text']}", ""]
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audios", type=Path, nargs="+", help="audios de entrada (m4a, mp3, wav…)")
    ap.add_argument("--out", type=Path, default=Path("salida"), help="carpeta de salida")
    args = ap.parse_args()

    modelos = configurar_caches()
    print(f"[modelos] {modelos}")
    comprobar_gpu()
    args.out.mkdir(parents=True, exist_ok=True)

    # Los WAV intermedios viven en un directorio temporal que se borra al salir,
    # también si algo falla: son audio de clientes y no deben quedar copias.
    with tempfile.TemporaryDirectory(prefix="transcribir-") as tmp:
        wavs = {a_wav(a.resolve(), tmp): a for a in args.audios}
        diar = diarizar(list(wavs))
        asr = transcribir(list(wavs), diar)
        for wav, original in wavs.items():
            base = args.out / original.stem
            datos = {"segments": diar[wav], "turns": asr[wav]}
            base.with_suffix(".json").write_text(json.dumps(datos, ensure_ascii=False, indent=1))
            base.with_suffix(".md").write_text(a_markdown(original.stem, asr[wav]))
            print(f"[ok] {base.with_suffix('.md')}")


if __name__ == "__main__":
    main()
