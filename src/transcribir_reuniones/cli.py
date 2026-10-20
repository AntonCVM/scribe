"""Transcribe reuniones en español distinguiendo hablantes, 100 % en local.

- Quién habla: nvidia/Nemotron-3-Diarization (hasta 8 hablantes).
- Qué se dice: nvidia/canary-1b-v2 (ASR en español con marcas de tiempo por palabra).
Cada palabra se asigna al hablante cuyo segmento la solapa más.
"""

import argparse
import functools
import gc
import itertools
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

DIAR_MODEL = "nvidia/Nemotron-3-Diarization"
ASR_MODEL = "nvidia/canary-1b-v2"

print = functools.partial(print, flush=True)  # progreso visible en logs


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


def tramos_de_voz(segmentos):
    """Unión de los segmentos de todos los hablantes: los intervalos en que alguien habla."""
    tramos = []
    for s in sorted(segmentos, key=lambda s: s["start"]):
        if tramos and s["start"] <= tramos[-1][1]:
            tramos[-1][1] = max(tramos[-1][1], s["end"])
        else:
            tramos.append([s["start"], s["end"]])
    return tramos


def ventanas_de(segmentos, duracion, maximo=40.0):
    """Parte la grabación en ventanas de ≤`maximo` s cortando en silencios (nadie habla).

    Cada palabra se transcribe una sola vez y con contexto, y la memoria de GPU queda
    acotada sea cual sea la duración. 40 s es la duración máxima con la que se entrenó
    Canary. Solo si alguien habla más de `maximo` s sin ninguna pausa se corta a mitad de voz.
    """
    ventanas, inicio, fin_voz = [], 0.0, None
    for a, b in tramos_de_voz(segmentos):
        if fin_voz is not None and b - inicio > maximo:
            corte = (fin_voz + a) / 2  # mitad del silencio
            ventanas.append((inicio, corte))
            inicio = corte
        while b - inicio > maximo:  # monólogo sin pausas: corte duro
            ventanas.append((inicio, inicio + maximo))
            inicio += maximo
        fin_voz = b
    ventanas.append((inicio, duracion))
    return [(a, b) for a, b in ventanas if b - a > 0.1]


def corte_central(segmentos, a, b):
    """El punto de silencio dentro de (a, b) más cercano al centro; si no hay, el centro."""
    centro = (a + b) / 2
    tramos = [t for t in tramos_de_voz(segmentos) if t[1] > a and t[0] < b]
    silencios = [(x[1] + y[0]) / 2 for x, y in itertools.pairwise(tramos) if a < x[1] < y[0] < b]
    return min(silencios, key=lambda c: abs(c - centro), default=centro)


def transcribir_ventana(modelo, audio, sr, segmentos, a, b):
    """Palabras con tiempos absolutos de la ventana (a, b).

    A veces Canary devuelve el texto pero la alineación de tiempos sale vacía (visto en
    ventanas con mucho solape de voces). Entonces se parte la ventana en dos por un silencio
    y se reintenta; si ni así, se reparten las palabras uniformemente y se avisa.
    """
    import torch

    with torch.inference_mode():
        (hip,) = modelo.transcribe(
            [audio[int(a * sr) : int(b * sr)]],
            source_lang="es",
            target_lang="es",
            timestamps=True,
            batch_size=1,
            verbose=False,
        )
    con_tiempo = hip.timestamp["word"]
    texto = hip.text.split()
    if con_tiempo or not texto:
        return [
            {"word": w["word"], "start": a + w["start"], "end": a + w["end"]} for w in con_tiempo
        ]
    if b - a > 8:
        c = corte_central(segmentos, a, b)
        return transcribir_ventana(modelo, audio, sr, segmentos, a, c) + transcribir_ventana(
            modelo, audio, sr, segmentos, c, b
        )
    print(f"[aviso] {a:.0f}-{b:.0f} s: sin tiempos por palabra, repartidos uniformemente")
    paso = (b - a) / len(texto)
    return [
        {"word": w, "start": a + i * paso, "end": a + (i + 1) * paso} for i, w in enumerate(texto)
    ]


def transcribir(wavs, diar):
    import soundfile as sf
    from nemo.collections.asr.models import ASRModel

    modelo = cargar_en_gpu(ASRModel, ASR_MODEL)
    resultado = {}
    for wav in wavs:
        t = time.time()
        audio, sr = sf.read(str(wav), dtype="float32")
        ventanas = ventanas_de(diar[wav], len(audio) / sr)
        palabras = []
        for a, b in ventanas:
            palabras += transcribir_ventana(modelo, audio, sr, diar[wav], a, b)
        resultado[wav] = palabras
        print(
            f"[asr] {wav.stem}: {len(ventanas)} ventanas, {len(palabras)} palabras, "
            f"{time.time() - t:.0f} s"
        )
    del modelo
    vaciar_gpu()
    return resultado


def solapes(palabra, segmentos):
    """Segundos de la palabra que caen en cada hablante. Si ninguno, el más cercano con 0."""
    por_hablante = {}
    for s in segmentos:
        solape = min(palabra["end"], s["end"]) - max(palabra["start"], s["start"])
        if solape > 0:
            por_hablante[s["speaker"]] = por_hablante.get(s["speaker"], 0.0) + solape
    if not por_hablante and segmentos:
        medio = (palabra["start"] + palabra["end"]) / 2
        cercano = min(segmentos, key=lambda s: min(abs(medio - s["start"]), abs(medio - s["end"])))
        por_hablante[cercano["speaker"]] = 0.0
    return por_hablante or {"?": 0.0}


def sin_bucles(palabras, maximo=4):
    """Recorta repeticiones degeneradas del decodificador ("no, no, no, no, no, …")."""
    limpias, racha = [], 0
    for p in palabras:
        igual = (
            limpias
            and p["word"].strip(",.¿?¡!").lower() == limpias[-1]["word"].strip(",.¿?¡!").lower()
        )
        racha = racha + 1 if igual else 1
        if racha <= maximo:
            limpias.append(p)
    return limpias


def frases_de(palabras, pausa=0.5):
    """Agrupa palabras en frases: corta tras puntuación final o en pausas de ≥`pausa` s.

    Canary a veces no puntúa tramos largos; sin cortar en pausas, una "frase" podría abarcar
    a varios hablantes y el voto por frase se la daría entera al dominante.
    """
    frases, actual = [], []
    for p, siguiente in zip(palabras, palabras[1:] + [None], strict=True):
        actual.append(p)
        fin_frase = p["word"].rstrip("\"'»)").endswith((".", "?", "!", "…"))
        if fin_frase or siguiente is None or siguiente["start"] - p["end"] >= pausa:
            frases.append(actual)
            actual = []
    return frases


def asignar_hablantes(palabras, segmentos, dominio=0.7, isla=2):
    """Hablante de cada palabra, suavizado.

    Los bordes de la diarización no son exactos a nivel de palabra, así que una frase se
    asigna entera a quien tenga ≥`dominio` de su tiempo; si nadie domina (se pisan de
    verdad) se queda palabra a palabra. Después, islas de ≤`isla` palabras entre dos tramos
    del mismo hablante pasan a ese hablante.
    """
    hablantes = []
    for frase in frases_de(palabras):
        por_palabra = [solapes(p, segmentos) for p in frase]
        total = {}
        for d in por_palabra:
            for h, x in d.items():
                total[h] = total.get(h, 0.0) + x
        suma = sum(total.values())
        lider = max(total, key=total.get)
        if suma > 0 and total[lider] / suma >= dominio:
            hablantes += [lider] * len(frase)
        else:
            hablantes += [max(d, key=d.get) for d in por_palabra]
    # islas: runs cortos encajados entre el mismo hablante
    runs = []
    for h in hablantes:
        if runs and runs[-1][0] == h:
            runs[-1][1] += 1
        else:
            runs.append([h, 1])
    for i in range(1, len(runs) - 1):
        if runs[i][1] <= isla and runs[i - 1][0] == runs[i + 1][0]:
            runs[i][0] = runs[i - 1][0]
    return [h for h, n in runs for _ in range(n)]


def turnos_de(palabras, segmentos):
    """Asigna cada palabra a su hablante y agrupa las seguidas del mismo en turnos."""
    palabras = sin_bucles(palabras)
    turnos = []
    for p, h in zip(palabras, asignar_hablantes(palabras, segmentos), strict=True):
        if turnos and turnos[-1]["speaker"] == h:
            turnos[-1]["words"].append(p["word"])
            turnos[-1]["end"] = p["end"]
        else:
            turnos.append(
                {"speaker": h, "start": p["start"], "end": p["end"], "words": [p["word"]]}
            )
    return [
        {
            "speaker": t["speaker"],
            "start": t["start"],
            "end": t["end"],
            "text": " ".join(t["words"]),
        }
        for t in turnos
    ]


def hhmmss(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def a_markdown(nombre, turnos):
    numeros = {}  # speaker_0 → Hablante 1, en orden de aparición
    lineas = [f"# {nombre}", ""]
    for t in turnos:
        n = numeros.setdefault(t["speaker"], len(numeros) + 1)
        lineas += [f"**Hablante {n}** [{hhmmss(t['start'])}]: {t['text']}", ""]
    return "\n".join(lineas)


def corregir_jsons(jsons, modelo=None, semilla=None, archivo_glosario=None):
    """Paso LLM sobre transcripciones ya guardadas.

    Escribe `<nombre>.corregido.md` y el glosario común del lote en `glosario.txt`.
    """
    from transcribir_reuniones.correccion import corregir

    semilla = [s.strip() for s in (semilla or "").split(",") if s.strip()]
    if archivo_glosario:  # glosario revisado: se usa tal cual, sin extracción automática
        semilla += [s.strip() for s in archivo_glosario.read_text().splitlines() if s.strip()]
    datos = {j: json.loads(j.read_text()) for j in jsons}
    corregidos, glosario = corregir(
        {j.stem: d["turns"] for j, d in datos.items()}, modelo, semilla, auto=not archivo_glosario
    )
    for j, d in datos.items():
        d["turns_corregidos"] = corregidos[j.stem]
        d["glosario"] = glosario
        j.write_text(json.dumps(d, ensure_ascii=False, indent=1))
        md = j.with_name(f"{j.stem}.corregido.md")
        md.write_text(a_markdown(j.stem, corregidos[j.stem]))
        print(f"[ok] {md}")
    g = jsons[0].with_name("glosario.txt")
    g.write_text("\n".join(glosario) + "\n")
    print(f"[ok] {g}")


def opciones_llm(ap):
    ap.add_argument("--llm", help="modelo de Ollama para la corrección (por defecto qwen3.8 q6)")
    ap.add_argument(
        "--glosario",
        help="semilla del glosario: nombres y términos separados por comas (el LLM añade más)",
    )
    ap.add_argument(
        "--glosario-archivo",
        type=Path,
        help="glosario revisado, un término por línea: se usa solo ese, sin extracción automática",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audios", type=Path, nargs="+", help="audios de entrada (m4a, mp3, wav…)")
    ap.add_argument("--out", type=Path, default=Path("salida"), help="carpeta de salida")
    ap.add_argument(
        "--corregir", action="store_true", help="al final, corregir con un LLM local (Ollama)"
    )
    opciones_llm(ap)
    args = ap.parse_args()

    modelos = configurar_caches()
    print(f"[modelos] {modelos}")
    comprobar_gpu()
    args.out.mkdir(parents=True, exist_ok=True)

    # Una etapa tras otra para todos los audios: cada modelo se carga una sola vez.
    # Los WAV intermedios viven en un directorio temporal que se borra al salir,
    # también si algo falla: son audio de clientes y no deben quedar copias.
    jsons = []
    with tempfile.TemporaryDirectory(prefix="transcribir-") as tmp:
        wavs = {a_wav(a.resolve(), tmp): a for a in args.audios}
        diar = diarizar(list(wavs))
        asr = transcribir(list(wavs), diar)
        for wav, original in wavs.items():
            base = args.out / original.stem
            turnos = turnos_de(asr[wav], diar[wav])
            datos = {"segments": diar[wav], "words": asr[wav], "turns": turnos}
            j = base.with_suffix(".json")
            j.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
            base.with_suffix(".md").write_text(a_markdown(original.stem, turnos))
            jsons.append(j)
            print(f"[ok] {base.with_suffix('.md')}")
    if args.corregir:
        corregir_jsons(jsons, args.llm, args.glosario, args.glosario_archivo)


def main_corregir():
    ap = argparse.ArgumentParser(description="Corrige con un LLM local transcripciones ya hechas")
    ap.add_argument("jsons", type=Path, nargs="+", help="salida/<nombre>.json de transcribir")
    opciones_llm(ap)
    args = ap.parse_args()
    corregir_jsons(args.jsons, args.llm, args.glosario, args.glosario_archivo)


if __name__ == "__main__":
    main()
