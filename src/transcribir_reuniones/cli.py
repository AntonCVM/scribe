"""Transcribe reuniones en español distinguiendo hablantes, 100 % en local.

- Quién habla: nvidia/Nemotron-3-Diarization (hasta 8 hablantes).
- Qué se dice, dos opciones:
  - DiCoW (por defecto): Whisper condicionado por la diarización, una pasada por hablante;
    recupera lo que se dice aunque se pisen. Corre en su propio entorno (`dicow/`).
  - Canary-1B-v2: ASR con tiempos por palabra; cada palabra se asigna al hablante que domina.
    Más legible en grabaciones limpias, pero en los solapes solo oye la voz dominante.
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


def etiquetas(turnos, nombres=None):
    """speaker_x → "Hablante N" por orden de aparición, o el nombre si se conoce (huellas de voz)."""
    nombres = nombres or {}
    numeros = {}
    for t in turnos:
        numeros.setdefault(t["speaker"], len(numeros) + 1)
    return {h: nombres.get(h) or f"Hablante {n}" for h, n in numeros.items()}


def a_markdown(nombre, turnos, nombres=None):
    et = etiquetas(turnos, nombres)
    lineas = [f"# {nombre}", ""]
    for t in turnos:
        lineas += [f"**{et[t['speaker']]}** [{hhmmss(t['start'])}]: {t['text']}", ""]
    return "\n".join(lineas)


def escribir_markdowns(j, d):
    """Regenera los .md de una transcripción a partir de su JSON (p. ej. tras poner nombres)."""
    nombres = d.get("names")
    j.with_suffix(".md").write_text(a_markdown(j.stem, d["turns"], nombres))
    if "turns_corregidos" in d:
        j.with_name(f"{j.stem}.corregido.md").write_text(
            a_markdown(j.stem, d["turns_corregidos"], nombres)
        )


RAIZ = Path(__file__).resolve().parents[2]  # raíz del repo (aquí está dicow/)


def recortar_repeticiones(palabras, maximo=3, n_max=6):
    """Recorta bucles del decodificador: una palabra o frase repetida más de `maximo` veces
    seguidas ("yo lo sé yo lo sé yo lo sé yo lo sé…", "rey de un rey de un rey de…")."""
    norm = [p.lower().strip(",.;:¿?¡!…") for p in palabras]
    salida, i = [], 0
    while i < len(palabras):
        for n in range(1, n_max + 1):
            reps = 1
            while norm[i + reps * n : i + (reps + 1) * n] == norm[i : i + n]:
                reps += 1
            if reps > maximo:
                salida += palabras[i : i + n * maximo]
                i += n * reps
                break
        else:
            salida.append(palabras[i])
            i += 1
    return salida


def transcribir_dicow(wavs, diar, tmp):
    """Lanza la etapa DiCoW (entorno propio) para todo el lote y devuelve {wav: turnos}."""
    items = [
        {"wav": str(w), "segments": diar[w], "salida": str(Path(tmp) / f"{w.stem}.dicow.json")}
        for w in wavs
    ]
    manifiesto = Path(tmp) / "manifiesto-dicow.json"
    manifiesto.write_text(json.dumps({"items": items}, ensure_ascii=False))
    subprocess.run(
        ["uv", "run", "--frozen", "--project", str(RAIZ / "dicow"),
         "python", str(RAIZ / "dicow" / "dicow_lote.py"), str(manifiesto)],
        check=True,
        env={k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"},  # usa dicow/.venv
    )  # fmt: skip
    resultado = {}
    for w, it in zip(wavs, items, strict=True):
        turnos = []
        for t in json.loads(Path(it["salida"]).read_text())["turns"]:
            t["text"] = " ".join(recortar_repeticiones(t["text"].split()))
            # segmentos seguidos del mismo hablante (sin nadie en medio) en un solo turno
            if (
                turnos
                and turnos[-1]["speaker"] == t["speaker"]
                and t["start"] - turnos[-1]["end"] < 1.5
            ):
                turnos[-1]["text"] += " " + t["text"]
                turnos[-1]["end"] = max(turnos[-1]["end"], t["end"])
            else:
                turnos.append(t)
        resultado[w] = turnos
    return resultado


def identificar_voces(wavs, diar):
    """Si hay huellas de voz guardadas, pone nombre a los hablantes que se parezcan."""
    from transcribir_reuniones import voces

    biblioteca = voces.cargar_biblioteca()
    if not biblioteca:
        return {}, {}
    import soundfile as sf

    modelo = voces.cargar_modelo()
    nombres, puntos = {}, {}
    for w in wavs:
        audio, sr = sf.read(str(w), dtype="float32")
        nombres[w], puntos[w] = voces.identificar(
            voces.huellas(modelo, audio, sr, diar[w]), biblioteca
        )
        print(f"[voces] {w.stem}: {nombres[w] or 'nadie reconocido'}")
    del modelo
    vaciar_gpu()
    return nombres, puntos


def renombrar_acta(j, d, antes):
    """Sustituye en el acta las etiquetas antiguas ("Hablante 2") por los nombres nuevos."""
    import re

    acta = j.with_name(f"{j.stem}.acta.md")
    if not acta.exists():
        return
    texto = acta.read_text()
    despues = etiquetas(d.get("turns_corregidos") or d["turns"], d.get("names"))
    for h, viejo in antes.items():
        if despues.get(h, viejo) != viejo:
            texto = re.sub(rf"\b{re.escape(viejo)}\b", despues[h], texto)
    acta.write_text(texto)


def etapa_llm(jsons, modelo=None, semilla=None, archivo_glosario=None, corregir_=True, acta=False):
    """Etapa LLM sobre transcripciones guardadas, con una sola carga del modelo para el lote:
    glosario común → corrección (`<nombre>.corregido.md`) → acta (`<nombre>.acta.md`)."""
    from transcribir_reuniones import correccion

    semilla = [s.strip() for s in (semilla or "").split(",") if s.strip()]
    if archivo_glosario:  # glosario revisado: se usa tal cual, sin extracción automática
        semilla += [s.strip() for s in archivo_glosario.read_text().splitlines() if s.strip()]
    datos = {j: json.loads(j.read_text()) for j in jsons}
    glosario = semilla
    try:
        if corregir_:
            corregidos, glosario = correccion.corregir(
                {j.stem: d["turns"] for j, d in datos.items()},
                modelo,
                semilla,
                auto=not archivo_glosario,
            )
            for j, d in datos.items():
                d["turns_corregidos"] = corregidos[j.stem]
                d["glosario"] = glosario
                j.write_text(json.dumps(d, ensure_ascii=False, indent=1))
                escribir_markdowns(j, d)
                print(f"[ok] {j.with_name(f'{j.stem}.corregido.md')}")
            g = jsons[0].with_name("glosario.txt")
            g.write_text("\n".join(glosario) + "\n")
            print(f"[ok] {g}")
        if acta:
            lineas = {}
            for j, d in datos.items():
                turnos = d.get("turns_corregidos") or d["turns"]
                et = etiquetas(turnos, d.get("names"))
                lineas[j.stem] = [
                    f"[{hhmmss(t['start'])}] {et[t['speaker']]}: {t['text']}" for t in turnos
                ]
            actas = correccion.generar_actas(lineas, modelo, glosario)
            for j in datos:
                if j.stem in actas:
                    md = j.with_name(f"{j.stem}.acta.md")
                    md.write_text(f"# Acta: {j.stem}\n\n{actas[j.stem]}\n")
                    print(f"[ok] {md}")
    finally:
        correccion.descargar(modelo)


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
        "--asr",
        choices=["dicow", "canary"],
        default="dicow",
        help="dicow: mejor con solapes (por defecto); canary: más legible en audio limpio",
    )
    ap.add_argument(
        "--corregir", action="store_true", help="al final, corregir con un LLM local (Ollama)"
    )
    ap.add_argument(
        "--acta", action="store_true", help="al final, redactar el acta de cada reunión (LLM local)"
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
        nombres, puntos = identificar_voces(list(wavs), diar)
        if args.asr == "dicow":
            turnos_de_wav = transcribir_dicow(list(wavs), diar, tmp)
            palabras = {}
        else:
            palabras = transcribir(list(wavs), diar)
            turnos_de_wav = {w: turnos_de(palabras[w], diar[w]) for w in wavs}
        for wav, original in wavs.items():
            base = args.out / original.stem
            turnos = turnos_de_wav[wav]
            datos = {
                "audio": str(original.resolve()),
                "asr": args.asr,
                "segments": diar[wav],
                "names": nombres.get(wav, {}),
                "voice_scores": puntos.get(wav, {}),
                "words": palabras.get(wav, []),
                "turns": turnos,
            }
            j = base.with_suffix(".json")
            j.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
            escribir_markdowns(j, datos)
            jsons.append(j)
            print(f"[ok] {base.with_suffix('.md')}")
    if args.corregir or args.acta:
        etapa_llm(jsons, args.llm, args.glosario, args.glosario_archivo, args.corregir, args.acta)


def main_corregir():
    ap = argparse.ArgumentParser(
        description="Etapa LLM sobre transcripciones ya hechas: corrección y/o acta"
    )
    ap.add_argument("jsons", type=Path, nargs="+", help="salida/<nombre>.json de transcribir")
    ap.add_argument("--acta", action="store_true", help="redactar también el acta")
    ap.add_argument(
        "--solo-acta", action="store_true", help="solo el acta (usa la corrección previa si hay)"
    )
    opciones_llm(ap)
    args = ap.parse_args()
    etapa_llm(
        args.jsons,
        args.llm,
        args.glosario,
        args.glosario_archivo,
        corregir_=not args.solo_acta,
        acta=args.acta or args.solo_acta,
    )


def main_nombrar():
    ap = argparse.ArgumentParser(
        description="Pone nombre a hablantes y guarda su huella de voz (con su consentimiento)"
    )
    ap.add_argument("json", type=Path, help="salida/<nombre>.json de transcribir")
    ap.add_argument("asignaciones", nargs="+", help='speaker_1=Ángel "speaker_3=Ana López"')
    ap.add_argument("--audio", type=Path, help="audio original, si el JSON no lo recuerda")
    ap.add_argument(
        "--sin-guardar",
        action="store_true",
        help="solo renombrar esta reunión, sin guardar huellas en la biblioteca",
    )
    args = ap.parse_args()
    from transcribir_reuniones import voces

    d = json.loads(args.json.read_text())
    asignaciones = dict(a.split("=", 1) for a in args.asignaciones)
    desconocidos = set(asignaciones) - {s["speaker"] for s in d["segments"]}
    if desconocidos:
        raise SystemExit(f"No están en la diarización: {', '.join(sorted(desconocidos))}")
    antes = etiquetas(d.get("turns_corregidos") or d["turns"], d.get("names"))
    d["names"] = {**d.get("names", {}), **asignaciones}

    if not args.sin_guardar:
        configurar_caches()
        comprobar_gpu(minimo_gb=2)
        import soundfile as sf

        audio_original = args.audio or Path(d.get("audio", ""))
        if not audio_original.is_file():
            raise SystemExit("No encuentro el audio original: pásalo con --audio.")
        with tempfile.TemporaryDirectory(prefix="nombrar-") as tmp:
            audio, sr = sf.read(str(a_wav(audio_original, tmp)), dtype="float32")
        modelo = voces.cargar_modelo()
        nuevas = voces.huellas(modelo, audio, sr, d["segments"], list(asignaciones))
        biblioteca = voces.cargar_biblioteca()
        for h, nombre in asignaciones.items():
            if h in nuevas:
                voces.anadir(biblioteca, nombre, nuevas[h], args.json.stem)
                print(f"[voces] huella de {nombre} guardada ({h})")
            else:
                print(f"[voces] {h} no tiene tramos sin solape: {nombre} no se guarda")
        voces.guardar_biblioteca(biblioteca)

    args.json.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    escribir_markdowns(args.json, d)
    renombrar_acta(args.json, d, antes)
    print(f"[ok] nombres aplicados en {args.json.stem}")


if __name__ == "__main__":
    main()
