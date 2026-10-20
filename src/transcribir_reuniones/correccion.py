"""Corrección conservadora de la transcripción con un LLM local (Ollama).

Solo arregla errores de reconocimiento evidentes y la puntuación; nunca cambia hablantes,
tiempos ni el número de turnos. Cada línea corregida se compara con la original y, si cambia
demasiado, se conserva la original: mejor un error de ASR que una frase inventada.
"""

import difflib
import json
import os
import re
import time
import urllib.request

LLM_POR_DEFECTO = "qwen3.8:27b-q6-mtp"

# El modelo a veces repite el prefijo de la entrada ("3. [speaker_1] …").
PREFIJO = re.compile(r"^\s*\d+\.\s*\[[^\]]*\]\s*")

INSTRUCCIONES = """\
Eres corrector de transcripciones automáticas de reuniones en español de España.
Recibes turnos numerados con el hablante entre corchetes. Devuelve el texto de cada turno
corregido, en el mismo orden y con exactamente el mismo número de turnos.

Corrige SOLO:
- Palabras mal reconocidas cuando el contexto deja claro cuál era la correcta
  (p. ej. "planes de habilidad" → "planes de viabilidad" si se habla de microcréditos).
- Puntuación, mayúsculas y tildes.

NO hagas nunca:
- Resumir, reformular, mejorar el estilo ni quitar muletillas, repeticiones o frases a medias:
  es habla espontánea y debe seguir pareciéndolo.
- Añadir información que no esté en el turno.
- Mover texto de un turno a otro, unir o partir turnos.
- Expandir siglas ni añadir explicaciones, aunque aparezcan en la lista de términos.
Cada elemento de la respuesta es solo el texto del turno, sin el número ni el hablante.
Si dudas, deja la palabra como está.
"""


def _peticion(url, datos, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(datos).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _bloques(turnos, max_palabras=600):
    bloque, palabras = [], 0
    for i, t in enumerate(turnos):
        n = len(t["text"].split())
        if bloque and palabras + n > max_palabras:
            yield bloque
            bloque, palabras = [], 0
        bloque.append(i)
        palabras += n
    if bloque:
        yield bloque


def corregir(turnos_por_archivo, modelo=None, glosario=None, umbral=0.6):
    """Devuelve {archivo: turnos corregidos}. Una sola carga del LLM para todos los archivos."""
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if not host.startswith("http"):
        host = f"http://{host}"
    modelo = modelo or LLM_POR_DEFECTO
    sistema = INSTRUCCIONES + (
        f"\nTérminos y nombres propios que aparecen en la reunión: {glosario}\n" if glosario else ""
    )
    resultado = {}
    for archivo, turnos in turnos_por_archivo.items():
        t0 = time.time()
        corregidos = [dict(t) for t in turnos]
        cambiadas = rechazadas = bloques_fallidos = 0
        for idx in _bloques(turnos):
            entrada = "\n".join(f"{k + 1}. [{turnos[i]['speaker']}] {turnos[i]['text']}"
                                for k, i in enumerate(idx))  # fmt: skip
            esquema = {
                "type": "object",
                "properties": {
                    "turnos": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": len(idx),
                        "maxItems": len(idx),
                    }
                },
                "required": ["turnos"],
            }
            try:
                r = _peticion(
                    f"{host}/api/chat",
                    {
                        "model": modelo,
                        "messages": [
                            {"role": "system", "content": sistema},
                            {"role": "user", "content": entrada},
                        ],
                        "format": esquema,
                        "think": False,
                        "stream": False,
                        "options": {"temperature": 0},
                    },
                )
                salida = json.loads(r["message"]["content"])["turnos"]
            except (OSError, KeyError, ValueError) as e:
                print(f"[llm] {archivo}: bloque sin corregir ({e})")
                bloques_fallidos += 1
                continue
            if len(salida) != len(idx):
                bloques_fallidos += 1
                continue
            for i, nuevo in zip(idx, salida, strict=True):
                nuevo = PREFIJO.sub("", nuevo).strip()
                original = turnos[i]["text"]
                if nuevo == original:
                    continue
                if difflib.SequenceMatcher(None, original.lower(), nuevo.lower()).ratio() < umbral:
                    rechazadas += 1  # cambia demasiado: posible invención
                    continue
                corregidos[i]["text"] = nuevo
                cambiadas += 1
        resultado[archivo] = corregidos
        print(
            f"[llm] {archivo}: {cambiadas} turnos corregidos, {rechazadas} cambios rechazados, "
            f"{bloques_fallidos} bloques fallidos, {time.time() - t0:.0f} s"
        )
    try:  # descargar el modelo: deja la VRAM libre al terminar
        _peticion(f"{host}/api/generate", {"model": modelo, "keep_alive": 0}, timeout=60)
    except OSError:
        pass
    return resultado
