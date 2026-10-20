"""Corrección conservadora de la transcripción con un LLM local (Ollama).

Solo arregla errores de reconocimiento evidentes y la puntuación; nunca cambia hablantes,
tiempos ni el número de turnos. Cada cambio se filtra palabra a palabra (`aplicar_con_filtro`):
si no parece una corrección de reconocimiento, se conserva el original: mejor un error de ASR
que una frase inventada.
"""

import difflib
import functools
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
- Puntuación, mayúsculas y tildes. Si el turno llega sin puntuación ni mayúsculas (pasa con
  algunos modelos de reconocimiento), añádelas.

NO hagas nunca:
- Resumir, reformular, mejorar el estilo ni quitar muletillas, repeticiones o frases a medias:
  es habla espontánea y debe seguir pareciéndolo.
- Añadir información que no esté en el turno.
- Mover texto de un turno a otro, unir o partir turnos.
- Expandir siglas ni añadir explicaciones, aunque aparezcan en la lista de términos.
Cada elemento de la respuesta es solo el texto del turno, sin el número ni el hablante.
Si dudas, deja la palabra como está.
"""

print = functools.partial(print, flush=True)  # progreso visible en logs


def _norm(palabra):
    return palabra.lower().strip(",.;:¿?¡!…«»\"'()")


def aplicar_con_filtro(original, corregido, similitud=0.5, max_insercion=1):
    """Aplica solo los cambios del LLM que parecen correcciones de reconocimiento.

    - Puntuación, tildes y mayúsculas: siempre (la palabra normalizada no cambia).
    - Sustituciones: solo si se parecen en letras (≥`similitud`); "Forbes" → "Forms" sí,
      "borneo" → "Registro Mercantil" no.
    - Insertar o borrar: como mucho `max_insercion` palabras seguidas.
    Devuelve (texto, cambios aceptados, cambios rechazados).
    """
    wa, wb = original.split(), corregido.split()
    sm = difflib.SequenceMatcher(None, [_norm(w) for w in wa], [_norm(w) for w in wb])
    salida, aceptados, rechazados = [], 0, 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = wa[i1:i2], wb[j1:j2]
        if op == "equal":
            salida += b  # conserva la puntuación/mayúsculas corregidas
            continue
        if op == "replace":
            ok = (
                difflib.SequenceMatcher(
                    None, " ".join(map(_norm, a)), " ".join(map(_norm, b))
                ).ratio()
                >= similitud
            )
        else:  # insert / delete
            ok = max(len(a), len(b)) <= max_insercion
        if ok:
            salida += b
            aceptados += 1
        else:
            salida += a
            rechazados += 1
    return " ".join(salida), aceptados, rechazados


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


EXTRAER = """\
Lees un fragmento de la transcripción automática de una reunión en español de España.
Lista los nombres propios (personas, organizaciones, lugares, productos, herramientas), las
siglas y los términos técnicos o del sector que aparecen. Si uno está claramente mal reconocido
(suena parecido a un nombre o término real que encaja en el contexto), escribe la forma correcta.
No incluyas palabras comunes ni frases. Cada elemento es un término, sin explicaciones.
"""

CONSOLIDAR = """\
Recibes términos extraídos de varias transcripciones de reuniones relacionadas. Devuelve el
glosario final: une duplicados y variantes del mismo término en su forma correcta. Descarta
palabras comunes, fragmentos sin sentido y siglas o nombres que no reconozcas como reales: muchos
candidatos son errores de reconocimiento y un término falso en el glosario provoca correcciones
falsas. Ante la duda, fuera. Cada elemento es un término, sin explicaciones ni siglas expandidas.
"""


def _lista(campo, minimo=0, maximo=None):
    lista = {"type": "array", "items": {"type": "string"}, "minItems": minimo}
    if maximo is not None:
        lista["maxItems"] = maximo
    return {"type": "object", "properties": {campo: lista}, "required": [campo]}


def _chat(host, modelo, sistema, usuario, esquema, campo):
    r = _peticion(
        f"{host}/api/chat",
        {
            "model": modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            "format": esquema,
            "think": False,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096},
        },
    )
    return json.loads(r["message"]["content"])[campo]


def _chat_texto(host, modelo, sistema, usuario):
    r = _peticion(
        f"{host}/api/chat",
        {
            "model": modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            "think": False,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 16384, "num_predict": 4096},
        },
    )
    return r["message"]["content"].strip()


def extraer_glosario(host, modelo, turnos_por_archivo, semilla=(), max_palabras=2500):
    """Glosario común del lote: términos por fragmento y una consolidación final."""
    t0 = time.time()
    candidatos = list(semilla)
    for turnos in turnos_por_archivo.values():
        texto = " ".join(t["text"] for t in turnos).split()
        for i in range(0, len(texto), max_palabras):
            fragmento = " ".join(texto[i : i + max_palabras])
            try:
                candidatos += _chat(
                    host, modelo, EXTRAER, fragmento, _lista("terminos"), "terminos"
                )
            except (OSError, KeyError, ValueError) as e:
                print(f"[llm] glosario: fragmento sin extraer ({e})")
    unicos = list(dict.fromkeys(c.strip() for c in candidatos if c.strip()))
    try:
        glosario = _chat(
            host,
            modelo,
            CONSOLIDAR,
            "\n".join(unicos),
            _lista("glosario", maximo=80),
            "glosario",
        )
    except (OSError, KeyError, ValueError) as e:
        print(f"[llm] glosario: sin consolidar ({e})")
        glosario = unicos
    # la semilla del usuario manda: siempre dentro y con su grafía
    glosario = list(dict.fromkeys([*semilla, *(g.strip() for g in glosario if g.strip())]))
    print(
        f"[llm] glosario: {len(unicos)} candidatos → {len(glosario)} términos, {time.time() - t0:.0f} s"
    )
    return glosario


def host_ollama():
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    return host if host.startswith("http") else f"http://{host}"


def descargar(modelo=None):
    """Descarga el LLM de la VRAM al terminar la etapa (si Ollama no lo tiene fijado)."""
    try:
        _peticion(
            f"{host_ollama()}/api/generate",
            {"model": modelo or LLM_POR_DEFECTO, "keep_alive": 0},
            timeout=60,
        )
    except OSError:
        pass


def corregir(turnos_por_archivo, modelo=None, semilla=(), auto=True):
    """Glosario común + corrección de todo el lote con una sola carga del LLM.

    Con `auto=False` el glosario es exactamente `semilla` (p. ej. uno ya revisado a mano).

    Devuelve ({archivo: turnos corregidos}, glosario).
    """
    host = host_ollama()
    modelo = modelo or LLM_POR_DEFECTO
    if auto:
        glosario = extraer_glosario(host, modelo, turnos_por_archivo, semilla)
    else:
        glosario = list(semilla)
    sistema = INSTRUCCIONES + (
        f"\nTérminos y nombres propios de estas reuniones: {', '.join(glosario)}\n"
        if glosario
        else ""
    )
    resultado = {}
    for archivo, turnos in turnos_por_archivo.items():
        t0 = time.time()
        corregidos = [dict(t) for t in turnos]
        cambiadas = rechazadas = bloques_fallidos = 0
        pendientes = list(_bloques(turnos))
        while pendientes:
            idx = pendientes.pop(0)
            entrada = "\n".join(f"{k + 1}. [{turnos[i]['speaker']}] {turnos[i]['text']}"
                                for k, i in enumerate(idx))  # fmt: skip
            try:
                salida = _chat(
                    host, modelo, sistema, entrada, _lista("turnos", len(idx), len(idx)), "turnos"
                )
                if len(salida) != len(idx):
                    raise ValueError("número de turnos distinto")
            except (OSError, KeyError, ValueError) as e:
                # con temperatura 0 repetir la misma petición da lo mismo: se parte el bloque
                if len(idx) > 1:
                    print(f"[llm] {archivo}: bloque de {len(idx)} turnos fallido ({e}), se parte")
                    mitad = len(idx) // 2
                    pendientes[:0] = [idx[:mitad], idx[mitad:]]
                else:
                    bloques_fallidos += 1
                continue
            for i, nuevo in zip(idx, salida, strict=True):
                original = turnos[i]["text"]
                texto, ok, no = aplicar_con_filtro(original, PREFIJO.sub("", nuevo).strip())
                cambiadas += ok
                rechazadas += no
                corregidos[i]["text"] = texto
        resultado[archivo] = corregidos
        print(
            f"[llm] {archivo}: {cambiadas} cambios aceptados, {rechazadas} rechazados, "
            f"{bloques_fallidos} bloques fallidos, {time.time() - t0:.0f} s"
        )
    return resultado, glosario


NOTAS_FRAGMENTO = """\
Lees un fragmento de la transcripción automática de una reunión en español (puede tener errores
de reconocimiento). Cada línea es "[hh:mm:ss] Hablante: texto". Toma notas para redactar después
el acta, en viñetas breves y con la hora entre corchetes:
- Temas tratados.
- Decisiones tomadas.
- Tareas o compromisos (quién, qué, plazo si se dice).
- Datos concretos: cifras, fechas, nombres de herramientas, organismos, programas.
- Preguntas o asuntos que quedan abiertos.
- Pistas sobre quién es cada hablante (nombre si alguien le llama, rol, organización).
Usa solo lo que está en el fragmento; no inventes. Si algo no se entiende, omítelo.
"""

ACTA = """\
Redactas el acta de una reunión en español de España a partir de notas tomadas por fragmentos.
Formato Markdown, exactamente con estas secciones:

## Participantes
Cada hablante con su etiqueta tal cual (p. ej. "Hablante 2") y, si las notas lo permiten, nombre,
rol u organización. No inventes nombres.
## Resumen
5–10 líneas: para qué fue la reunión y qué salió de ella.
## Temas tratados
## Decisiones
## Tareas y próximos pasos
Tabla: Responsable | Tarea | Plazo | Referencia ([hh:mm:ss]). Si no se sabe el responsable o el
plazo, "sin asignar" / "—".
## Datos y cifras mencionados
## Cuestiones abiertas

Reglas: solo información presente en las notas; nada inventado ni supuesto. Mantén las horas de
referencia. Si una sección queda vacía, escribe "Nada destacable".
"""


def generar_actas(lineas_por_archivo, modelo=None, glosario=(), max_palabras=3000):
    """Acta por reunión: notas por fragmentos y síntesis final, con el LLM ya cargado.

    `lineas_por_archivo`: {archivo: ["[hh:mm:ss] Hablante N: texto", ...]}.
    Devuelve {archivo: markdown}.
    """
    host = host_ollama()
    modelo = modelo or LLM_POR_DEFECTO
    extra = (
        f"\nTérminos y nombres propios de estas reuniones: {', '.join(glosario)}\n"
        if glosario
        else ""
    )
    actas = {}
    for archivo, lineas in lineas_por_archivo.items():
        t0 = time.time()
        fragmentos, actual, n = [], [], 0
        for linea in lineas:
            actual.append(linea)
            n += len(linea.split())
            if n >= max_palabras:
                fragmentos.append(actual)
                actual, n = [], 0
        if actual:
            fragmentos.append(actual)
        notas = []
        for k, frag in enumerate(fragmentos, 1):
            try:
                notas.append(
                    f"### Fragmento {k}\n"
                    + _chat_texto(host, modelo, NOTAS_FRAGMENTO + extra, "\n".join(frag))
                )
            except (OSError, KeyError, ValueError) as e:
                print(f"[llm] {archivo}: notas del fragmento {k} fallidas ({e})")
        try:
            actas[archivo] = _chat_texto(host, modelo, ACTA + extra, "\n\n".join(notas))
        except (OSError, KeyError, ValueError) as e:
            print(f"[llm] {archivo}: acta fallida ({e})")
            continue
        print(f"[llm] {archivo}: acta ({len(fragmentos)} fragmentos), {time.time() - t0:.0f} s")
    return actas
