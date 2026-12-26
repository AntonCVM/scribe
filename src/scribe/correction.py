"""Conservative correction of the transcript, minutes and summaries, with a local LLM (Ollama).

Correction only fixes obvious recognition errors and punctuation; it never changes speakers,
times or the number of turns. Every change is filtered word by word (`apply_with_filter`):
if it does not look like a recognition fix, the original is kept — better an ASR error than
an invented sentence.

Translation (`translate`) is a separate pass, after the correction and block by block like
it: it cannot go through the word filter, so the corrected original is kept next to it.

The prompts exist in Spanish (default, tuned for Spanish from Spain) and in English, which
is language-neutral. Correction and glossary follow the language of the transcript
(`prompt_lang`); translation, minutes and summary follow the language they write in: Spanish
prompts for Spanish, the English ones (with `{language}` filled in) for any other.

Minutes and summary come from the same material: the transcript itself when it fits in one
fragment (summary only), otherwise notes taken fragment by fragment, then one synthesis.
"""

import difflib
import functools
import json
import os
import re
import time
import urllib.request

from scribe import render

DEFAULT_LLM = "qwen3.8:27b-q6-mtp"

# The model sometimes echoes the input prefix ("3. [speaker_1] …").
PREFIX = re.compile(r"^\s*\d+\.\s*\[[^\]]*\]\s*")

PROMPTS = {
    "es": {
        "correct": """\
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
""",
        "extract": """\
Lees un fragmento de la transcripción automática de una reunión en español de España.
Lista los nombres propios (personas, organizaciones, lugares, productos, herramientas), las
siglas y los términos técnicos o del sector que aparecen. Si uno está claramente mal reconocido
(suena parecido a un nombre o término real que encaja en el contexto), escribe la forma correcta.
No incluyas palabras comunes ni frases. Cada elemento es un término, sin explicaciones.
""",
        "consolidate": """\
Recibes términos extraídos de varias transcripciones de reuniones relacionadas. Devuelve el
glosario final: une duplicados y variantes del mismo término en su forma correcta. Descarta
palabras comunes, fragmentos sin sentido y siglas o nombres que no reconozcas como reales: muchos
candidatos son errores de reconocimiento y un término falso en el glosario provoca correcciones
falsas. Ante la duda, fuera. Cada elemento es un término, sin explicaciones ni siglas expandidas.
""",
        "notes": """\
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
""",
        "minutes": """\
Redactas el acta de una reunión en español de España a partir de notas tomadas por fragmentos.
Formato Markdown, exactamente con estas secciones:

## Participantes
Cada hablante con su etiqueta tal cual (p. ej. "Speaker 2") y, si las notas lo permiten, nombre,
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
""",
        "summary": """\
Resumes en español de España una grabación transcrita automáticamente (puede tener errores de
reconocimiento): una nota de voz, una charla, una entrevista, un vídeo o una conversación.
Recibes la transcripción ("[hh:mm:ss] Hablante: texto") o, si era larga, notas tomadas por
fragmentos.

Escribe un resumen en prosa, sin encabezados ni listas: la idea principal primero y después lo
importante (datos concretos, conclusiones, lo que se pide o se propone). Ajusta la longitud a la
grabación: una o dos frases para un mensaje breve, como mucho tres párrafos cortos para una
grabación larga. Si hablan varias personas, di quién sostiene qué con su etiqueta tal cual
(p. ej. "Speaker 2"); si habla una sola, no la menciones.

Reglas: solo lo que está en el texto; nada inventado ni supuesto. Sin horas de referencia.
""",
        "translate": """\
Traduces al español de España transcripciones automáticas de reuniones (pueden tener errores
de reconocimiento). Recibes turnos numerados con el hablante entre corchetes. Devuelve la
traducción de cada turno, en el mismo orden y con exactamente el mismo número de turnos.

- Traduce con fidelidad y en registro hablado: es habla espontánea y debe seguir pareciéndolo.
  No resumas, no mejores el estilo, no quites muletillas ni repeticiones, no completes frases a
  medias.
- No añadas información ni explicaciones. No muevas texto de un turno a otro.
- Nombres propios, organizaciones, productos y siglas: tal cual; no traduzcas ni expandas siglas.
- Si un turno ya está en español, devuélvelo igual.
Cada elemento de la respuesta es solo el texto del turno, sin el número ni el hablante.
""",
        "terms": "Términos y nombres propios de estas reuniones",
        "chunk": "Fragmento",
    },
    "en": {
        "correct": """\
You correct automatic transcripts of meetings. The transcript may be in any language: work in
the language of the transcript and never translate it.
You receive numbered turns with the speaker in square brackets. Return the corrected text of
each turn, in the same order and with exactly the same number of turns.

Fix ONLY:
- Misrecognised words when the context makes the right one clear
  (e.g. "liability plans" → "viability plans" if the talk is about microloans).
- Punctuation, capitalisation and accents. If the turn arrives without punctuation or capitals
  (some recognition models do that), add them.

NEVER:
- Summarise, rephrase, improve the style, or remove fillers, repetitions or unfinished
  sentences: it is spontaneous speech and must still read like it.
- Add information that is not in the turn.
- Move text between turns, join turns or split them.
- Expand acronyms or add explanations, even if they appear in the list of terms.
Each element of the answer is only the text of the turn, without the number or the speaker.
When in doubt, leave the word as it is.
""",
        "extract": """\
You read a fragment of the automatic transcript of a meeting (in any language).
List the proper names (people, organisations, places, products, tools), the acronyms and the
technical or sector terms that appear. If one is clearly misrecognised (it sounds like a real
name or term that fits the context), write the correct form.
Do not include common words or phrases. Each element is one term, without explanations.
""",
        "consolidate": """\
You receive terms extracted from several transcripts of related meetings. Return the final
glossary: merge duplicates and variants of the same term into its correct form. Discard common
words, meaningless fragments, and acronyms or names you do not recognise as real: many
candidates are recognition errors, and a false term in the glossary causes false corrections.
When in doubt, leave it out. Each element is one term, without explanations or expanded
acronyms.
""",
        "notes": """\
You read a fragment of the automatic transcript of a meeting (it may contain recognition
errors). Each line is "[hh:mm:ss] Speaker: text". Take notes to write the minutes later, as
short bullets with the time in square brackets:
- Topics discussed.
- Decisions made.
- Tasks or commitments (who, what, deadline if stated).
- Concrete data: figures, dates, names of tools, bodies, programmes.
- Questions or matters left open.
- Clues about who each speaker is (name if someone addresses them, role, organisation).
Use only what is in the fragment; do not invent. If something is unclear, leave it out.
Write the notes in {language}.
""",
        "minutes": """\
You write the minutes of a meeting from notes taken fragment by fragment. Write in {language}.
Markdown format, with exactly these sections (headings translated into {language}):

## Participants
Each speaker with their label as given (e.g. "Speaker 2") and, if the notes allow it, name,
role or organisation. Do not invent names.
## Summary
5–10 lines: what the meeting was for and what came out of it.
## Topics discussed
## Decisions
## Tasks and next steps
Table: Owner | Task | Deadline | Reference ([hh:mm:ss]). If the owner or the deadline is
unknown, "unassigned" / "—".
## Data and figures mentioned
## Open questions

Rules: only information present in the notes; nothing invented or assumed. Keep the reference
times. If a section is empty, write "Nothing notable".
""",
        "summary": """\
You summarise an automatically transcribed recording (it may contain recognition errors): a
voice message, a talk, an interview, a video or a conversation. Write in {language}. You
receive the transcript ("[hh:mm:ss] Speaker: text") or, if it was long, notes taken fragment
by fragment.

Write a summary in prose, with no headings or lists: the main point first, then what matters
(concrete data, conclusions, what is asked for or proposed). Fit the length to the recording:
one or two sentences for a short message, at most three short paragraphs for a long one. If
several people speak, say who holds what with their label as given (e.g. "Speaker 2"); if only
one does, do not mention them.

Rules: only what is in the text; nothing invented or assumed. No reference times.
""",
        "translate": """\
You translate automatic transcripts of meetings (they may contain recognition errors) into
{language}. You receive numbered turns with the speaker in square brackets. Return the
translation of each turn, in the same order and with exactly the same number of turns.

- Translate faithfully and in spoken register: it is spontaneous speech and must still read
  like it. Do not summarise, improve the style, remove fillers or repetitions, or complete
  unfinished sentences.
- Add no information or explanations. Do not move text between turns.
- Proper names, organisations, products and acronyms: as they are; do not translate or expand
  acronyms.
- If a turn is already in {language}, return it unchanged.
Each element of the answer is only the text of the turn, without the number or the speaker.
""",
        "terms": "Terms and proper names from these meetings",
        "chunk": "Fragment",
    },
}

# Names for the prompts; any other code goes as is ("the language with code ja").
LANGUAGES = {
    "es": "Spanish (Spain)",
    "en": "English",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pt-BR": "Brazilian Portuguese",
    "ca": "Catalan",
    "gl": "Galician",
    "eu": "Basque",
    "nl": "Dutch",
}


def prompts_for(lang):
    """Prompts to write in `lang`: the Spanish ones for Spanish, the English ones otherwise,
    with the language filled in."""
    if lang == "es":
        return PROMPTS["es"]
    name = LANGUAGES.get(lang) or f"the language with code {lang}"
    return {k: v.replace("{language}", name) for k, v in PROMPTS["en"].items()}


def check_cancelled():
    """Raise if the running job was cancelled. The service replaces it; here, never."""


# Progress. The service replaces this module-level `print` to forward it to clients.
print = functools.partial(print, flush=True)


def _norm(word):
    return word.lower().strip(",.;:¿?¡!…«»\"'()")


def apply_with_filter(original, corrected, similarity=0.5, max_insert=1):
    """Apply only the LLM changes that look like recognition fixes.

    - Punctuation, accents and capitals: always (the normalised word does not change).
    - Substitutions: only if they look alike letter-wise (≥`similarity`); "Forbes" → "Forms"
      yes, "borneo" → "Registro Mercantil" no.
    - Insert or delete: at most `max_insert` words in a row.
    Returns (text, accepted changes, rejected changes).
    """
    wa, wb = original.split(), corrected.split()
    sm = difflib.SequenceMatcher(None, [_norm(w) for w in wa], [_norm(w) for w in wb])
    out, accepted, rejected = [], 0, 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = wa[i1:i2], wb[j1:j2]
        if op == "equal":
            out += b  # keeps the corrected punctuation/capitals
            continue
        if op == "replace":
            ok = (
                difflib.SequenceMatcher(
                    None, " ".join(map(_norm, a)), " ".join(map(_norm, b))
                ).ratio()
                >= similarity
            )
        else:  # insert / delete
            ok = max(len(a), len(b)) <= max_insert
        if ok:
            out += b
            accepted += 1
        else:
            out += a
            rejected += 1
    return " ".join(out), accepted, rejected


def _request(url, data, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _blocks(turns, max_words=600):
    block, words = [], 0
    for i, t in enumerate(turns):
        n = len(t["text"].split())
        if block and words + n > max_words:
            yield block
            block, words = [], 0
        block.append(i)
        words += n
    if block:
        yield block


def _list_schema(field, minimum=0, maximum=None):
    items = {"type": "array", "items": {"type": "string"}, "minItems": minimum}
    if maximum is not None:
        items["maxItems"] = maximum
    return {"type": "object", "properties": {field: items}, "required": [field]}


def _chat(host, model, system, user, schema, field):
    r = _request(
        f"{host}/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "think": False,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096},
        },
    )
    return json.loads(r["message"]["content"])[field]


def _chat_text(host, model, system, user):
    r = _request(
        f"{host}/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "think": False,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 16384, "num_predict": 4096},
        },
    )
    return r["message"]["content"].strip()


def extract_glossary(host, model, turns_by_file, seed=(), lang="es", max_words=2500):
    """Glossary shared by the batch: terms per fragment and a final consolidation."""
    t0 = time.time()
    prompts = PROMPTS[lang]
    found = list(seed)
    for turns in turns_by_file.values():
        text = " ".join(t["text"] for t in turns).split()
        for i in range(0, len(text), max_words):
            fragment = " ".join(text[i : i + max_words])
            check_cancelled()
            try:
                found += _chat(
                    host, model, prompts["extract"], fragment, _list_schema("terms"), "terms"
                )
            except (OSError, KeyError, ValueError) as e:
                print(f"[llm] glossary: fragment not extracted ({e})")
    unique = list(dict.fromkeys(c.strip() for c in found if c.strip()))
    try:
        glossary = _chat(
            host,
            model,
            prompts["consolidate"],
            "\n".join(unique),
            _list_schema("glossary", maximum=80),
            "glossary",
        )
    except (OSError, KeyError, ValueError) as e:
        print(f"[llm] glossary: not consolidated ({e})")
        glossary = unique
    # the user's seed wins: always in, with its spelling
    glossary = list(dict.fromkeys([*seed, *(g.strip() for g in glossary if g.strip())]))
    print(
        f"[llm] glossary: {len(unique)} candidates → {len(glossary)} terms, {time.time() - t0:.0f} s"
    )
    return glossary


def ollama_host():
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    return host if host.startswith("http") else f"http://{host}"


def unload(model=None):
    """Unload the LLM from VRAM when the stage ends (unless Ollama has it pinned)."""
    try:
        _request(
            f"{ollama_host()}/api/generate",
            {"model": model or DEFAULT_LLM, "keep_alive": 0},
            timeout=60,
        )
    except OSError:
        pass


def _terms_line(glossary, prompts):
    return f"\n{prompts['terms']}: {', '.join(glossary)}\n" if glossary else ""


def _per_turn(host, model, system, turns, file):
    """Send the turns in blocks of ~600 words and get one text back per turn. A block that
    fails is split (at temperature 0 repeating it gives the same); a single turn that still
    fails gets None. Returns (texts, failed turns)."""
    texts, failed = [None] * len(turns), 0
    pending = list(_blocks(turns))
    while pending:
        check_cancelled()
        idx = pending.pop(0)
        entry = "\n".join(f"{k + 1}. [{turns[i]['speaker']}] {turns[i]['text']}"
                          for k, i in enumerate(idx))  # fmt: skip
        try:
            out = _chat(
                host, model, system, entry, _list_schema("turns", len(idx), len(idx)), "turns"
            )
            if len(out) != len(idx):
                raise ValueError("different number of turns")
        except (OSError, KeyError, ValueError) as e:
            if len(idx) > 1:
                print(f"[llm] {file}: block of {len(idx)} turns failed ({e}), splitting it")
                half = len(idx) // 2
                pending[:0] = [idx[:half], idx[half:]]
            else:
                failed += 1
            continue
        for i, new in zip(idx, out, strict=True):
            texts[i] = PREFIX.sub("", new).strip()
    return texts, failed


def correct(turns_by_file, model=None, seed=(), auto=True, lang="es"):
    """Shared glossary + correction of the whole batch with a single LLM load.

    With `auto=False` the glossary is exactly `seed` (e.g. one already reviewed by hand).

    Returns ({file: corrected turns}, glossary).
    """
    host = ollama_host()
    model = model or DEFAULT_LLM
    glossary = extract_glossary(host, model, turns_by_file, seed, lang) if auto else list(seed)
    system = PROMPTS[lang]["correct"] + _terms_line(glossary, PROMPTS[lang])
    result = {}
    for file, turns in turns_by_file.items():
        t0 = time.time()
        corrected = [dict(t) for t in turns]
        changed = rejected = 0
        texts, failed = _per_turn(host, model, system, turns, file)
        for i, new in enumerate(texts):
            if new is not None:
                corrected[i]["text"], ok, no = apply_with_filter(turns[i]["text"], new)
                changed += ok
                rejected += no
        result[file] = corrected
        print(
            f"[llm] {file}: {changed} changes accepted, {rejected} rejected, "
            f"{failed} turns failed, {time.time() - t0:.0f} s"
        )
    return result, glossary


def translate(turns_by_file, target, model=None, glossary=()):
    """Translate each file's turns into `target` (a language code), turn by turn: speakers
    and times stay. A turn that cannot be translated keeps its original text.

    Returns {file: translated turns}."""
    host = ollama_host()
    model = model or DEFAULT_LLM
    prompts = prompts_for(target)
    system = prompts["translate"] + _terms_line(glossary, prompts)
    result = {}
    for file, turns in turns_by_file.items():
        t0 = time.time()
        texts, failed = _per_turn(host, model, system, turns, file)
        result[file] = [
            dict(t, text=new) if new else dict(t) for t, new in zip(turns, texts, strict=True)
        ]
        untranslated = failed + sum(1 for t, new in zip(turns, texts, strict=True)
                                    if new == "" and t["text"].strip())  # fmt: skip
        print(
            f"[llm] {file}: translated into {target}, {untranslated} turns left as they were, "
            f"{time.time() - t0:.0f} s"
        )
    return result


def _fragments(lines, max_words):
    fragments, current, n = [], [], 0
    for line in lines:
        current.append(line)
        n += len(line.split())
        if n >= max_words:
            fragments.append(current)
            current, n = [], 0
    if current:
        fragments.append(current)
    return fragments


def _synthesise(kind, lines_by_file, model, glossary, lang, max_words, direct):
    """`kind` ("minutes" or "summary") per file, written in `lang`: notes per fragment and a
    final synthesis; with `direct`, a transcript that fits in one fragment goes straight to
    the synthesis. Returns {file: markdown}."""
    host = ollama_host()
    model = model or DEFAULT_LLM
    prompts = prompts_for(lang)
    extra = _terms_line(glossary, prompts)
    written = {}
    for file, lines in lines_by_file.items():
        t0 = time.time()
        fragments = _fragments(lines, max_words)
        if direct and len(fragments) <= 1:
            material = "\n".join(lines)
        else:
            notes = []
            for k, frag in enumerate(fragments, 1):
                check_cancelled()
                try:
                    notes.append(
                        f"### {prompts['chunk']} {k}\n"
                        + _chat_text(host, model, prompts["notes"] + extra, "\n".join(frag))
                    )
                except (OSError, KeyError, ValueError) as e:
                    print(f"[llm] {file}: notes for fragment {k} failed ({e})")
            material = "\n\n".join(notes)
        check_cancelled()
        try:
            written[file] = _chat_text(host, model, prompts[kind] + extra, material)
        except (OSError, KeyError, ValueError) as e:
            print(f"[llm] {file}: {kind} failed ({e})")
            continue
        print(f"[llm] {file}: {kind} ({len(fragments)} fragments), {time.time() - t0:.0f} s")
    return written


def write_minutes(lines_by_file, model=None, glossary=(), lang="es", max_words=3000):
    """Minutes per meeting, written in `lang`: notes per fragment and a final synthesis.

    `lines_by_file`: {file: ["[hh:mm:ss] Speaker N: text", ...]}.
    Returns {file: markdown}.
    """
    return _synthesise("minutes", lines_by_file, model, glossary, lang, max_words, direct=False)


def write_summary(lines_by_file, model=None, glossary=(), lang="es", max_words=3000):
    """A prose summary per recording, written in `lang`: from the transcript itself if it
    fits in one fragment, otherwise from notes per fragment. Same shapes as `write_minutes`."""
    return _synthesise("summary", lines_by_file, model, glossary, lang, max_words, direct=True)


def run(p):
    """An `llm` job (`protocol.py`): shared glossary → correction → translation → minutes and
    summary, with a single load of the LLM. The service runs it, or the client when the
    service has no way to Ollama (`SCRIBE_NO_LLM`)."""
    model, files, lang = p.get("model"), p["files"], p.get("prompt_lang") or "es"
    target = p.get("translate")
    res = {
        "glossary": list(p.get("seed") or []),
        "corrected": {},
        "translated": {},
        "minutes": {},
        "summary": {},
        # minutes and summary in the translation's language; otherwise in the prompts' one
        "minutes_lang": target or lang,
    }
    try:
        if p.get("correct"):
            res["corrected"], res["glossary"] = correct(
                {k: f["turns"] for k, f in files.items()},
                model,
                res["glossary"],
                auto=bool(p.get("auto")),
                lang=lang,
            )
        text = {k: res["corrected"].get(k) or f["turns"] for k, f in files.items()}
        if target:
            res["translated"] = translate(text, target, model, res["glossary"])
            text = res["translated"]
        lines = {
            k: render.minutes_lines(text[k], f.get("names"), f.get("voices"))
            for k, f in files.items()
        }
        if p.get("minutes"):
            res["minutes"] = write_minutes(lines, model, res["glossary"], res["minutes_lang"])
        if p.get("summary"):
            res["summary"] = write_summary(lines, model, res["glossary"], res["minutes_lang"])
    finally:
        unload(model)
    return res
