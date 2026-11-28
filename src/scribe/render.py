"""From turns to readable text: speaker labels and Markdown. Standard library only."""

# Titles of the minutes and the summary in the language they are written in; any other,
# in English.
MINUTES_TITLE = {
    "es": "Acta",
    "en": "Minutes",
    "fr": "Compte rendu",
    "de": "Protokoll",
    "it": "Verbale",
    "pt": "Ata",
    "pt-BR": "Ata",
    "ca": "Acta",
    "gl": "Acta",
    "eu": "Akta",
    "nl": "Notulen",
}


SUMMARY_TITLE = {
    "es": "Resumen",
    "en": "Summary",
    "fr": "Résumé",
    "de": "Zusammenfassung",
    "it": "Riassunto",
    "pt": "Resumo",
    "pt-BR": "Resumo",
    "ca": "Resum",
    "gl": "Resumo",
    "eu": "Laburpena",
    "nl": "Samenvatting",
}


def minutes_title(name, lang):
    return f"# {MINUTES_TITLE.get(lang, 'Minutes')}: {name}"


def summary_title(name, lang):
    return f"# {SUMMARY_TITLE.get(lang, 'Summary')}: {name}"


def hhmmss(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def labels(turns, names=None, voices=None):
    """speaker_x → the name if known; otherwise the stable id of their voice (it repeats
    across the project's recordings); otherwise "Speaker N" in order of appearance."""
    names, voices = names or {}, voices or {}
    numbers = {}
    for t in turns:
        numbers.setdefault(t["speaker"], len(numbers) + 1)
    return {h: names.get(h) or voices.get(h) or f"Speaker {n}" for h, n in numbers.items()}


def to_markdown(title, turns, names=None, voices=None):
    lab = labels(turns, names, voices)
    lines = [f"# {title}", ""]
    for t in turns:
        lines += [f"**{lab[t['speaker']]}** [{hhmmss(t['start'])}]: {t['text']}", ""]
    return "\n".join(lines)


def minutes_lines(turns, names=None, voices=None):
    lab = labels(turns, names, voices)
    return [f"[{hhmmss(t['start'])}] {lab[t['speaker']]}: {t['text']}" for t in turns]


def plain_text(turns):
    return "\n".join(t["text"] for t in turns)
