"""Huellas de voz locales para poner nombre a los hablantes (como hace Otter, pero en local).

Flujo: tras una reunión, `transcribir-nombrar salida/X.json speaker_1=Ángel` guarda la huella
de esa voz en la biblioteca (`voces/biblioteca.json`, o `VOICE_PRINTS_DIR`). En las siguientes
reuniones, cada hablante se compara con la biblioteca y, si se parece lo bastante, sale con su
nombre en vez de "Hablante N".

Una huella de voz es un dato biométrico (art. 9 RGPD): solo con consentimiento explícito de la
persona. La biblioteca nunca se sube al repo y solo crece cuando se nombra a alguien a mano.

Modelo: nvidia/speakerverification_en_titanet_large (TitaNet-L, CC BY 4.0) vía NeMo.
"""

import json
import os
from pathlib import Path

MODELO = "nvidia/speakerverification_en_titanet_large"
UMBRAL = 0.6  # similitud coseno mínima para dar un nombre


def carpeta():
    return Path(os.environ.get("VOICE_PRINTS_DIR") or "voces").resolve()


def cargar_biblioteca():
    f = carpeta() / "biblioteca.json"
    return json.loads(f.read_text()) if f.exists() else {}


def guardar_biblioteca(biblioteca):
    c = carpeta()
    c.mkdir(parents=True, exist_ok=True)
    (c / "biblioteca.json").write_text(json.dumps(biblioteca, ensure_ascii=False, indent=1))


def cargar_modelo():
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    return EncDecSpeakerLabelModel.from_pretrained(MODELO).to("cuda").eval()


def tramos_exclusivos(segmentos, hablante, minimo=1.0, total=90.0, maximo=10.0):
    """Tramos en que solo habla `hablante` (sin solape), los más largos primero."""
    propios = [s for s in segmentos if s["speaker"] == hablante]
    otros = [s for s in segmentos if s["speaker"] != hablante]
    limpios = []
    for s in propios:
        # recorta los solapes con otros hablantes: se queda con el trozo libre más largo
        trozos = [(s["start"], s["end"])]
        for o in otros:
            nuevos = []
            for a, b in trozos:
                if o["end"] <= a or o["start"] >= b:
                    nuevos.append((a, b))
                else:
                    nuevos += [(a, o["start"])] if o["start"] > a else []
                    nuevos += [(o["end"], b)] if o["end"] < b else []
            trozos = nuevos
        limpios += [(a, min(b, a + maximo)) for a, b in trozos if b - a >= minimo]
    limpios.sort(key=lambda t: t[0] - t[1])  # más largos primero
    elegidos, acumulado = [], 0.0
    for a, b in limpios:
        if acumulado >= total:
            break
        elegidos.append((a, b))
        acumulado += b - a
    return elegidos


def huellas(modelo, audio, sr, segmentos, hablantes=None):
    """Huella (vector normalizado) de cada hablante: media de sus tramos exclusivos."""
    import torch

    hablantes = hablantes or sorted({s["speaker"] for s in segmentos})
    resultado = {}
    for h in hablantes:
        tramos = tramos_exclusivos(segmentos, h)
        if not tramos:
            continue
        trozos = [torch.tensor(audio[int(a * sr) : int(b * sr)]) for a, b in tramos]
        largos = torch.tensor([len(t) for t in trozos])
        lote = torch.nn.utils.rnn.pad_sequence(trozos, batch_first=True)
        with torch.inference_mode():
            _, emb = modelo.forward(
                input_signal=lote.to("cuda"), input_signal_length=largos.to("cuda")
            )
        emb = torch.nn.functional.normalize(emb.float(), dim=-1).mean(0)
        resultado[h] = torch.nn.functional.normalize(emb, dim=0).cpu().tolist()
    return resultado


def coseno(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def identificar(huellas_reunion, biblioteca, umbral=UMBRAL):
    """Empareja hablantes con nombres de la biblioteca (uno a uno, de más a menos parecido).

    Devuelve ({speaker: nombre}, {speaker: {nombre: similitud}}).
    """
    puntos = {
        h: {n: round(coseno(e, v["emb"]), 3) for n, v in biblioteca.items()}
        for h, e in huellas_reunion.items()
    }
    pares = sorted(
        ((p, h, n) for h, ps in puntos.items() for n, p in ps.items() if p >= umbral), reverse=True
    )
    nombres, usados = {}, set()
    for _, h, n in pares:
        if h not in nombres and n not in usados:
            nombres[h] = n
            usados.add(n)
    return nombres, puntos


def anadir(biblioteca, nombre, huella, fuente):
    """Añade (o promedia con la existente) la huella de `nombre`."""
    import math

    if nombre in biblioteca:
        v = biblioteca[nombre]
        n = v["n"]
        media = [(x * n + y) / (n + 1) for x, y in zip(v["emb"], huella, strict=True)]
        norma = math.sqrt(sum(x * x for x in media))
        v.update(emb=[x / norma for x in media], n=n + 1, fuentes=[*v["fuentes"], fuente])
    else:
        biblioteca[nombre] = {"emb": huella, "n": 1, "fuentes": [fuente]}
