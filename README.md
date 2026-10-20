# transcribir-reuniones

Transcribe reuniones en español distinguiendo hablantes, en local (GPU NVIDIA):
Nemotron 3 Diarization (quién habla) + Canary-1B-v2 (qué se dice).

## Requisitos

- Linux con GPU NVIDIA y driver con soporte CUDA 13.
- Python 3.12, [uv](https://docs.astral.sh/uv/) y `ffmpeg` en el PATH.

Con Nix + direnv basta con entrar en la carpeta (`direnv allow` tras revisar `.envrc`).

## Uso

```sh
uv sync --frozen
cp .env.local.example .env.local   # opcional: dónde guardar los modelos (VOICE_MODELS_DIR)
uv run transcribir --out salida reunion1.m4a reunion2.m4a
```

Con `--corregir --glosario "Nombre, Empresa, término"` añade una pasada de corrección con un
LLM local vía [Ollama](https://ollama.com) (por defecto `qwen3.8:27b-q6-mtp`, cambiable con `--llm`;
`OLLAMA_HOST` si no está en `localhost:11434`) → `salida/reunion1.corregido.md`. Para corregir
transcripciones ya hechas: `uv run transcribir-corregir salida/reunion1.json`.

El LLM genera un glosario común del lote en `salida/glosario.txt`. Revísalo y reutilízalo con
`--glosario-archivo salida/glosario.txt` (usa solo ese, sin extracción automática).

Varias grabaciones en un mismo comando se procesan por etapas (cada modelo se carga una vez).

Hacen falta ~12 GB de VRAM libres; si Ollama tiene un modelo fijado en memoria, libéralo antes.

Resultado: `salida/reunion1.md` con líneas `**Hablante N** [hh:mm:ss]: texto`, y un `.json`
con los segmentos de cada hablante y las palabras con sus tiempos.

Sin `VOICE_MODELS_DIR`, los modelos (varios GB) se descargan en `./models`.

## Comprobaciones

```sh
./scripts/check.sh
```
