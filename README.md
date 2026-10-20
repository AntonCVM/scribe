# transcribir-reuniones

Transcribe reuniones en español distinguiendo hablantes, redacta actas y reconoce voces
conocidas, en local (GPU NVIDIA):

- **Quién habla**: Nemotron 3 Diarization.
- **Qué se dice**: DiCoW (Whisper condicionado por la diarización; recupera lo que se dice aunque
  se pisen) o, con `--asr canary`, Canary-1B-v2 (más legible en audio limpio).
- **Corrección y actas**: un LLM local vía [Ollama](https://ollama.com).
- **Nombres**: huellas de voz locales (TitaNet).

## Requisitos

- Linux con GPU NVIDIA y driver con soporte CUDA 13; ~12 GB de VRAM libres.
- Python 3.12, [uv](https://docs.astral.sh/uv/) y `ffmpeg` en el PATH.
- Para corrección y actas: Ollama con `qwen3.8:27b-q6-mtp` (o otro, con `--llm`; `OLLAMA_HOST` si
  no está en `localhost:11434`). Si Ollama tiene un modelo fijado en memoria, libéralo antes.

Con Nix + direnv basta con entrar en la carpeta (`direnv allow` tras revisar `.envrc`).

## Uso

```sh
uv sync --frozen
cp .env.local.example .env.local   # opcional: dónde guardar modelos y huellas de voz
uv run transcribir --corregir --acta --out salida reunion1.m4a reunion2.m4a
```

Varias grabaciones en un mismo comando se procesan por etapas: cada modelo se carga una vez.
La etapa DiCoW usa su propio entorno (`dicow/`), que uv prepara solo la primera vez.

Por cada reunión, en `salida/`:

| Archivo | Contenido |
|---|---|
| `reunion1.md` | Transcripción: `**Hablante N** [hh:mm:ss]: texto` |
| `reunion1.corregido.md` | La misma, corregida por el LLM (`--corregir`) |
| `reunion1.acta.md` | Acta: participantes, resumen, decisiones, tareas… (`--acta`) |
| `reunion1.json` | Datos para reprocesar (segmentos, turnos, nombres…) |
| `glosario.txt` | Glosario común del lote que generó el LLM |

### Glosario

El LLM genera un glosario común del lote. Revísalo y reutilízalo para ese cliente con
`--glosario-archivo glosario.txt` (usa solo ese). `--glosario "Nombre, Empresa"` añade términos.

### Solo la parte del LLM

```sh
uv run transcribir-corregir salida/*.json --acta    # corrige y redacta actas
uv run transcribir-corregir salida/*.json --solo-acta
```

### Nombres y huellas de voz

```sh
uv run transcribir-nombrar salida/reunion1.json speaker_0=Ana "speaker_2=Luis Pérez"
```

Pone los nombres en esa reunión y guarda la huella de voz de cada persona en `voces/`
(`VOICE_PRINTS_DIR`). En las siguientes reuniones se reconocen solas. **Una huella de voz es un
dato biométrico: guárdala solo con el consentimiento de la persona.** Con `--sin-guardar` solo
renombra. El `speaker_N` de cada hablante está en el `.json` (`turns`).

## Comprobaciones

```sh
./scripts/check.sh
```
