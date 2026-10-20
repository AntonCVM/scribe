# transcribir-reuniones

Transcribe grabaciones de reuniones en español distinguiendo quién habla, **todo en local**:
el audio son conversaciones con clientes y no sale de la máquina.

## Cómo funciona

1. `ffmpeg` convierte cada audio a WAV mono 16 kHz en un directorio temporal (se borra al salir).
2. **Diarización** (quién habla y cuándo): `nvidia/Nemotron-3-Diarization`, hasta 8 hablantes.
3. La grabación se parte en **ventanas de ≤40 s cortando en silencios** (40 s es el máximo con el
   que se entrenó Canary; con 60 s se saltaba trozos).
4. **ASR** (qué se dice): `nvidia/canary-1b-v2` en fp32, `source_lang=target_lang="es"`, con
   tiempos por palabra. A veces devuelve texto pero la alineación de tiempos vacía: se parte la
   ventana por un silencio y se reintenta (último recurso: reparto uniforme, con `[aviso]`).
5. **Hablante de cada palabra**: por frases (cortadas en puntuación final o pausas ≥0,5 s), la
   frase entera es de quien tenga ≥70 % de su tiempo; si nadie domina, palabra a palabra. Islas
   de ≤2 palabras entre el mismo hablante se absorben. Se recortan bucles ("no, no, no, …").
6. Salida en `salida/<nombre>.md` (legible) y `.json` (segmentos, palabras y turnos).
7. **Opcional, `--corregir`**: LLM local de Ollama (`qwen3.8:27b-q6-mtp`, sin thinking,
   temperatura 0, `num_ctx` 16384 para que quepa entero en GPU) → `<nombre>.corregido.md`.
   - **Glosario común del lote** (`salida/glosario.txt`): el LLM extrae términos por fragmentos
     y los consolida; `--glosario "a, b"` añade semilla. Tiene ruido (palabras comunes, errores de
     ASR tomados por siglas): para un cliente recurrente, revisarlo a mano y pasarlo con
     `--glosario-archivo`, que usa solo ese.
   - **Corrección** en bloques de ~600 palabras, JSON con esquema (mismo número de turnos), un
     reintento si el JSON sale cortado. **Filtro por palabra** (`aplicar_con_filtro`): puntuación
     y tildes siempre; sustituciones solo si se parecen en letras (≥0,5); insertar/borrar ≤1
     palabra. Frena invenciones como "borneo" → "Registro Mercantil".
   - Suelto, sin repetir el ASR: `transcribir-corregir salida/<nombre>.json …`.

**Una etapa tras otra para todos los audios**: cada modelo se carga una sola vez por ejecución
(diarización → ASR → LLM) y al terminar el LLM se descarga (`keep_alive: 0`).

Enfoques descartados (medidos en la grabación 43):
- **Turno a turno** (transcribir cada segmento de la diarización): duplicaba frases cuando se
  pisan y en trozos de <1 s inventaba texto ("Gracias." ×22, bucles).
- **Archivo entero**: no cabe en VRAM (atención cuadrática) y tampoco con Ollama cargado.

Rendimiento medido (RTX 5090, oct. 2026): 34 min de audio en ~50 s (diarización 6 s, ASR 41 s);
lote de 3 grabaciones (2 h 56 min): diarización 15 s, ASR 171 s, glosario 43 s, corrección ~7 min.

Código: `src/transcribir_reuniones/cli.py`.

## Por qué estos modelos (investigado oct. 2026)

- Canary-1B-v2 es el ASR abierto con menos errores en español (FLEURS 2,9 % WER frente a 3,1 %
  Whisper large-v3 y 3,45 % Parakeet TDT v3). En una 5090 todos tardan minutos, así que prima la
  precisión.
- Nemotron 3 Diarization obtuvo el mejor DER en conversación real en español (12,6 %, frente a
  16,3 % Sortformer y 22,8 % pyannote Community-1) en el benchmark de soniqo.audio.
- Multitalker Parakeet (ASR+diarización en un paso) solo funciona en inglés: descartado.

## Normas

- **Nunca** subir audio ni transcripciones al repo (están en `.gitignore`) ni a servicios externos.
- No dejar copias de audio fuera de la carpeta de salida.
- **Los agentes no leen el contenido de las transcripciones** (`salida/`): meterlo en el contexto
  de un modelo en la nube rompe el "todo en local". Para verificar, solo estadísticas sin texto.
- Avisar al usuario antes de ejecutar pruebas o instalar dependencias pesadas.
- Los modelos se descargan en `VOICE_MODELS_DIR` (por defecto `./models`); ver
  `.env.local.example`. En la máquina del usuario es `~/models/voice`.

## Entorno

- Toolchain (Python 3.12, uv, ffmpeg) por Nix en `flake.nix`; paquetes de Python por `uv.lock`.
- Instalar: `uv sync --frozen`. Ejecutar: `uv run transcribir <audios…>`.
- NeMo va fijado a un commit de GitHub (`NVIDIA-NeMo/Speech`): la 3.0.0 de PyPI no carga
  Nemotron-3-Diarization (`self_attention_model='rope' is not supported`).
- PyTorch cu132 (extra `cu13` de NeMo), válido para Blackwell (sm_120).
- En NixOS las ruedas de PyPI necesitan `LD_LIBRARY_PATH` con libstdc++, zlib y
  `/run/opengl-driver/lib`; lo pone el devShell.
- `TRITON_LIBCUDA_PATH=/run/opengl-driver/lib` (en el devShell): sin ella Triton busca libcuda
  con `/sbin/ldconfig`, que NixOS no tiene, y la diarización falla al compilar flex_attention.
- `.env.local` lo carga direnv; con `nix develop -c …` no se lee, así que hay que exportar
  `VOICE_MODELS_DIR` a mano o los modelos acaban en `./models`.
- VRAM: hacen falta ~12 GB libres (el script lo comprueba al arrancar). Ollama suele tener fijado
  un modelo de ~23 GB: liberarlo con `ollama-ctl pin off` antes de transcribir.

## Calidad

`scripts/check.sh` (ruff lint + formato).

## Pendiente

- Grabaciones con más solape de voces: medir con las mismas métricas (huecos de voz sin texto,
  duplicados, turnos de ≤2 palabras) y ajustar `pausa`/`dominio`/`isla` si hace falta.
- Corrección LLM: conservadora a propósito; aún cuela alguna sustitución dudosa cuando el
  glosario trae ruido (p. ej. "American Fil." → "Mercantil"). Mejor con glosario revisado.
- lhotse crea `~/.lhotse/tools/` vacío al importarse (ruta fija en `lhotse/tools/env.py`, sin
  variable para cambiarla). Inofensivo; se puede borrar tras usarlo.
- Alternativa sin Python a evaluar: NeMo-Speech.cpp (`nemo-speech transcribe x.wav --diarize`),
  si soporta Canary.
