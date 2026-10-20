# transcribir-reuniones

Transcribe grabaciones de reuniones en español distinguiendo quién habla, saca actas y pone
nombre a las voces conocidas, **todo en local**: el audio son conversaciones con clientes y no
sale de la máquina.

## Cómo funciona

Una etapa tras otra **para todos los audios del lote**: cada modelo se carga una sola vez por
ejecución y se libera antes del siguiente.

1. `ffmpeg` convierte cada audio a WAV mono 16 kHz en un directorio temporal (se borra al salir).
2. **Diarización** (quién habla y cuándo): `nvidia/Nemotron-3-Diarization`, hasta 8 hablantes.
3. **Huellas de voz** (si `voces/biblioteca.json` tiene alguna): TitaNet-L compara cada hablante
   con las voces guardadas y pone nombre si la similitud coseno es ≥0,6 (uno a uno). Ver
   `voces.py`.
4. **ASR**, dos opciones (`--asr`):
   - **`dicow`** (por defecto): `BUT-FIT/DiCoW_v3_MLC`, Whisper large-v3-turbo condicionado por
     máscaras de diarización (silencio / objetivo / otro / solape); transcribe la grabación entera
     una vez por hablante, así que **recupera lo que se dice aunque se pisen**. Va en su propio
     entorno (`dicow/`, transformers 4.42, que exige su código remoto) y el programa principal lo
     lanza como subproceso con un manifiesto (`dicow/dicow_lote.py`). Salida sin puntuación ni
     mayúsculas (la añade la corrección LLM). Se recortan bucles de palabra o frase
     (`recortar_repeticiones`).
   - **`canary`**: `nvidia/canary-1b-v2` en ventanas de ≤40 s cortadas en silencios, con tiempos por
     palabra; el hablante se decide por frases (≥70 % del tiempo; si no, palabra a palabra; islas
     de ≤2 palabras absorbidas). Más legible en audio limpio, pero en los solapes solo oye la voz
     dominante. Si devuelve texto sin tiempos, se parte la ventana y se reintenta.
5. Salida: `salida/<nombre>.md` y `.json` (audio, asr, segmentos, nombres, turnos…).
6. **Etapa LLM** (`--corregir`, `--acta`), Ollama `qwen3.8:27b-q6-mtp`, sin thinking, `num_ctx`
   16384 para que quepa entero en GPU; se descarga al final (`keep_alive: 0`):
   - **Glosario común del lote** (`salida/glosario.txt`): extracción por fragmentos y
     consolidación. Tiene ruido; lo mejor es revisarlo una vez por cliente y pasarlo con
     `--glosario-archivo` (usa solo ese). `--glosario "a, b"` añade semilla.
   - **Corrección** → `<nombre>.corregido.md`: bloques de ~600 palabras, JSON con esquema (mismo
     número de turnos), un reintento. **Filtro por palabra** (`aplicar_con_filtro`): puntuación,
     mayúsculas y tildes siempre; sustituciones solo si se parecen en letras (≥0,5);
     insertar/borrar ≤1 palabra. Frena invenciones ("borneo" → "Registro Mercantil").
   - **Acta** → `<nombre>.acta.md`: notas por fragmentos de ~3000 palabras y síntesis final con
     secciones fijas (participantes, resumen, temas, decisiones, tareas con responsable/plazo/hora,
     datos, cuestiones abiertas). Prohibido inventar.

Comandos: `transcribir` (todo), `transcribir-corregir JSONs [--acta|--solo-acta]` (solo LLM),
`transcribir-nombrar JSON speaker_1=Nombre …` (pone nombres y guarda huellas).

## Decisiones medidas (oct. 2026)

- **DiCoW frente a Canary** (grabación 45, 7 de 40 min con solape): +50 % palabras, casi el
  triple en tramos con solape, mejor atribución; ~1 % de palabras repetidas entre hablantes;
  algo de basura y bucles cuando el solape es fuerte. En habla limpia, contenido equivalente;
  Canary más legible (puntúa, números).
- **Turno a turno** (transcribir cada segmento de la diarización con Canary): descartado;
  duplicaba frases en solapes e inventaba texto en trozos de <1 s ("Gracias." ×22). Es casi el
  baseline de MLC-SLM, que en español con diarización real da 75,6 % tcpWER (DiCoW: 16–18 %).
- **Canary en ventanas de 60 s**: perdía ventanas enteras (texto sin tiempos); 40 s + reintento.
- **Archivo entero con Canary**: no cabe en VRAM (atención cuadrática).
- **DiariZen** (el diarizador de BUT para DiCoW): CC BY-NC, no vale con clientes; se usa
  Nemotron (OpenMDW, uso comercial).
- **Separación de fuentes** (PixIT/pyannote, GSS): GSS exige varios micrófonos; PixIT solo
  entrenado en inglés (AMI). Productos comerciales (Plaud, Otter, Fireflies) no resuelven el
  solape mejor: ganan con la captura (bots en videollamadas, 4 micrófonos con beamforming) y
  con huellas de voz.

Modelos: Canary-1B-v2 es el ASR abierto con menos WER en español (FLEURS 2,9 %); Nemotron 3
Diarization tuvo el mejor DER en español real (12,6 % frente a 22,8 % pyannote) en soniqo.audio.

## Normas

- **Nunca** subir audio, transcripciones ni huellas de voz al repo (`.gitignore`) ni a servicios
  externos.
- No dejar copias de audio fuera de la carpeta de salida.
- **Los agentes no leen el contenido de las transcripciones** (`salida/`) salvo permiso explícito
  del usuario para unas grabaciones concretas: meterlo en el contexto de un modelo en la nube
  rompe el "todo en local". Para verificar, estadísticas sin texto.
- **Huellas de voz = dato biométrico (art. 9 RGPD)**: solo de personas que han dado su
  consentimiento; la biblioteca solo crece con `transcribir-nombrar`.
- Avisar al usuario antes de ejecutar pruebas o instalar dependencias pesadas.
- Modelos en `VOICE_MODELS_DIR` (por defecto `./models`; en la máquina del usuario,
  `~/models/voice`); huellas en `VOICE_PRINTS_DIR` (por defecto `./voces`).

## Entorno

- Toolchain (Python 3.12, uv, ffmpeg) por Nix en `flake.nix`; paquetes por `uv.lock` (principal)
  y `dicow/uv.lock` (etapa DiCoW). Instalar: `uv sync --frozen` (DiCoW se sincroniza solo en la
  primera ejecución). Ejecutar: `uv run transcribir <audios…>`.
- NeMo fijado a un commit de GitHub (`NVIDIA-NeMo/Speech`): la 3.0.0 de PyPI no carga
  Nemotron-3-Diarization. PyTorch 2.12 cu132 en ambos entornos (se comparte vía caché de uv).
- El código remoto de DiCoW (`trust_remote_code`) está revisado (sin red, sistema ni ficheros) y
  fijado al commit `99c64e8`; si se cambia de revisión, revisarlo otra vez.
- En NixOS el devShell pone `LD_LIBRARY_PATH` (libstdc++, zlib, `/run/opengl-driver/lib`) y
  `TRITON_LIBCUDA_PATH` (sin ella Triton busca `/sbin/ldconfig`, que NixOS no tiene).
- `.env.local` lo carga direnv; con `nix develop -c …` hay que exportar las variables a mano.
- VRAM: ~12 GB libres (se comprueba al arrancar). Si Ollama tiene un modelo fijado:
  `ollama-ctl pin off`.

## Calidad

`scripts/check.sh` (ruff lint + formato).

## Pendiente

- Aviso si Ollama no carga el LLM 100 % en GPU (consultar `/api/ps` tras cargar).
- lhotse crea `~/.lhotse/tools/` vacío al importarse (ruta fija, sin variable). Inofensivo.
- Si se graba con varios micrófonos, evaluar separación/beamforming antes del ASR.
