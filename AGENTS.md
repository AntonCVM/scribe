# transcribir-reuniones

Transcribe grabaciones de reuniones en español distinguiendo quién habla, **todo en local**:
el audio son conversaciones con clientes y no sale de la máquina.

## Cómo funciona

1. `ffmpeg` convierte cada audio a WAV mono 16 kHz en un directorio temporal (se borra al salir).
2. **Diarización** (quién habla y cuándo): `nvidia/Nemotron-3-Diarization`, hasta 8 hablantes.
3. **ASR** (qué se dice): `nvidia/canary-1b-v2` con `source_lang=target_lang="es"` y marcas de
   tiempo por palabra.
4. Cada palabra se asigna al hablante cuyo segmento la solapa más; se agrupa en turnos.
5. Salida en `salida/<nombre>.md` (legible) y `.json` (segmentos + palabras, para reprocesar).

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
- VRAM: Ollama suele tener fijado un modelo y deja unos 7 GB libres; ambos modelos caben, pero se
  cargan de uno en uno.

## Calidad

`scripts/check.sh` (ruff lint + formato).

## Pendiente

- Primera ejecución real sin hacer: verificar el formato de salida de `diarize()` y las claves de
  `timestamp["word"]` de Canary, y que `NEMO_CACHE_DIR` se respeta.
- NeMo/lhotse puede crear `~/.lhotse/` vacío; comprobar y, si pasa, buscar cómo redirigirlo.
- Alternativa sin Python a evaluar: NeMo-Speech.cpp (`nemo-speech transcribe x.wav --diarize`),
  si soporta Canary.
