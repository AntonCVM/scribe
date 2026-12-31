# scribe

Local service that transcribes meetings, calls and voice messages telling speakers apart,
writes minutes and recognises known voices, **all on your own hardware**: the audio is client
conversations and never leaves your machines (the service can serve others on your private
network: README, "From other machines"). Tuned for Spanish; the language is detected (`-l`
forces it).

## Architecture

A **stateless service** in front of the GPU and **clients** that decide where everything is
kept.

```
client (you or an agent, from any folder or machine)   service (one process, one queue)
  cli.py: standard library only                        service.py → core.py, correction.py
  uploads the audio with each job          ──────►     computes on its copy, returns
  writes: ./output, ./voices, shared       ◄──────     only writes temporaries (uploads, WAVs)
```

- `core.py`: audio → diarization → voice prints → ASR. Computes and returns; stores nothing.
- `service.py`: daemon speaking HTTP (`protocol.py`) on a Unix socket
  (`$XDG_RUNTIME_DIR/scribe/service.sock`, 0600) and, with `--listen`/`SCRIBE_LISTEN`, on TCP
  with one token per client (`SCRIBE_TOKENS`); each token sees only its own jobs, the Unix
  socket ("local") sees all. It also takes the sockets systemd passes (socket activation).
  One job at a time; `transcribe` jobs queued together go in one batch, whoever sent them. A
  running job can be cancelled: the stages call `check_cancelled()` between steps (each
  audio, Canary window, LLM block) and the DiCoW subprocess is killed with its process group
  (also when the service stops). Temporaries (uploads, WAVs) next to the socket (in memory),
  deleted when each job ends, unused uploads after 10 min, and at start/stop. Frees the GPU
  after 5 min idle and exits after 30.
- `cli.py`: client, a single `scribe` command with subcommands. Starts the service if it
  is not running (`scripts/service.sh`, as the transient systemd user unit
  `scribe`: logs in the journal). Progress goes to stderr; stdout carries only
  the result with `-o -` (nothing written, no voice saved, no file name sent to the
  service) or metadata of the written files (`--meta-only`).
- `voices.py`: voice-print libraries (standard library only). `render.py`: Markdown.
- `correction.py`: LLM stage (Ollama). The service runs it, since it competes for the VRAM.
- `sources.py`: links (yt-dlp, `--ignore-config`, the link after `--`) and `--captions`
  (the site's subtitles, or a text track in the file, parsed from WebVTT into one-speaker
  turns), client-side.

Everything durable belongs to the caller:

| What | Where |
|---|---|
| Transcripts, minutes, JSON | the client's `./output/` (or `--out`) |
| Project voices | the client's `./voices/library.json` (or `--voices`) |
| Shared voices | `~/.local/share/scribe/voices/library.json` |
| Reviewed glossary | the client's `./glossary.txt` (or `--glossary-file`) |
| Models | `VOICE_MODELS_DIR` (default `./models` in the repo; here, `~/models/voice`) |

## What a job does

One stage after another **for every audio in the batch**; the NeMo models share a single
slot on the GPU (asking for another frees the previous one).

1. `ffmpeg` converts each audio to 16 kHz mono WAV (`-protocol_whitelist file`: local only).
2. **Diarization**: `nvidia/Nemotron-3-Diarization`, up to 8 speakers.
3. **Language** (`-l auto`, the default): `langid_ambernet` (NeMo, VoxLingua107) over up to
   four ≤10 s stretches of speech, probabilities averaged; restricted to Canary's 25
   languages unless the audio goes to DiCoW. Kept outside the single model slot (it is
   small), so it does not evict Canary between notes. Catalan and Galician count as Spanish
   (`LANGID_FOLD`): AmberNet mistakes Spanish from Spain for them (measured on a SER clip,
   `es` ≤0.22 per stretch), so audio really in those needs `-l ca` / `-l gl`.
4. **Voice prints** (if the client has someone to compare with, or automatic saving):
   TitaNet-L over the stretches where each speaker is alone, in chunks of ≤10 s up to 90 s;
   duration-weighted mean, dropping chunks that look <0.4 like the mean of the rest.
5. **ASR** (`--asr`):
   - **`dicow`** (default): `BUT-FIT/DiCoW_v3_MLC`, Whisper large-v3-turbo conditioned on
     diarization masks; it transcribes the whole recording once per speaker, so it
     **recovers what is said even when people talk over each other**. Own environment
     (`dicow/`, transformers 4.42) as a subprocess with a manifest (`dicow/dicow_batch.py`).
     Output has no punctuation or capitals (the LLM correction adds them). Loops are trimmed
     (`trim_repetitions`).
   - **`canary`**: `nvidia/canary-1b-v2` in windows of ≤40 s cut at silences, with word
     timestamps; speaker per sentence (≥70 % of its time; otherwise word by word; islands of
     ≤2 words absorbed). More readable on clean audio; in overlaps it only hears the
     dominant voice. If it returns text without timestamps, the window is split and retried.
6. **`scribe note`** (voice message, one person): no diarization, Canary directly with
   windows cut by energy; Canary stays loaded between notes. Its default is `-o -`: the text
   to stdout, nothing written.
7. **LLM stage** (`--correct`, `--translate`, `--minutes`, `--summary`; a separate job in the same
   queue), Ollama
   `qwen3.8:27b-q6-mtp`, no thinking, `num_ctx` 16384; unloaded at the end (`keep_alive: 0`):
   - **Shared glossary of the batch** (`output/glossary.txt`): extraction per fragment and a
     consolidation. It is noisy; review it once per client and leave it as `./glossary.txt`
     (then only that one is used). `--glossary "a, b"` adds a seed.
   - **Correction** → `<name>.corrected.md`: blocks of ~600 words, JSON with a schema,
     failing blocks are split. **Per-word filter** (`apply_with_filter`): punctuation,
     capitals and accents always; substitutions only if they look alike letter-wise (≥0.5);
     insert/delete ≤1 word. It stops inventions.
   - **Translation** (`--translate LANG`) → `<name>.LANG.md` and `translations.LANG` in the
     JSON: a separate pass over the corrected text (or the raw one), same blocks and schema
     as the correction, so speakers and times stay. Separate from the correction on purpose:
     a translation cannot go through the word filter, and keeping the corrected original
     next to it leaves a trace to check it against. A turn that fails keeps its original.
   - **Minutes** → `<name>.minutes.md`: notes per fragment of ~3000 words and a synthesis
     with fixed sections. Inventing is forbidden. Written from the translation if there is
     one, and in its language; the title follows that language (`render.MINUTES_TITLE`).
     Speaker labels stay `Speaker N` (they are what `label` replaces later).
   - **Summary** (`--summary`) → `<name>.summary.md`: prose, no sections, its length fitted
     to the recording. Straight from the transcript when it fits in one fragment, otherwise
     from the same per-fragment notes as the minutes; same language and title rules
     (`render.SUMMARY_TITLE`).
   - **Prompts**: correction and glossary follow the transcript (`--prompt-lang`: `es`, tuned
     for Spanish from Spain, or `en`, language-neutral; default `es` when all the audio is
     Spanish). Translation, minutes and summary follow the language they write in: Spanish
     prompts for `es`, otherwise the English ones with the language filled in (`prompts_for`).

**Language**: `-l/--language` (default `auto`: detected, step 3) is passed to both ASR
models and stored in the JSON. Canary needs it (source and target language go in the same
prompt: a wrong one can make it translate). Only Spanish has been run; other languages are
untested, and so is translation with the real LLM.

## Voices

Two libraries with the same format: the **project** one (only compared inside it) and the
**shared** one (voices that cross projects; a project only consults those it has **linked**,
plus those marked `always`).

- Each voice keeps **separate observations** (one print per recording, with its seconds of
  clean speech, source and date). The reference is recomputed from scratch:
  `normalise(Σ w(tᵢ)·eᵢ)`, `w(t) = t/(t+τ)`, τ = 30 s. Short samples weigh by time; long
  ones, by number of recordings.
- **When processing**: one-to-one matching by cosine. ≥0.6 → it is that voice. With
  **automatic saving** on in the project, the observation is stored and, if ≥0.7, counts
  towards the reference (between 0.6 and 0.7 it stays "to confirm"); whoever resembles
  nobody creates an unnamed voice (`voice_xxxxxx`, stable across recordings; minimum 3 s of
  clean speech). Unnamed voices expire after 90 days without reappearing.
- **Manual**: name, merge, confirm, link to a shared voice, promote to shared (or update
  it). Adding to a voice something that looks <0.5 like it requires `--force`. Naming or
  merging propagates to the JSON and `.md` of earlier recordings.
- Thresholds and τ are starting values, **not calibrated**; each library can override them
  in its `settings` key. Each observation records the similarity and how many observations
  the voice had, to calibrate: with averaged prints the best threshold depends on that
  number (Sholokhov et al., ICASSP 2023).
- Prints from one model are useless for another: the library records the model and is
  rejected if it does not match. Changing the print model means recomputing from audio.

## Commands

Short and long options are equivalent (`-o/--out`, `-l/--language`, `-c/--correct`,
`-t/--translate`, `-m/--minutes`, `-s/--summary`, `-f/--format`, `-g/--glossary`); keep both
when adding one that is used often.

- `scribe note AUDIO…` / `scribe meeting AUDIO… [--asr dicow|canary] [--attendees "A, B"]`,
  both with `[-o DIR|-] [-f text|md|json] [--meta-only] [-l auto|CODE] [-c] [-t LANG] [-m]
  [-s] [--captions] [--no-voices] [--no-wait]`. The command is the profile. `-` as AUDIO
  reads stdin (spooled to a private temporary file, deleted after the upload). AUDIO can
  also be an `http(s)://` link: fetched into a private temporary folder and deleted after
  the upload; to stdout the service gets neither the link nor the title, to files the stem
  is the title and the JSON keeps the link. `-o -`: the most finished
  result (summary and/or minutes > translation > correction > transcript) to stdout, the LLM
  stage in memory, nothing written; the service gets `audio.<ext>` as the name. `note`
  defaults to `-o -`, `meeting` to `./output`.
- `scribe refine JSON… [-c] [-t LANG] [-m] [-s] [--prompt-lang es|en]` (LLM only; nothing
  implied: translation, minutes and summary reuse the earlier correction if there is one)
- `scribe label JSON speaker_1=Name … [--no-voices]` (names in one recording; saves the
  voice)
- `scribe voices [list|suggest|auto on/off|name|merge|link|promote|confirm|delete|
  always|enroll AUDIO Name]` (`_voices`/`_candidates`: for the completion, kept out of the
  help)
- `scribe queue`; `scribe collect ID` (as it was sent: a `-o -` job only to stdout);
  `scribe cancel ID` (queued or running; Ctrl-C on a waiting command does the same);
  `scribe setup`; `scribe serve` (the daemon)

## Measured decisions (Oct 2026)

- **DiCoW vs Canary** (recording 45, 7 of 40 min with overlap): +50 % words, almost triple
  in overlapped stretches, better attribution; ~1 % of words repeated across speakers; some
  garbage and loops when overlap is heavy. On clean speech, equivalent content; Canary more
  readable (punctuation, numbers).
- **Turn by turn** (transcribing each diarization segment with Canary): discarded; it
  duplicated sentences in overlaps and invented text in <1 s pieces ("Gracias." ×22). It is
  close to the MLC-SLM baseline, which in Spanish with real diarization gives 75.6 % tcpWER
  (DiCoW: 16–18 %).
- **Canary in 60 s windows**: lost whole windows (text without timestamps); 40 s + retry.
- **Whole file with Canary**: does not fit in VRAM (quadratic attention).
- **DiariZen** (BUT's diarizer for DiCoW): CC BY-NC, unusable with clients; Nemotron is
  used instead (OpenMDW, commercial use).
- **Source separation** (PixIT/pyannote, GSS): GSS needs several microphones; PixIT is only
  trained on English (AMI). Commercial products (Plaud, Otter, Fireflies) do not solve
  overlap better: they win on capture (bots in video calls, 4 mics with beamforming) and on
  voice prints.

Models: Canary-1B-v2 is the open ASR with the lowest WER in Spanish (FLEURS 2.9 %);
Nemotron 3 Diarization had the best DER on real Spanish (12.6 % vs 22.8 % pyannote) on
soniqo.audio.

## Measured in the service (Nov 2026, one 8-minute TV clip, RTX 5090)

- Meeting, DiCoW, including service start: 58 s; batch of two halves with prints: 12 s.
- Note of 75 s: 23 s cold, 1.4 s with Canary loaded.
- The 4 voices of the first half were recognised in the second (0.86–0.97) — an easy case
  (same session and microphone); it says nothing about thresholds across meetings.
- Against YouTube's automatic captions (single stream, no speakers): DiCoW contains 91 % of
  its words and adds ~340 more, mostly speech under overlap or laughter; Canary 84 %.
- The idle service keeps ~0.9 GB of VRAM (its CUDA context) until it exits.

## Design decisions (Nov 2026, not measured yet)

- **Voices**: mean of prints + cosine is the usual baseline; "by the book" PLDA calibrates
  better with a varying number of samples, but needs trained parameters and assumes
  independent samples (it does worse with same-session samples): hence the per-recording
  weight saturates. Two thresholds (recognise / learn), as ThyVoice (Foyer, 2026) and
  OpenWhispr do. AS-Norm discarded: it needs a large cohort similar to the data.
- **Real-time voice chat**: out of scope for this service (streaming, <1 s latency, model
  always loaded). The `note` profile is enough for push-to-talk dictation.

## Prior art (surveyed Nov 2026; from READMEs, none of them run)

Nothing found covers the combination this repo needs — Linux + NVIDIA, overlap-aware ASR,
stateless service, voices scoped per project — but each piece exists elsewhere:

- **Meet2Notes** (MIT; Linux/Windows/macOS): the closest overall. Same diarizer (Nemotron 3)
  and TitaNet prints, local LLM notes, HTTP API, jobs and an MCP server. It is a full
  application with its own SQLite workspace (the opposite of stateless), and it does not
  describe any overlap-aware ASR. Its voice matching requires a threshold **plus a margin
  over the next candidate plus agreement between fragments** — worth copying.
- **millet** (GPL-3.0; Linux + NVIDIA): CLI pipeline, WhisperX + pyannote (gated, HF
  token), per-team profile files, profiles updated only on confirmed labels (running mean),
  dual-channel capture (mic = you, system audio = the rest). No overlap handling.
- **whosaid** (MIT; Apple Silicon only): registry of named voices, refuses to overwrite a
  print that does not match unless `--force`, export/import, MCP server.
- **OpenWhispr** (desktop app): one centroid per profile as a running mean; cosine ≥0.70
  auto-confirm, 0.55–0.70 suggest; retroactive relabel. No overlap handling.
- None describes: remembering **unnamed** voices across recordings, a shared catalogue with
  per-project links, duration-saturating weights, or keeping observations separately.
- Servers (Speaches, whisperx-api-server): OpenAI-compatible APIs around Whisper/WhisperX;
  pyannote diarization, no overlap-aware ASR, no voice identity.

## Rules

- **Never** upload audio, transcripts or voice prints to the repo (`.gitignore`) or to
  external services.
- Leave no copies of audio outside the output folder. The service only creates temporary
  copies (uploads, WAVs) in `$XDG_RUNTIME_DIR` and deletes them.
- The service never takes a path from a client: audio arrives as an upload, and `ref` is
  only echoed back. No endpoint may read or write the client's files.
- **Agents do not read the content of transcripts** (`output/`) unless the user explicitly
  allows it for specific recordings: putting it in the context of a cloud model breaks the
  "all local" promise. To verify, `--meta-only` (metadata without text) and statistics;
  never `-o -` (`note`'s default) or `-f json`, which print the content. Nor do they list or
  print real voice libraries: to test, use synthetic libraries.
- **Voice prints = biometric data (GDPR art. 9), named or not**: only from people who have
  consented. Automatic saving is **off by default** and is turned on per project
  (`scribe voices auto on`) only where everyone speaking has consented. Without it, the
  library only grows with `scribe label` / `scribe voices enroll`. Agents do not turn
  automatic saving on or enrol voices on their own.
- The service does not write outside its temporaries and does not read voice libraries:
  prints travel to the client, and the client compares and stores.
- Warn the user before running GPU tests or installing heavy dependencies. Those in
  `tests/` load no models.
- The code that runs with the client (`cli.py`, `voices.py`, `render.py`, `protocol.py`)
  uses only the standard library: it starts in milliseconds without the models'
  environment.
- Code, comments, messages and docs are in English. The Spanish LLM prompts stay in Spanish.

## Environment

- Toolchain (Python 3.12, uv, ffmpeg) from Nix in `flake.nix`; packages from `uv.lock`
  (main) and `dicow/uv.lock` (DiCoW stage). Install: `uv sync --frozen` (DiCoW syncs itself
  on first use). The command ends up in `.venv/bin/scribe`; to use it from other
  folders, link it into the PATH (the client does not need the devShell).
- `scripts/service.sh` starts the daemon with the full environment: it loads `.env.local`
  and enters the devShell with `nix develop` if needed. Without Nix, it uses the toolchain
  on the PATH.
- NeMo from PyPI, 3.1.0 or later (the first there that loads Nemotron-3-Diarization), never
  built here (`no-build-package`). PyTorch 2.12 cu132 in both environments (shared via the uv cache).
- DiCoW's remote code (`trust_remote_code`) has been reviewed (no network, system or file
  access) and is pinned to commit `99c64e8`; if the revision changes, review it again.
- On NixOS the devShell sets `LD_LIBRARY_PATH` (libstdc++, zlib, `/run/opengl-driver/lib`)
  and `TRITON_LIBCUDA_PATH` (without it Triton looks for `/sbin/ldconfig`, which NixOS
  lacks).
- Fish completions in `completions/`, enabled from `.envrc` (`PROJECT_FISH_COMPLETIONS`):
  only inside the repo.
- VRAM: ~12 GB free for a meeting (checked at the start of each batch). If Ollama has a
  model pinned: `ollama-ctl pin off`.
- Installed with Nix (`flake.nix` → `packages.scribe`): the command plus
  `libexec/scribe-service` (`nix/scribe-service.sh`), which brings Python, uv, ffmpeg and the
  wheels' libraries; uv installs the heavy packages from the shipped locks into
  `~/.local/share/scribe/{env,dicow-env}`, re-synced when Python or `uv.lock` change
  (`scribe setup` does it upfront). No code may assume the checkout: `SCRIBE_SERVICE_CMD` and
  `SCRIBE_DICOW_PROJECT`/`SCRIBE_DICOW_ENV` default to it.
- Where the installed service runs (tn-verde), its socket is the default one: develop
  against another with `SCRIBE_SOCKET=$XDG_RUNTIME_DIR/scribe-dev/service.sock` in
  `.env.local`.

## Quality

`scripts/check.sh` (ruff lint + format + `tests/`, no GPU).

## Pending

- Calibrate the voice thresholds and τ on real recordings; consider Meet2Notes' margin and
  fragment-agreement criteria.
- Other languages and translation: untested with the real models; language detection
  measured only on Spanish.
- If the service is killed with SIGKILL in the middle of DiCoW, that subprocess is orphaned
  until it finishes (SIGTERM does stop it).
- Warn if Ollama does not load the LLM 100 % on GPU (query `/api/ps` after loading).
- lhotse creates an empty `~/.lhotse/tools/` on import (fixed path, no variable). Harmless.
- If recording with several microphones, evaluate separation/beamforming before the ASR.
- Suggest names from calendar attendees (today, `--attendees` by hand).
