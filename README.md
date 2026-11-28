# scribe

Local service (NVIDIA GPU) that transcribes meetings, calls and voice messages telling
speakers apart, writes minutes and recognises known voices. Tuned for Spanish.

- **Who speaks**: Nemotron 3 Diarization.
- **What is said**: DiCoW (Whisper conditioned on the diarization; it recovers what is said
  even when people talk over each other) or, with `--asr canary`, Canary-1B-v2 (more
  readable on clean audio).
- **Correction and minutes**: a local LLM through [Ollama](https://ollama.com).
- **Names**: local voice prints (TitaNet).

A daemon acts as a single queue in front of the GPU and **stores nothing**: it receives the
audio with each job and returns the result. The `scribe` command is a light client that
writes into the folder it is called from, so each client or project has its own `output/`,
voices and glossary. Client and daemon speak HTTP over a Unix socket, or over the network
when the daemon serves [other machines](#from-other-machines).

## Requirements

- Linux with an NVIDIA GPU and a driver supporting CUDA 13; ~12 GB of free VRAM.
- Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on the PATH.
- For correction and minutes: Ollama with `qwen3.8:27b-q6-mtp` (or another, with `--llm`;
  `OLLAMA_HOST` if it is not on `localhost:11434`). If Ollama has a model pinned in memory,
  release it first.

With Nix + direnv, entering the folder is enough (`direnv allow` after reviewing `.envrc`).

## Installation

### With Nix

The flake exports the package (`packages.x86_64-linux.scribe`, and `overlays.default`). It
brings the command, the service, Python, uv and ffmpeg; the heavy Python packages (PyTorch,
NeMo, the DiCoW stage) uv installs from the locks into `~/.local/share/scribe`, once:

```sh
nix profile install github:AntonCVM/scribe   # or as an input of your own flake
scribe setup                                  # several GB; the service would do it anyway
```

The service is `libexec/scribe-service` in the package: run it from a systemd user socket
(`ListenStream=%t/scribe/service.sock`) and it starts with the first job, or let the client
start it. `VOICE_MODELS_DIR` defaults to `~/.local/share/scribe/models`.

### From a checkout

```sh
uv sync --frozen
cp .env.local.example .env.local   # optional: where to keep the models
```

The command ends up in `.venv/bin/scribe`. To use it from any folder, link it into your
PATH:

```sh
ln -s "$PWD"/.venv/bin/scribe ~/.local/bin/
```

The service starts by itself with the first job (`scripts/service.sh`; with systemd, as the
user unit `scribe`: `journalctl --user -u scribe`), frees the GPU
after 5 min without work and exits after 30. `scribe queue` shows what it is doing.

## Usage

From the client's or project's folder:

```sh
scribe run --correct --minutes meeting1.m4a meeting2.m4a
```

Several recordings in one command are processed stage by stage: each model is loaded once.
The DiCoW stage uses its own environment (`dicow/`), which uv prepares the first time.

For each recording, in `./output/` (or `--out`):

| File | Content |
|---|---|
| `meeting1.md` | Transcript: `**Speaker N** [hh:mm:ss]: text` |
| `meeting1.corrected.md` | The same, corrected by the LLM (`--correct`) |
| `meeting1.en.md` | Translation into that language (`--translate en`) |
| `meeting1.minutes.md` | Minutes: participants, summary, decisions, tasks… (`--minutes`) |
| `meeting1.json` | Data to reprocess (segments, turns, names…) |
| `glossary.txt` | Glossary shared by the batch, proposed by the LLM |

### Voice messages

```sh
scribe run --profile note message.ogg     # the text, to standard output; saves nothing
```

A single voice, no diarization: fast, and the model stays loaded between consecutive notes.

### Leaving no trace

```sh
scribe run video.m4a --no-save            # the transcript with speakers, to stdout
```

For one-off queries (a public video, someone else's audio): it writes no `output/`, saves no
voices, and the file name does not appear in the service log. Voices you already know are
still recognised, read-only.

### Other languages

```sh
scribe run call.m4a --language en --correct --minutes
```

`--language` is passed to the ASR (default `es`). The LLM prompts are in Spanish for Spanish
audio and switch to the language-neutral English ones otherwise (minutes then come out in
English); force either with `--prompt-lang es|en`. Only Spanish has been tested.

### Translation

```sh
scribe run call.m4a --language en --correct --translate es --minutes
scribe correct output/call.json --no-correct --translate fr   # from the earlier correction
```

`--translate LANG` adds `call.LANG.md`, same speakers and times, translated turn by turn after
the correction (the corrected original stays next to it to check against). The minutes are
then written from the translation, in that language.

### For agents and scripts

```sh
scribe run call.wav --out /wherever --json
```

Only metadata goes to stdout (paths, duration, speakers, words), never the content; progress
goes to stderr. `--no-wait` queues and returns an id; `--collect ID` picks it up later
(uncollected results expire in an hour). `scribe cancel ID` cancels a job, queued or
running (it stops at its next step); Ctrl-C while waiting does the same.

### Glossary

The LLM proposes a glossary shared by the batch (`output/glossary.txt`). Review it and leave
it as `./glossary.txt` in the client's folder: from then on only that one is used.
`--glossary "Name, Company"` adds terms; `--glossary-file` uses another file.

### Only the LLM part

```sh
scribe correct output/*.json --minutes     # corrects and writes minutes
scribe correct output/*.json --only-minutes
scribe correct output/*.json --no-correct --translate en
```

### Voices

**A voice print is biometric data, named or not: keep it only with the person's consent.**

```sh
scribe name output/meeting1.json speaker_0=Ana "speaker_2=Luis Pérez"
```

Puts the names in that recording and saves each person's voice in that folder's `./voices/`.
In the project's following recordings they are recognised by themselves. With `--no-save` it
only renames. Each speaker's `speaker_N` is in the `.json` (`turns`).

If everyone who speaks in a project has consented, automatic saving also remembers whoever
has no name yet:

```sh
scribe voices auto on          # in the project's folder
scribe run meeting2.m4a --attendees "Ana, Luis"
scribe voices                  # project and shared voices
scribe voices suggest          # what to link, merge or confirm
scribe voices name voice_a3f9c1 Ana       # applied to all their recordings
```

Each new speaker gets a stable identifier (`voice_a3f9c1`) that repeats across recordings;
naming them updates the earlier transcripts. Unnamed voices are deleted after 90 days
without reappearing.

Voices that appear in several projects (your own) go to the shared catalogue,
`~/.local/share/scribe/voices/`:

```sh
scribe voices enroll my-note.ogg "My Name" --shared   # from audio that is only you
scribe voices always "My Name" on        # consult it in every project
scribe voices promote Ana                # move a project voice up (or update it)
scribe voices link voice_a3f9c1 Ana      # this project voice is that shared one
scribe voices delete Ana [--shared]      # e.g. when consent is withdrawn
```

A project only compares against the shared voices it has linked and those marked `always`.
In fish, when naming or linking, Tab proposes candidates ordered by voice similarity and by
the attendee lists.

## From other machines

The machine with the GPU (or a VM it is passed to) can serve the rest of your network: the
same HTTP API as on the local socket, on a TCP port, and every request needs a token. The
processing stays on your own hardware; what changes is that the audio travels from the
client to that machine, so keep the port on a private network (Tailscale, a LAN you trust)
or behind a proxy with TLS: the service itself does not encrypt.

On the server, one token per client in a file only you can read:

```sh
mkdir -p ~/.config/scribe && cd ~/.config/scribe
printf 'laptop %s\n' "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" >> tokens
chmod 600 tokens
SCRIBE_TOKENS=~/.config/scribe/tokens scribe serve --listen 100.64.0.1:8765
```

(`SCRIBE_LISTEN` and `SCRIBE_TOKENS` can go in `.env.local` instead, for the service that
starts on demand.) On each client, the address and its token:

```sh
export SCRIBE_HOST=100.64.0.1:8765
echo "<laptop's token>" > ~/.config/scribe/token && chmod 600 ~/.config/scribe/token
scribe run meeting.m4a          # uploads the audio, writes ./output here, as always
```

Each token sees and cancels only its own jobs; on the server, `scribe queue` shows all of
them and whose they are. Voices and transcripts stay on each client, as with the local
service. Requests from web browsers (with an `Origin` header) are refused, so a web page
cannot drive the service even from the same machine. Without a token, `/v1/health` is the
only thing that answers.

The API, for other clients (`curl`, scripts): see `src/scribe/protocol.py`.

## Checks

```sh
./scripts/check.sh    # lint, format and tests (no GPU)
```

## License

MIT, see [LICENSE](LICENSE). It covers this code only: the models it downloads
(Canary-1B-v2, Nemotron-3-Diarization, TitaNet-L, DiCoW) and NeMo come under their own
licenses.
