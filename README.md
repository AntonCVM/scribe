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
- Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on the PATH; `yt-dlp` for links.
- For correction and minutes: Ollama with `qwen3.8:27b-q6-mtp` (or another, with `--llm`;
  `OLLAMA_HOST` if it is not on `localhost:11434`). If Ollama has a model pinned in memory,
  release it first.

With Nix + direnv, entering the folder is enough (`direnv allow` after reviewing `.envrc`).

## Installation

### With Nix

The flake exports the package (`packages.x86_64-linux.scribe`, and `overlays.default`). It
brings the command, the service, Python, uv, ffmpeg and yt-dlp; the heavy Python packages (PyTorch,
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

Two commands transcribe, depending on who speaks:

```sh
scribe note message.opus             # one voice: the text, to stdout; saves nothing
scribe meeting -cm meeting1.m4a      # several: who said what, into ./output (+ correction, minutes)
```

Short and long options are the same thing (`-c` = `--correct`, `-m` = `--minutes`,
`-s` = `--summary`, `-t LANG` = `--translate LANG`, `-l` = `--language`, `-o` = `--out`,
`-f` = `--format`).
Several recordings in one command are processed stage by stage: each model is loaded once.

### Meetings, calls, interviews

From the client's or project's folder, `scribe meeting` writes for each recording, in
`./output/` (or `-o DIR`):

| File | Content |
|---|---|
| `meeting1.md` | Transcript: `**Speaker N** [hh:mm:ss]: text` |
| `meeting1.corrected.md` | The same, corrected by the LLM (`-c`) |
| `meeting1.en.md` | Translation into that language (`-t en`) |
| `meeting1.minutes.md` | Minutes: participants, summary, decisions, tasks… (`-m`) |
| `meeting1.summary.md` | A summary in a few lines of prose (`-s`) |
| `meeting1.json` | Data to reprocess (segments, turns, names…) |
| `glossary.txt` | Glossary shared by the batch, proposed by the LLM |

`--asr canary` swaps DiCoW for Canary (more readable on clean audio, worse with overlaps).
The DiCoW stage uses its own environment (`dicow/`), which uv prepares the first time.

### Voice messages

```sh
scribe note message.opus             # the text
scribe note *.opus | wl-copy         # several, to the clipboard
scribe note -c message.opus          # corrected by the LLM
scribe note -s message.opus          # summarised in a line or two
scribe note message.opus -o notes    # saved as notes/message.{json,md} instead
```

A single voice, no diarization: fast, and the model stays loaded between consecutive notes.

### Pipes: everything through stdout

`-o -` sends the result to standard output instead of files, and `-` as the audio reads it
from standard input:

```sh
yt-dlp -qf bestaudio -o - URL | scribe meeting - -o - > interview.md
scribe meeting talk.m4a -o - -t es           # an English talk, translated
scribe meeting call.m4a -o - -cm             # only the minutes come out
yt-dlp -qf bestaudio -o - URL | scribe meeting - -o - -s   # what a video says, in a paragraph
scribe note message.opus -f json | jq .      # the whole result, one JSON line per audio
```

What comes out is the most finished thing asked for: the summary and/or the minutes (the
summary first), else the translation, else the correction, else the transcript. `-f text` (a note's default) is plain text, `md` (a
meeting's) has speakers and times, `json` everything.

To stdout **nothing is left behind**: no file, no voice saved, and the service is not even
told the file's name. Known voices are still recognised, read-only. That is why `note` does
it by default, and it suits a public video or someone else's audio.

### Links and the video's own captions

A link instead of a file is fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp)
(YouTube, Instagram, TikTok, podcasts… any site it knows):

```sh
scribe meeting -s 'https://www.youtube.com/watch?v=…'   # ./output/<title>.{md,json,summary.md}
scribe note -o - 'https://…'                             # to stdout, nothing left behind
scribe note --captions 'https://…'                       # the site's captions, no GPU
```

The audio waits in a private temporary folder until it is uploaded, then goes. To stdout the
service never sees the link or the title; in files the JSON keeps the link as the source.
One video per link (a playlist is refused). Sites that want a login (much of Instagram) are
not supported yet.

`--captions` uses the subtitles that come with the video instead of transcribing it: the
site's human ones first, else its automatic ones but only in the language spoken (the others
are machine translations), or a text subtitle track inside a local file. It takes seconds and
no GPU, but it is one speaker and the site's quality (automatic captions come without
punctuation: `-c` helps). Where there are none, the audio is transcribed as usual.

### Language

`-l auto` (the default) detects the language of each recording from a few stretches of
speech (AmberNet, 107 languages; for a note, one of Canary's 25). It may fail on very short
audio or mixed languages: `-l es` forces it (and skips the detection). Catalan and Galician
count as Spanish, since the identifier mistakes Spanish from Spain for them: audio really in
those needs `-l ca` / `-l gl`. The detected language is shown in the progress
and stored in the JSON.

The LLM prompts are in Spanish for Spanish audio and switch to the language-neutral English
ones otherwise (minutes then come out in English); `--prompt-lang es|en` forces either. Only
Spanish has been tested.

### Translation

```sh
scribe meeting call.m4a -l en -c -t es -m
scribe refine output/call.json -t fr          # later, from the earlier correction
```

`-t LANG` adds `call.LANG.md`, same speakers and times, translated turn by turn after the
correction (the corrected original stays next to it to check against). The minutes and the
summary are then written from the translation, in that language.

### For agents and scripts

```sh
scribe meeting call.wav -o /wherever --meta-only
```

Only metadata goes to stdout (paths, duration, speakers, words), never the content; progress
goes to stderr. `--no-wait` queues and prints an id; `scribe collect ID` picks it up later,
as it was sent (files, or stdout if it was sent with `-o -`; uncollected results expire in
an hour). `scribe cancel ID` cancels a job, queued or running (it stops at its next step);
Ctrl-C while waiting does the same.

### Glossary

The LLM proposes a glossary shared by the batch (`output/glossary.txt`). Review it and leave
it as `./glossary.txt` in the client's folder: from then on only that one is used.
`-g "Name, Company"` adds terms; `--glossary-file` uses another file.

### Only the LLM part

```sh
scribe refine output/*.json -cm      # corrects and writes minutes
scribe refine output/*.json -m       # only the minutes (from the correction, if there is one)
scribe refine output/*.json -t en    # only the translation
scribe refine output/*.json -s       # a summary of each
```

### Voices

**A voice print is biometric data, named or not: keep it only with the person's consent.**

```sh
scribe label output/meeting1.json speaker_0=Ana "speaker_2=Luis Pérez"
```

Puts the names in that recording and saves each person's voice in that folder's `./voices/`.
In the project's following recordings they are recognised by themselves. With `--no-voices`
it only renames. Each speaker's `speaker_N` is in the `.json` (`turns`).

If everyone who speaks in a project has consented, automatic saving also remembers whoever
has no name yet:

```sh
scribe voices auto on          # in the project's folder
scribe meeting meeting2.m4a --attendees "Ana, Luis"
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
scribe meeting meeting.m4a      # uploads the audio, writes ./output here, as always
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
