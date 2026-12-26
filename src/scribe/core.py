"""Core: from audio files to turns per speaker. Computes and returns; stores nothing.

It only writes into the temporary directory it is given (intermediate WAVs). It is used by
the service (`service.py`), the only process that touches the GPU.

- Who speaks: nvidia/Nemotron-3-Diarization (up to 8 speakers).
- What is said, two options:
  - DiCoW (default for meetings): Whisper conditioned on the diarization, one pass per
    speaker; it recovers what is said even when people talk over each other. It runs in its
    own environment (`dicow/`).
  - Canary-1B-v2: ASR with word timestamps; each word goes to the dominant speaker. More
    readable on clean recordings, but in overlaps it only hears the dominant voice.
- Voice prints: TitaNet-L over the stretches where each speaker is alone.

Profile `note` (voice message, one person): no diarization, Canary directly.

The NeMo models share a single slot on the GPU (`resident_model`): asking for another frees
the previous one, and the last one stays loaded until the service has been idle for a while,
so a run of voice notes does not reload Canary every time.
"""

import contextlib
import functools
import gc
import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from scribe.voices import MODEL as PRINT_MODEL

DIAR_MODEL = "nvidia/Nemotron-3-Diarization"
ASR_MODEL = "nvidia/canary-1b-v2"
# Spoken language identification (VoxLingua107's 107 languages), for `language: auto`.
LANGID_MODEL = "langid_ambernet"
# AmberNet hears Spanish from Spain as Catalan or Galician (measured: on a SER radio clip,
# `es` never above 0.22, ca/gl up to 0.93 per stretch): their probability counts as Spanish.
# Audio really in Catalan or Galician needs `-l ca` / `-l gl`.
LANGID_FOLD = {"ca": "es", "gl": "es"}
# What Canary-1B-v2 transcribes: a note (always Canary) can only be heard as one of these.
CANARY_LANGUAGES = frozenset(
    [
        "bg",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fi",
        "fr",
        "hr",
        "hu",
        "it",
        "lt",
        "lv",
        "mt",
        "nl",
        "pl",
        "pt",
        "ro",
        "ru",
        "sk",
        "sl",
        "sv",
        "uk",
    ]
)

# The DiCoW stage's project (pyproject.toml, uv.lock, dicow_batch.py) and the environment uv
# keeps for it. From a checkout, `dicow/` and its `.venv`; installed, the packaged wrapper
# points them at the store and at ~/.local/share/scribe (nix/scribe-service.sh).
DICOW = Path(
    os.environ.get("SCRIBE_DICOW_PROJECT") or Path(__file__).resolve().parents[2] / "dicow"
)
DICOW_ENV = os.environ.get("SCRIBE_DICOW_ENV")
# Or its Python, with that environment already made (nothing is installed: no uv).
DICOW_PYTHON = os.environ.get("SCRIBE_DICOW_PYTHON")

# Progress. The service replaces this module-level `print` to forward it to clients.
print = functools.partial(print, flush=True)


class CoreError(RuntimeError):
    pass


def check_cancelled():
    """Raise if the running job was cancelled: called between steps (each audio, each Canary
    window). The service replaces it; here, never."""


_children = set()  # running DiCoW subprocesses, to stop them if the job or the service ends


def stop_children():
    """Stop the DiCoW subprocesses (their whole process group: `uv run` and its Python) and
    wait for them, so no one is left writing into a temporary directory being deleted."""
    for process in list(_children):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        _children.discard(process)


def configure_caches():
    """All model downloads go to VOICE_MODELS_DIR (default ./models).

    Called before importing NeMo or huggingface_hub, which read these variables on import.
    """
    base = Path(os.environ.get("VOICE_MODELS_DIR") or "models").resolve()
    base.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(base))
    os.environ.setdefault("HF_XET_CACHE", str(base / ".xet-cache"))
    os.environ.setdefault("NEMO_CACHE_DIR", str(base / "nemo"))
    return base


def to_wav(source, target):
    """Convert any audio to 16 kHz mono WAV, which is what the models expect.

    `-protocol_whitelist file`: ffmpeg only opens local files, even if the audio is a
    playlist or a container pointing elsewhere (everything stays local).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-protocol_whitelist", "file",
         "-i", str(source), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    if r.returncode != 0:
        reason = (r.stderr.strip().splitlines() or ["unknown error"])[-1]
        raise CoreError(f"ffmpeg could not read the audio: {reason}")
    return target


def check_gpu(minimum_gb=12):
    """Stop before starting if there is no CUDA GPU or not enough free VRAM.

    Better a clear message up front than silently falling back to CPU or an OOM halfway.
    """
    import torch

    if not torch.cuda.is_available():
        raise CoreError("No CUDA GPU detected (driver or LD_LIBRARY_PATH?).")
    free, total = (b / 2**30 for b in torch.cuda.mem_get_info())
    print(f"[gpu] {torch.cuda.get_device_name(0)}: {free:.1f} of {total:.1f} GB free")
    if free < minimum_gb:
        raise CoreError(
            f"Only {free:.1f} GB of VRAM free and ~{minimum_gb} are needed. "
            "Free the GPU (unload the models of other services) and run it again."
        )


def load_on_gpu(cls, name):
    return cls.from_pretrained(name).to("cuda").eval()


_resident = {}  # {key: model}: at most one


def resident_model(key, load):
    if key not in _resident:
        release_models()
        _resident[key] = load()
    return _resident[key]


def has_resident(key=None):
    return bool(_resident) if key is None else key in _resident


def holds_gpu():
    """This process has the GPU open: some of it is taken even with no model loaded."""
    # The worker may be halfway through importing torch: a module without its `cuda` yet.
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    initialized = getattr(cuda, "is_initialized", None)
    return initialized is not None and initialized()


# The language identifier lives outside that slot: it is small (~30M parameters), and loading
# it must not evict Canary between one note and the next. Released with everything else.
_langid = {}


def release_models():
    _resident.clear()
    _langid.clear()
    if "torch" in sys.modules:  # without torch loaded there is nothing to empty
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def _load_diarizer():
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = load_on_gpu(SortformerEncLabelModel, DIAR_MODEL)
    # "Offline" (very high latency) configuration from the model card.
    m = model.sortformer_modules
    m.chunk_len = 340
    m.chunk_right_context = 40
    m.fifo_len = 40
    m.spkcache_update_period = 300
    m.spkcache_len = 264
    model._check_streaming_parameters()
    return model


def diarize(wavs):
    import torch

    model = resident_model("diar", _load_diarizer)
    result = {}
    for wav in wavs:
        check_cancelled()
        t = time.time()
        with torch.inference_mode():
            pred = model.diarize(audio=[str(wav)], batch_size=1)
        segments = []
        for s in pred[0]:
            start, end, speaker = str(s).replace(",", " ").split()[:3]
            segments.append({"start": float(start), "end": float(end), "speaker": speaker})
        result[wav] = segments
        n = len({s["speaker"] for s in segments})
        print(f"[diar] {wav.stem}: {len(segments)} segments, {n} speakers, {time.time() - t:.0f} s")
    return result


def speech_spans(segments):
    """Union of every speaker's segments: the intervals in which someone speaks."""
    spans = []
    for s in sorted(segments, key=lambda s: s["start"]):
        if spans and s["start"] <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], s["end"])
        else:
            spans.append([s["start"], s["end"]])
    return spans


def windows_of(segments, duration, maximum=40.0):
    """Split the recording into windows of ≤`maximum` s, cutting in silences (nobody speaks).

    Every word is transcribed once and with context, and GPU memory stays bounded whatever
    the duration. 40 s is the longest duration Canary was trained on. Only if someone speaks
    for more than `maximum` s without a pause is the cut made mid-speech.
    """
    windows, start, speech_end = [], 0.0, None
    for a, b in speech_spans(segments):
        if speech_end is not None and b - start > maximum:
            cut = (speech_end + a) / 2  # middle of the silence
            windows.append((start, cut))
            start = cut
        while b - start > maximum:  # monologue without pauses: hard cut
            windows.append((start, start + maximum))
            start += maximum
        speech_end = b
    windows.append((start, duration))
    return [(a, b) for a, b in windows if b - a > 0.1]


def central_cut(segments, a, b):
    """The silence point inside (a, b) closest to the centre; if there is none, the centre."""
    centre = (a + b) / 2
    spans = [t for t in speech_spans(segments) if t[1] > a and t[0] < b]
    silences = [(x[1] + y[0]) / 2 for x, y in itertools.pairwise(spans) if a < x[1] < y[0] < b]
    return min(silences, key=lambda c: abs(c - centre), default=centre)


def transcribe_window(model, audio, sr, segments, a, b, language):
    """Words with absolute times for the window (a, b).

    Sometimes Canary returns the text but the time alignment comes back empty (seen in
    windows with heavy overlap). Then the window is split in two at a silence and retried;
    if that fails too, the words are spread evenly and a warning is printed.
    """
    import torch

    with torch.inference_mode():
        (hyp,) = model.transcribe(
            [audio[int(a * sr) : int(b * sr)]],
            source_lang=language,
            target_lang=language,
            timestamps=True,
            batch_size=1,
            verbose=False,
        )
    timed = hyp.timestamp["word"]
    text = hyp.text.split()
    if timed or not text:
        return [{"word": w["word"], "start": a + w["start"], "end": a + w["end"]} for w in timed]
    if b - a > 8:
        c = central_cut(segments, a, b)
        return transcribe_window(model, audio, sr, segments, a, c, language) + transcribe_window(
            model, audio, sr, segments, c, b, language
        )
    print(f"[warning] {a:.0f}-{b:.0f} s: no word timestamps, spread evenly")
    step = (b - a) / len(text)
    return [
        {"word": w, "start": a + i * step, "end": a + (i + 1) * step} for i, w in enumerate(text)
    ]


def overlaps(word, segments):
    """Seconds of the word that fall on each speaker. If none, the closest one with 0."""
    by_speaker = {}
    for s in segments:
        overlap = min(word["end"], s["end"]) - max(word["start"], s["start"])
        if overlap > 0:
            by_speaker[s["speaker"]] = by_speaker.get(s["speaker"], 0.0) + overlap
    if not by_speaker and segments:
        middle = (word["start"] + word["end"]) / 2
        nearest = min(segments, key=lambda s: min(abs(middle - s["start"]), abs(middle - s["end"])))
        by_speaker[nearest["speaker"]] = 0.0
    return by_speaker or {"?": 0.0}


def without_loops(words, maximum=4):
    """Trim degenerate decoder repetitions ("no, no, no, no, no, …")."""
    clean, run = [], 0
    for p in words:
        same = (
            clean and p["word"].strip(",.¿?¡!").lower() == clean[-1]["word"].strip(",.¿?¡!").lower()
        )
        run = run + 1 if same else 1
        if run <= maximum:
            clean.append(p)
    return clean


def sentences_of(words, pause=0.5):
    """Group words into sentences: cut after final punctuation or at pauses of ≥`pause` s.

    Canary sometimes leaves long stretches unpunctuated; without cutting at pauses, one
    "sentence" could span several speakers and the per-sentence vote would give it whole to
    the dominant one.
    """
    sentences, current = [], []
    for p, following in zip(words, words[1:] + [None], strict=True):
        current.append(p)
        ends = p["word"].rstrip("\"'»)").endswith((".", "?", "!", "…"))
        if ends or following is None or following["start"] - p["end"] >= pause:
            sentences.append(current)
            current = []
    return sentences


def assign_speakers(words, segments, dominance=0.7, island=2):
    """Speaker of each word, smoothed.

    Diarization edges are not exact at word level, so a sentence goes whole to whoever has
    ≥`dominance` of its time; if nobody dominates (they really overlap) it stays word by
    word. Then islands of ≤`island` words between two stretches of the same speaker go to
    that speaker.
    """
    speakers = []
    for sentence in sentences_of(words):
        per_word = [overlaps(p, segments) for p in sentence]
        total = {}
        for d in per_word:
            for h, x in d.items():
                total[h] = total.get(h, 0.0) + x
        whole = sum(total.values())
        leader = max(total, key=total.get)
        if whole > 0 and total[leader] / whole >= dominance:
            speakers += [leader] * len(sentence)
        else:
            speakers += [max(d, key=d.get) for d in per_word]
    # islands: short runs wedged between the same speaker
    runs = []
    for h in speakers:
        if runs and runs[-1][0] == h:
            runs[-1][1] += 1
        else:
            runs.append([h, 1])
    for i in range(1, len(runs) - 1):
        if runs[i][1] <= island and runs[i - 1][0] == runs[i + 1][0]:
            runs[i][0] = runs[i - 1][0]
    return [h for h, n in runs for _ in range(n)]


def turns_of(words, segments):
    """Assign each word to its speaker and group consecutive same-speaker words into turns."""
    words = without_loops(words)
    turns = []
    for p, h in zip(words, assign_speakers(words, segments), strict=True):
        if turns and turns[-1]["speaker"] == h:
            turns[-1]["words"].append(p["word"])
            turns[-1]["end"] = p["end"]
        else:
            turns.append({"speaker": h, "start": p["start"], "end": p["end"], "words": [p["word"]]})
    return [
        {
            "speaker": t["speaker"],
            "start": t["start"],
            "end": t["end"],
            "text": " ".join(t["words"]),
        }
        for t in turns
    ]


def trim_repetitions(words, maximum=3, n_max=6):
    """Trim decoder loops: a word or phrase repeated more than `maximum` times in a row
    ("yo lo sé yo lo sé yo lo sé yo lo sé…", "rey de un rey de un rey de…")."""
    norm = [p.lower().strip(",.;:¿?¡!…") for p in words]
    out, i = [], 0
    while i < len(words):
        for n in range(1, n_max + 1):
            reps = 1
            while norm[i + reps * n : i + (reps + 1) * n] == norm[i : i + n]:
                reps += 1
            if reps > maximum:
                out += words[i : i + n * maximum]
                i += n * reps
                break
        else:
            out.append(words[i])
            i += 1
    return out


def energy_windows(audio, sr, maximum=40.0, margin=10.0, frame=0.3):
    """Windows of ≤`maximum` s without diarization (voice notes): cut at the `frame`-second
    stretch with the least energy within the last `margin` s of each window."""
    import numpy as np

    duration, windows, start = len(audio) / sr, [], 0.0
    step = int(frame * sr)
    while duration - start > maximum:
        a, b = int((start + maximum - margin) * sr), int((start + maximum) * sr)
        points = range(a, b - step + 1, step // 2)
        energies = [float(np.mean(audio[i : i + step] ** 2)) for i in points]
        cut = (points[int(np.argmin(energies))] + step / 2) / sr
        windows.append((start, cut))
        start = cut
    windows.append((start, duration))
    return [(a, b) for a, b in windows if b - a > 0.1]


def transcribe_canary(wavs, diar, language, undiarized=()):
    """Canary by windows. `undiarized`: wavs whose windows are cut by energy."""
    import soundfile as sf
    from nemo.collections.asr.models import ASRModel

    model = resident_model("canary", lambda: load_on_gpu(ASRModel, ASR_MODEL))
    result = {}
    for wav in wavs:
        t = time.time()
        audio, sr = sf.read(str(wav), dtype="float32")
        if wav in undiarized:
            windows = energy_windows(audio, sr)
        else:
            windows = windows_of(diar[wav], len(audio) / sr)
        words = []
        for a, b in windows:
            check_cancelled()
            words += transcribe_window(model, audio, sr, diar[wav], a, b, language[wav])
        result[wav] = words
        print(
            f"[asr] {wav.stem}: {len(windows)} windows, {len(words)} words, {time.time() - t:.0f} s"
        )
    return result


def transcribe_dicow(wavs, diar, language, tmp):
    """Run the DiCoW stage (own environment) for the whole batch; returns {wav: turns}."""
    items = [
        {
            "wav": str(w),
            "segments": diar[w],
            "language": language[w],
            "output": str(w.with_suffix(".dicow.json")),
        }
        for w in wavs
    ]
    manifest = Path(tmp) / "dicow-manifest.json"
    manifest.write_text(json.dumps({"items": items}, ensure_ascii=False))
    # Its own environment, never the service's: neither the active venv nor the one uv was
    # told to use for the main project.
    env = {
        k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    if DICOW_ENV:
        env["UV_PROJECT_ENVIRONMENT"] = DICOW_ENV
    python = (
        [DICOW_PYTHON]
        if DICOW_PYTHON
        else ["uv", "run", "--frozen", "--project", str(DICOW), "python"]
    )
    process = subprocess.Popen(
        [*python, str(DICOW / "dicow_batch.py"), str(manifest)],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,  # its own process group, to stop uv and its Python together
    )  # fmt: skip
    _children.add(process)

    def forward():  # its progress, to whoever is following the job
        for line in process.stdout:
            print(line.rstrip())

    reader = threading.Thread(target=forward, daemon=True)
    reader.start()
    try:
        while process.poll() is None:
            check_cancelled()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
    finally:
        stop_children()
        reader.join(timeout=5)
    if process.returncode != 0:
        raise CoreError(f"The DiCoW stage failed (exit code {process.returncode}).")
    result = {}
    for w, it in zip(wavs, items, strict=True):
        turns = []
        for t in json.loads(Path(it["output"]).read_text())["turns"]:
            t["text"] = " ".join(trim_repetitions(t["text"].split()))
            # consecutive segments of the same speaker (nobody in between) become one turn
            if (
                turns
                and turns[-1]["speaker"] == t["speaker"]
                and t["start"] - turns[-1]["end"] < 1.5
            ):
                turns[-1]["text"] += " " + t["text"]
                turns[-1]["end"] = max(turns[-1]["end"], t["end"])
            else:
                turns.append(t)
        result[w] = turns
    return result


# --- voice prints ----------------------------------------------------------------------------

CHUNK_THRESHOLD = 0.4  # a chunk less similar than this to the speaker's mean is dropped


def exclusive_spans(segments, speaker, minimum=1.0, total=90.0, maximum=10.0):
    """Stretches where only `speaker` talks (no overlap), in chunks of ≤`maximum` s, longest
    first and up to `total` s (a compute cap: how much the recording weighs is decided later
    by the library from the seconds that come out of here)."""
    own = [s for s in segments if s["speaker"] == speaker]
    others = [s for s in segments if s["speaker"] != speaker]
    clean = []
    for s in own:
        # cut out the overlaps with other speakers and keep the free pieces
        pieces = [(s["start"], s["end"])]
        for o in others:
            new = []
            for a, b in pieces:
                if o["end"] <= a or o["start"] >= b:
                    new.append((a, b))
                else:
                    new += [(a, o["start"])] if o["start"] > a else []
                    new += [(o["end"], b)] if o["end"] < b else []
            pieces = new
        for a, b in pieces:
            while b - a >= minimum:
                clean.append((a, min(b, a + maximum)))
                a += maximum
    clean.sort(key=lambda t: t[0] - t[1])  # longest first
    chosen, accumulated = [], 0.0
    for a, b in clean:
        if accumulated >= total:
            break
        chosen.append((a, b))
        accumulated += b - a
    return chosen


def prints_of(model, audio, sr, segments, speakers=None):
    """{speaker: {"emb": normalised vector, "sec": seconds used}}.

    Mean of the prints of the speaker's exclusive chunks weighted by each chunk's duration
    (a print from little audio is noisier). Chunks that look little like the mean of the
    rest are dropped first: they are usually diarization errors (someone else).
    """
    import torch

    speakers = speakers or sorted({s["speaker"] for s in segments})
    result = {}
    for h in speakers:
        spans = exclusive_spans(segments, h)
        if not spans:
            continue
        chunks = [torch.tensor(audio[int(a * sr) : int(b * sr)]) for a, b in spans]
        lengths = torch.tensor([len(t) for t in chunks])
        batch = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True)
        with torch.inference_mode():
            _, emb = model.forward(
                input_signal=batch.to("cuda"), input_signal_length=lengths.to("cuda")
            )
        emb = torch.nn.functional.normalize(emb.float(), dim=-1).cpu()
        weights = lengths.float() / sr
        if len(spans) >= 3:
            total = (emb * weights[:, None]).sum(0)
            # each chunk against the mean of the others
            rest = torch.nn.functional.normalize(total[None, :] - emb * weights[:, None], dim=-1)
            good = (emb * rest).sum(-1) >= CHUNK_THRESHOLD
            if good.any():
                emb, weights = emb[good], weights[good]
        mean = torch.nn.functional.normalize((emb * weights[:, None]).sum(0), dim=0)
        result[h] = {"emb": mean.tolist(), "sec": float(weights.sum())}
    return result


def voice_prints(wavs, diar, speakers=None):
    import soundfile as sf
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    model = resident_model("prints", lambda: load_on_gpu(EncDecSpeakerLabelModel, PRINT_MODEL))
    result = {}
    for w in wavs:
        check_cancelled()
        audio, sr = sf.read(str(w), dtype="float32")
        result[w] = prints_of(model, audio, sr, diar[w], speakers)
        print(f"[voices] {w.stem}: print of {len(result[w])} speakers")
    return result


# --- language ----------------------------------------------------------------------------


def speech_chunks(segments, duration, size=10.0, count=4):
    """Up to `count` stretches of ≤`size` s where someone speaks, longest segments first."""
    chunks = []
    for seg in sorted(segments, key=lambda s: s["start"] - s["end"]):
        a = seg["start"]
        while a < seg["end"] and len(chunks) < count:
            b = min(seg["end"], a + size)
            if b - a >= 1.0 or not chunks:
                chunks.append((a, b))
            a = b
    return chunks or [(0.0, min(duration, size))]


def detect_languages(wavs, diar, allowed):
    """{wav: language code} heard in each audio, averaging the identifier's probabilities
    over a few stretches of speech. `allowed[wav]`: the codes its ASR can transcribe (None:
    any)."""
    import soundfile as sf
    import torch
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    if "model" not in _langid:
        _langid["model"] = load_on_gpu(EncDecSpeakerLabelModel, LANGID_MODEL)
    model = _langid["model"]
    labels = [str(x).split(":")[0].strip() for x in model.cfg.train_ds.labels]
    result = {}
    for w in wavs:
        check_cancelled()
        audio, sr = sf.read(str(w), dtype="float32")
        total = None
        for a, b in speech_chunks(diar[w], len(audio) / sr):
            piece = audio[int(a * sr) : int(b * sr)]
            if len(piece) < sr // 2:
                continue
            _, logits = model.infer_segment(piece)
            p = torch.softmax(logits[0].float(), dim=0)
            total = p if total is None else total + p
        if total is None:
            result[w] = "es"  # nothing to hear: there will be nothing to transcribe either
            print(f"[language] {w.stem}: no speech to tell, es")
            continue
        total = total / total.sum()
        scores = {}
        for p, c in zip(total.tolist(), labels, strict=True):
            scores[LANGID_FOLD.get(c, c)] = scores.get(LANGID_FOLD.get(c, c), 0.0) + p
        ranked = sorted(((p, c) for c, p in scores.items()), reverse=True)
        ok = [(p, c) for p, c in ranked if allowed.get(w) is None or c in allowed[w]]
        p, code = ok[0] if ok else (0.0, "es")
        heard = f"; heard {ranked[0][1]} ({ranked[0][0]:.2f})" if ranked[0][1] != code else ""
        print(f"[language] {w.stem}: {code} ({p:.2f}){heard}")
        result[w] = code
    return result


# --- jobs ------------------------------------------------------------------------------------


def _duration(wav):
    import soundfile as sf

    return sf.info(str(wav)).duration


def _single_speaker(duration):
    return [{"start": 0.0, "end": duration, "speaker": "speaker_0"}]


def process_batch(items, tmp):
    """Transcribe a batch, one stage after another for all its audios (each model is loaded
    once). `items`: [{"audio", "profile": meeting|note, "asr": dicow|canary, "language",
    "prints", "ephemeral"}].

    Returns a parallel list: {"audio", "asr", "profile", "language", "duration", "segments",
    "words", "turns", "prints"} or {"audio", "error": reason} for audio that could not be read.
    """
    results, wavs = [None] * len(items), {}
    for i, it in enumerate(items):
        check_cancelled()
        source = Path(it["audio"])
        try:
            # The WAV name is what shows up in the progress and in the service log: an
            # ephemeral job leaves not even the file name there.
            name = "audio" if it.get("ephemeral") else source.stem
            wavs[i] = to_wav(source, Path(tmp) / f"{i:03d}" / f"{name}.wav")
        except CoreError as e:
            results[i] = {"audio": it["audio"], "error": str(e)}
    if not wavs:
        return results

    notes = [i for i in wavs if items[i]["profile"] == "note"]
    meetings = [i for i in wavs if i not in notes]
    if meetings or not has_resident("canary"):
        release_models()
        check_gpu(12 if meetings else 6)  # 6 GB for Canary alone: an estimate, not measured

    language = {wavs[i]: items[i].get("language") or "auto" for i in wavs}
    diar = {wavs[i]: _single_speaker(_duration(wavs[i])) for i in notes}
    if meetings:
        diar.update(diarize([wavs[i] for i in meetings]))
    if unknown := [w for w, lang in language.items() if lang == "auto"]:
        # Canary only knows its 25 languages; DiCoW (Whisper) knows the identifier's.
        allowed = {
            wavs[i]: None if i in meetings and items[i]["asr"] == "dicow" else CANARY_LANGUAGES
            for i in wavs
        }
        language.update(detect_languages(unknown, diar, allowed))
    with_print = [wavs[i] for i in wavs if items[i].get("prints") and diar[wavs[i]]]
    prints = voice_prints(with_print, diar) if with_print else {}

    # With nobody speaking there is nothing to transcribe (and DiCoW rejects zero speakers).
    for_dicow = [wavs[i] for i in meetings if items[i]["asr"] == "dicow" and diar[wavs[i]]]
    for_canary = [wavs[i] for i in wavs if wavs[i] not in for_dicow and diar[wavs[i]]]
    words, turns = {}, {}
    if for_canary:
        words = transcribe_canary(for_canary, diar, language, undiarized={wavs[i] for i in notes})
        turns = {w: turns_of(words[w], diar[w]) for w in for_canary}
    if for_dicow:
        check_cancelled()
        release_models()  # DiCoW runs in another process and needs the VRAM
        turns.update(transcribe_dicow(for_dicow, diar, language, tmp))

    for i, w in wavs.items():
        results[i] = {
            "audio": items[i]["audio"],
            "asr": "dicow" if w in for_dicow else "canary",
            "profile": items[i]["profile"],
            "language": language[w],
            "duration": round(_duration(w), 1),
            "segments": diar[w] if i in meetings else [],
            "words": words.get(w, []),
            "turns": turns.get(w, []),
            "prints": prints.get(w, {}),
        }
    return results


def prints_of_audio(audio, segments, speakers, tmp):
    """Prints of some speakers of an already diarized audio (to name them later), or of a
    single-voice audio if `segments` is None. Returns {speaker: {"emb", "sec"}}."""
    source = Path(audio)
    wav = to_wav(source, Path(tmp) / "audio.wav")
    if not has_resident("prints"):
        release_models()
        check_gpu(2)
    segments = segments or _single_speaker(_duration(wav))
    return voice_prints([wav], {wav: segments}, speakers)[wav]
