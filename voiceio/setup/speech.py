"""Speech model choice, download, and the live mic/transcription test."""
from __future__ import annotations

import re

import contextlib
import sys
import time
from typing import TYPE_CHECKING

from voiceio.setup.hotkey import _test_hotkey
from voiceio.setup.languages import WHISPER_LANGUAGES
from voiceio.setup.ui import Spinner, _ask_choice
from voiceio.ui import BOLD, CYAN, DIM, GREEN, RESET, YELLOW

if TYPE_CHECKING:
    from voiceio.config import Config, ModelConfig
    from voiceio.core.decoders.base import Decoder
    from voiceio.core.engine import Engine

MODELS = [
    ("tiny", "75 MB", "Whisper, for old computers: many mistakes"),
    ("base", "150 MB", "Whisper, light: weak on names and technical terms"),
    ("small", "500 MB", "Whisper, good on most computers (recommended)"),
    ("distil-large-v3", "1.5 GB", "Whisper, more accurate, for a fast computer; English only"),
    ("large-v3-turbo", "1.6 GB", "Whisper, the most accurate, for a computer with a graphics card"),
]

# Offered (and preselected) only where it can run with vocabulary biasing: with
# a sherpa-onnx that has the NeMo TDT beam-search fix. v2 is English only.
PARAKEET_CHOICE = ("parakeet-tdt-0.6b-v2", "660 MB",
                   "Fastest, best on names; English only (recommended)")
PARAKEET_ULTRA_CHOICE = ("parakeet-tdt-0.6b-ultra", "670 MB",
                         "Fastest, best on names; 25 European languages (recommended)")
PARAKEET_V3_CHOICE = ("parakeet-tdt-0.6b-v3", "670 MB",
                      "Fastest, best on names; 25 European languages (recommended)")
# The same model where the wizard can install that sherpa-onnx first
# (`voiceio models sherpa`'s installer). ~16 MB: sherpa-onnx + sherpa-onnx-core
# wheels for Linux x86_64 (2.0.3 on PyPI).
PARAKEET_INSTALL_CHOICE = (PARAKEET_CHOICE[0], PARAKEET_CHOICE[1],
                           "Fastest, best on names; English only "
                           "(recommended, installs sherpa-onnx ~16 MB)")
COHERE_CHOICE = ("cohere-transcribe-2.0-nano", "900 MB",
                 "Can leave out ums and slips by itself, good on names; 14 languages (recommended)")


def model_choices(language: str = "en", *, offer_install: bool = False,
                  ) -> list[tuple[str, str, str]]:
    """The wizard's model menu, the default decoder first when it's Parakeet.

    `offer_install`: for English without a usable sherpa-onnx, still put
    Parakeet first, labelled as installing sherpa-onnx, where that install can
    work (see `fetch.can_install_sherpa`). Only an interactive wizard asks for
    it; the non-interactive setup never installs packages by itself.
    """
    from voiceio.core.decoders.catalog import COHERE_LANGUAGES, COHERE_NANO, default_model, understands
    from voiceio.core.decoders.cohere import features as cohere_features
    whispers = [m for m in MODELS if understands(m[0], language)]
    default = default_model(language)
    parakeets = _parakeet_choices(language)
    cohere = [COHERE_CHOICE] if cohere_features().usable and (
        not language or language == "auto" or language in COHERE_LANGUAGES) else []
    if default == COHERE_NANO:
        first = [COHERE_CHOICE, *parakeets]
    elif parakeets:
        first = [parakeets[0], *cohere, *parakeets[1:]]
    elif offer_install and language == "en" and _can_offer_sherpa_install():
        first = [PARAKEET_INSTALL_CHOICE, *cohere]
    elif cohere:
        return cohere + whispers
    else:
        return whispers
    return first[:1] + [
        (n, size, desc.replace(" (recommended)", "")) for n, size, desc in first[1:] + whispers]


def _parakeet_choices(language: str) -> list[tuple[str, str, str]]:
    """The Parakeets for `language` where they can run, the default one first.
    A model the user picked stays on the menu, so a rerun keeps it."""
    from voiceio.core.decoders.catalog import PARAKEET, PARAKEET_V3_LANGUAGES, parakeet_for
    from voiceio.core.decoders.sherpa import features
    if language not in PARAKEET_V3_LANGUAGES or not features().length_reward:
        return []
    first = parakeet_for(language)
    if first == PARAKEET:
        return [PARAKEET_CHOICE]
    if first == PARAKEET_ULTRA_CHOICE[0]:
        return [PARAKEET_ULTRA_CHOICE, (*PARAKEET_V3_CHOICE[:2], "What Ultra was made from")]
    return [PARAKEET_V3_CHOICE,
            (*PARAKEET_ULTRA_CHOICE[:2], "Fewer mistakes than v3 in most languages")]


def _can_offer_sherpa_install() -> bool:
    """No sherpa-onnx at all, and an environment the installer can write to.
    An older sherpa-onnx already imported here can't be swapped for the new
    one inside this process: `voiceio models sherpa` upgrades that."""
    from voiceio.core.decoders.fetch import can_install_sherpa
    from voiceio.core.decoders.sherpa import features
    return not features().installed and can_install_sherpa()


def default_choice(choices: list[tuple[str, str, str]]) -> int:
    from voiceio.setup.ui import _index_of
    first = (COHERE_CHOICE, PARAKEET_CHOICE, PARAKEET_ULTRA_CHOICE, PARAKEET_V3_CHOICE)
    return 0 if choices[0][0] in [c[0] for c in first] else _index_of(choices, "small", 2)


# The menu's last line: any other model, by its name.
OTHER_MODEL = ("other", "", "type a name, a folder or a Hugging Face id")


def model_problem(name: str, language: str) -> str:
    """Why dictation can't use a model that isn't on the menu, or "". Tells a
    typo from a real model without loading or downloading anything."""
    from pathlib import Path

    from voiceio.core.decoders import check_runtime
    from voiceio.core.decoders.base import DecodeError
    from voiceio.core.decoders.catalog import info, language_problem, runtime_of
    from voiceio.core.decoders.cohere import features as cohere_features
    from voiceio.core.decoders.fetch import models_dir
    if not name.strip():
        return "the name is empty"
    runtime = runtime_of(name)
    kind, colon, rest = name.partition(":")
    if kind == "whispercpp" and colon and not re.match(r"https?://[^/\s]", rest):
        return "a whisper.cpp server is written whispercpp:http://127.0.0.1:8080"
    where = rest if colon and kind in ("sherpa", "cohere") else name
    try:
        path = Path(where).expanduser()
    except RuntimeError:        # "~nosuchuser/model"
        return f"there is no folder {where}"
    if kind == "sherpa" and colon:
        if not (models_dir() / path).is_dir():
            return f"there is no folder {models_dir() / path}"
    elif where.startswith(("/", "~", ".")) and not path.is_dir():
        return f"there is no folder {where}"
    if runtime == "faster-whisper" and info(name) is None and "/" not in name and not path.is_dir():
        try:
            from faster_whisper import available_models
            known = name in available_models()
        except ImportError:
            known = False
        if not known:
            return f"voiceio doesn't know a model called '{name}'"
    if runtime == "cohere" and not cohere_features().usable:
        return "it needs the Cohere extra first: pip install 'python-voiceio[cohere]'"
    try:
        check_runtime(name)
    except DecodeError as e:
        return str(e)
    return language_problem(name, language)


def _install_sherpa() -> bool:
    """Install sherpa-onnx for Parakeet, with a spinner; True once Parakeet is
    the default here. On any failure: one line, False (caller falls back)."""
    from voiceio.core.decoders import fetch
    from voiceio.core.decoders.catalog import default_model
    with Spinner(f"Installing {fetch.SHERPA_REQUIREMENT}...") as sp:
        try:
            fetch.install_sherpa(quiet=True)
        except OSError as e:
            sp.warn(f"Couldn't install sherpa-onnx ({e}); using Whisper small instead.")
            return False
        if default_model("en") != PARAKEET_CHOICE[0]:
            sp.warn("sherpa-onnx installed but can't load here; using Whisper small instead.")
            return False
        sp.ok("sherpa-onnx installed")
    return True


# The language menu: English, the most used Whisper languages by name, then
# "type any code" and auto-detect. Every Whisper language is reachable through
# OTHER_LANGUAGE (voiceio/setup/languages.py).
_MENU_CODES = ("en", "zh", "nl", "fr", "de", "it", "ja", "ko", "pl", "pt",
               "ru", "es", "tr", "uk")
OTHER_LANGUAGE = ("other", "type a language code")
AUTO_LANGUAGE = ("auto", "Auto-detect (slower)")
LANGUAGES = [(c, WHISPER_LANGUAGES[c]) for c in _MENU_CODES] + [OTHER_LANGUAGE, AUTO_LANGUAGE]


def language_menu(current: str = "") -> list[tuple[str, str]]:
    """LANGUAGES, plus `current` (a configured language not in the menu, such
    as "sv") just above "Other", so a re-run keeps it as the default."""
    if current in WHISPER_LANGUAGES and current not in _MENU_CODES:
        i = LANGUAGES.index(OTHER_LANGUAGE)
        return LANGUAGES[:i] + [(current, WHISPER_LANGUAGES[current])] + LANGUAGES[i:]
    return list(LANGUAGES)


# The one speech model this process holds: the settings asked for, the ones it
# was built with (the CPU, when a GPU that was asked for can't run), and the
# decoder. The microphone test and the selftest at the end of setup share it.
_loaded: tuple[ModelConfig, ModelConfig, Decoder] | None = None


def _model_config(name: str | None, language: str | None) -> ModelConfig:
    """The user's own [model] settings (device, compute_type, ...), with the
    wizard's in-progress answers, which the config file does not have yet."""
    import dataclasses

    from voiceio.config import ModelConfig, load
    try:
        cfg = load().model
    except Exception:  # a broken config.toml: setup is about to rewrite it
        cfg = ModelConfig()
    return dataclasses.replace(cfg, name=name or cfg.name, language=language or cfg.language,
                               decode_lanes=1)


def _loaded_for(cfg: ModelConfig, *, or_asked: bool = False) -> Decoder | None:
    """The model in memory, if it runs with the settings in `cfg`; `or_asked`:
    also if `cfg` was asked for and this is what could run instead."""
    import dataclasses

    from voiceio.core.decoders.catalog import is_sherpa_cohere, runtime_of
    if _loaded is None:
        return None
    asked, built, decoder = _loaded
    have = [asked, built] if or_asked else [built]
    if runtime_of(cfg.name) == "sherpa-onnx" and not is_sherpa_cohere(cfg.name):
        have = [dataclasses.replace(c, language=cfg.language) for c in have]   # Parakeet isn't told it
    return decoder if cfg in have else None


def _build(cfg: ModelConfig) -> Decoder:
    """build_decoder, out of reach of Ctrl-C: that ends the microphone test,
    and the terminal sends it to Whisper's process as well. A process inherits
    the signals blocked in the thread that starts it."""
    import signal
    import threading

    from voiceio.core.decoders import build_decoder
    done: list = []

    def run() -> None:
        if hasattr(signal, "pthread_sigmask"):
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            done.append((build_decoder(cfg), None))
        except Exception as e:  # noqa: BLE001 — raised again below
            done.append((None, e))
    t = threading.Thread(target=run, daemon=True, name="setup-model")
    t.start()
    t.join()
    decoder, error = done[0]
    if error is not None:
        raise error
    return decoder


def _get_or_load_model(name: str | None = None, language: str | None = None) -> Decoder:
    """The decoder the daemon would run for model `name` (default: the
    configured one), loaded at most once. `language`: see _model_config."""
    global _loaded
    import dataclasses

    from voiceio.core.decoders.catalog import runtime_of
    cfg = asked = _model_config(name, language)
    if (decoder := _loaded_for(cfg, or_asked=True)) is not None:
        return decoder
    release_cached_model()   # one model in memory at a time
    try:
        decoder = _build(cfg)
    except Exception:
        # Settings this machine can't run now (a GPU that is full or gone) must
        # not end setup before the config is written: the selftest reports them.
        plain = dataclasses.replace(cfg, device="cpu", compute_type="int8")
        if (runtime_of(cfg.name) != "faster-whisper"
                or cfg in (plain, dataclasses.replace(plain, device="auto"))):
            raise
        cfg, decoder = plain, _build(plain)
    _loaded = asked, cfg, decoder
    return decoder


def release_cached_model() -> None:
    """Free the model before something else loads one: the daemon's start would
    otherwise hold two copies at once."""
    global _loaded
    loaded, _loaded = _loaded, None
    if loaded is not None:
        try:
            loaded[-1].close()
        except Exception:  # noqa: BLE001
            pass
        from voiceio import memory
        memory.give_back()   # Parakeet left 500 MB of freed pages in this process


def selftest_engine(cfg: Config) -> Engine:
    """The selftest's Engine on the model setup already loaded, if that is the
    one `cfg` asks for; else on a new one."""
    from voiceio.core.engine import Engine
    decoder = _loaded_for(cfg.model)
    if decoder is None:
        release_cached_model()
    return Engine.from_config(cfg, decoder=decoder, lanes=1, prefix=False)


def _fetch_model(name: str) -> bool:
    """Put the model's files on disk, without loading them. True at once when
    they are complete, and for a runtime that fetches them as it loads."""
    from voiceio import selftest
    from voiceio.core.decoders import check_runtime
    from voiceio.core.decoders.catalog import runtime_of
    if runtime_of(name) == "cohere" or selftest.model_downloaded(name):
        return True
    print(f"  {DIM}This only happens once. The model is cached locally.{RESET}")
    with Spinner(f"Downloading the speech model ({name})...") as sp:
        def progress(done: int, total: int) -> None:
            if total > 0:
                sp.set_message(f"Downloading the speech model: {done // 10**6} of {total // 10**6} MB "
                               f"({min(100, 100 * done // total)}%)")
        try:
            check_runtime(name)   # no download it couldn't use
            selftest._download(name, progress)
        except Exception as e:  # noqa: BLE001
            sp.fail("The speech model didn't download. Check your internet connection, then run "
                    f"`voiceio setup` again. (Details: {e})")
            return False
        sp.ok(f"Model '{name}' downloaded")
    return True


def _load_model(name: str, language: str | None = None) -> bool:
    """Load the model, with a spinner; at once when it is in memory."""
    from voiceio import selftest
    if _loaded_for(_model_config(name, language), or_asked=True) is not None:
        return True
    verb = "Loading" if selftest.model_downloaded(name) else "Downloading"
    with Spinner(f"{verb} model '{name}'...") as sp:
        try:
            with selftest.quiet_hub():
                _get_or_load_model(name, language)
        except Exception as e:  # noqa: BLE001
            sp.fail(f"Could not load model '{name}': {selftest._short(e)}\n"
                    f"    Fix: {selftest._fix_for(e, name)}")
            return False
        sp.ok(f"Model '{name}' ready!")
    return True


def _download_model(name: str, language: str | None = None) -> bool:
    """Get model `name` ready to use, downloaded first if needed."""
    return _fetch_model(name) and _load_model(name, language)


# The mic test's timing. Silence ends the test only once something has been
# heard: an audio path with seconds of latency (remote desktop, IP-KVM,
# Bluetooth) delivers nothing but silence at first, and stopping then said
# "no speech" before the user's voice had even arrived.
_STOP_SILENCE_SECS = 1.5    # after speech: this much quiet ends the test
_WAIT_FOR_SPEECH_SECS = 12  # before speech: give up after this long
_MAX_SPEECH_SECS = 10       # after speech starts: record at most this long
# Voice first arriving later than this after "Speak now!" may be a delayed
# audio path rather than a slow start: suggest audio.input_latency_ms.
_LATE_VOICE_SECS = 1.8
# Typical time to start talking after the prompt; not part of the latency.
_REACTION_SECS = 0.6


def _test_should_stop(elapsed: float, heard_at: float | None, silent_secs: float) -> bool:
    """Whether the mic test is done, `elapsed` seconds in. `heard_at` is when
    speech was first heard (None: not yet); `silent_secs` is the quiet since."""
    if heard_at is None:
        return elapsed >= _WAIT_FOR_SPEECH_SECS
    return (silent_secs >= _STOP_SILENCE_SECS
            or elapsed - heard_at >= _MAX_SPEECH_SECS)


@contextlib.contextmanager
def _ctrl_c_ends_listening():
    """Ctrl-C ends the microphone test but never cuts a decode short; the
    event says it was pressed. A second one does what Ctrl-C always does."""
    import signal
    import threading
    pressed = threading.Event()

    def on_sigint(*_):
        pressed.set()
        signal.signal(signal.SIGINT, before)
    if threading.current_thread() is not threading.main_thread():
        yield pressed   # Python hands Ctrl-C to the main thread only
        return
    before = signal.getsignal(signal.SIGINT) or signal.default_int_handler
    signal.signal(signal.SIGINT, on_sigint)
    try:
        yield pressed
    finally:
        signal.signal(signal.SIGINT, before)


def _mic_device(device: str | None) -> str | None:
    """sounddevice's `device` for the mic test: `[audio] device` as the daemon
    uses it (voiceio/recorder.py), None for PortAudio's default input."""
    if device is None:
        try:
            from voiceio.config import load
            device = load().audio.device
        except Exception:  # a broken config.toml: setup is about to rewrite it
            device = "default"
    return None if device in ("", "default") else device


def _mic_open_failed(error: Exception, device: str | None) -> None:
    which = "the default microphone" if device is None else f"the microphone '{device}'"
    print(f"\n  {YELLOW}⚠{RESET}  Couldn't open {which}: {error}")
    print(f"  {DIM}It may be busy, missing, or unable to record at 16 kHz. To fix it:{RESET}")
    print(f"  {DIM}  - run: voiceio doctor{RESET}")
    print(f"  {DIM}  - with PipeWire, install its ALSA and PulseAudio bridges "
          f"(Arch: sudo pacman -S pipewire-alsa pipewire-pulse){RESET}")
    print(f"  {DIM}  - pick another input: voiceio config set audio.device \"<device name>\"{RESET}")


def _streaming_test(model=None, language: str | None = None, device: str | None = None) -> str:
    """Record audio and stream transcription results in real-time. Returns
    transcribed text; "" also when the microphone can't be opened or the model
    fails. `device`: an `[audio] device` value, None to read it from the config."""
    from voiceio import selftest
    with _ctrl_c_ends_listening() as ctrl_c:
        try:
            return _listen(ctrl_c, model, language, device)
        except _DecodeFailed as e:
            print(f"{RESET}\n  {YELLOW}⚠{RESET}  The speech model stopped working during the test: "
                  f"{selftest._short(e)}")
            print(f"  {DIM}To check it, run: voiceio doctor{RESET}")
            return ""


class _DecodeFailed(Exception):
    pass


def _listen(ctrl_c, model, language: str | None, device: str | None) -> str:
    import numpy as np

    from voiceio.portaudio_mac import load_sounddevice
    from voiceio.postprocess import cleanup

    sd = load_sounddevice()
    sample_rate = 16000
    chunk_secs = 0.5
    chunk_size = int(sample_rate * chunk_secs)
    silence_threshold = 0.01

    if model is None:
        with Spinner("Loading model...") as sp:
            model = _get_or_load_model()
            sp.ok("Model loaded")

    if language is None:
        from voiceio.config import load
        cfg = load()
        language = cfg.model.language

    lang_str = language if language != "auto" else "en"

    def transcribe(audio) -> str:
        try:
            text = model.decode(audio, final=True).text
        except Exception as e:  # noqa: BLE001 - whatever it is, setup goes on
            raise _DecodeFailed(str(e) or type(e).__name__) from e
        return cleanup(text, lang_str)   # capitalization, punctuation spacing

    audio_chunks: list[np.ndarray] = []
    silent_time = 0.0       # seconds of audio below the threshold, in a row
    heard_sound = False     # a chunk above the threshold arrived
    samples_seen = 0
    onset: float | None = None  # where in the audio the first sound starts, seconds
    heard_at: float | None = None
    last_text = ""
    last_text_len = 0  # characters printed on screen
    recording = True

    def callback(indata, frames, time_info, status):
        nonlocal silent_time, heard_sound, samples_seen, onset
        if not recording or ctrl_c.is_set():   # a decode may still be running
            return
        audio_chunks.append(indata.copy())
        rms = np.sqrt(np.mean(indata ** 2))
        if rms < silence_threshold:
            silent_time += frames / sample_rate
        else:
            silent_time = 0.0
            heard_sound = True
            if onset is None:
                onset = (samples_seen + _first_loud_sample(
                    indata, silence_threshold, sample_rate)) / sample_rate
        samples_seen += frames

    device = _mic_device(device)
    # A busy or missing device, no default input, or 16 kHz on raw ALSA with
    # no sound server: PortAudioError; a device name with no match: ValueError.
    open_errors = (getattr(sd, "PortAudioError", OSError), ValueError, OSError)
    stream = None
    try:
        stream = sd.InputStream(
            samplerate=sample_rate, channels=1, dtype="float32",
            blocksize=chunk_size, callback=callback, device=device,
        )
        stream.start()
    except open_errors as e:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        _mic_open_failed(e, device)
        return ""

    print(f"\n  {YELLOW}Speak now!{RESET} (stops {_STOP_SILENCE_SECS:g}s after you finish, "
          f"waits up to {_WAIT_FOR_SPEECH_SECS}s for your voice)")
    print(f"  {DIM}{'─' * 40}{RESET}")
    sys.stdout.write(f"  {BOLD}")
    sys.stdout.flush()
    start_time = time.time()
    elapsed = 0.0

    try:
        while recording:
            time.sleep(0.8)
            elapsed = time.time() - start_time
            if ctrl_c.is_set():
                break

            if heard_at is None and heard_sound:
                heard_at = elapsed
            if _test_should_stop(elapsed, heard_at, silent_time):
                recording = False
                break

            if not audio_chunks:
                continue

            audio = np.concatenate(audio_chunks, axis=0).flatten()
            if len(audio) < sample_rate * 0.5:
                continue

            # Transcribe everything so far
            text = transcribe(audio)

            if text and text != last_text:
                # New words are speech too, even from a mic too quiet to
                # cross the threshold: for that mic they are the only sign
                # of speech, so they also hold off the silence stop.
                if heard_at is None:
                    heard_at = time.time() - start_time
                if not heard_sound:
                    silent_time = 0.0
                # Clear previous text and rewrite
                if last_text_len > 0:
                    sys.stdout.write("\b" * last_text_len + " " * last_text_len + "\b" * last_text_len)
                sys.stdout.write(text)
                sys.stdout.flush()
                last_text_len = len(text)
                last_text = text
    finally:
        recording = False
        stream.stop()
        stream.close()

    if audio_chunks:
        audio = np.concatenate(audio_chunks, axis=0).flatten()
        if len(audio) >= sample_rate * 0.3:
            final_text = transcribe(audio)
            if final_text and final_text != last_text:
                if last_text_len > 0:
                    sys.stdout.write("\b" * last_text_len + " " * last_text_len + "\b" * last_text_len)
                sys.stdout.write(final_text)
                last_text = final_text

    sys.stdout.write(f"{RESET}\n")
    print(f"  {DIM}{'─' * 40}{RESET}")

    if last_text:
        print(f"  {GREEN}✓{RESET} Transcribed successfully!")
    else:
        print(f"  {YELLOW}⚠{RESET}  {_no_speech_message(elapsed, bool(audio_chunks), heard_sound)}")
    hint = _latency_hint(onset)
    if hint:
        print(f"  {DIM}{hint}{RESET}")

    return last_text


def _first_loud_sample(block, threshold: float, sample_rate: int) -> int:
    """Offset of the first 20 ms frame of `block` at or above `threshold` RMS
    (the block as a whole is above it)."""
    import numpy as np
    flat = block.reshape(-1)
    step = max(1, sample_rate // 50)
    for start in range(0, len(flat), step):
        frame = flat[start:start + step]
        if np.sqrt(np.mean(frame ** 2)) >= threshold:
            return start
    return 0


def _latency_hint(onset: float | None) -> str | None:
    """One line suggesting audio.input_latency_ms when the voice arrived late.
    `onset` is where the first sound is in the test's audio (None: none).
    A typical reaction time is taken off; the rest may still include a slow
    start, so it is worded as a suggestion, never set automatically."""
    from voiceio.config import MAX_INPUT_LATENCY_MS
    if onset is None or onset <= _LATE_VOICE_SECS:
        return None
    ms = min(max(int(round((onset - _REACTION_SECS) * 10)) * 100, 100), MAX_INPUT_LATENCY_MS)
    return (f"Your voice arrived {onset:.1f}s after the test began. If your audio goes "
            "through a remote desktop, KVM or Bluetooth link, keep your last words "
            f"with: voiceio config set audio.input_latency_ms {ms}")


def _no_speech_message(elapsed: float, got_audio: bool, heard_sound: bool) -> str:
    if not got_audio:
        return (f"The microphone delivered no audio in {elapsed:.0f}s. "
                "Check the input device in your sound settings.")
    if heard_sound:
        return ("Heard sound, but no words were recognized. "
                "Speak closer to the microphone or raise its input level.")
    return (f"No speech arrived within {elapsed:.0f}s. Check your microphone. "
            "If your audio goes through a remote desktop, IP-KVM or Bluetooth "
            "link with a delay, keep talking until your words appear.")


def run_test() -> None:
    """Standalone test command: voiceio-test."""
    print(f"{CYAN}{BOLD}voiceio doctor --live{RESET}\n")

    options = [
        ("Mic + streaming transcription", "Test your microphone and see real-time transcription"),
        ("Hotkey test", "Verify your keyboard shortcut works"),
        ("Full test", "Both of the above"),
    ]

    idx = _ask_choice(options, default=0)

    if idx in (0, 2):
        print(f"\n{BOLD}Mic test{RESET}")
        print(f"{DIM}{'─' * 40}{RESET}")
        _streaming_test()

    if idx in (1, 2):
        print(f"\n{BOLD}Hotkey test{RESET}")
        print(f"{DIM}{'─' * 40}{RESET}")
        from voiceio.config import load
        cfg = load()
        ok = _test_hotkey(cfg.hotkey.key, cfg.hotkey.backend)
        if not ok:
            print(f"\n  {YELLOW}Troubleshooting:{RESET}")
            print(f"  {DIM}• On Wayland/GNOME: run {BOLD}voiceio setup{RESET}")
            print(f"  {DIM}• Or add shortcut manually: Settings → Keyboard → Custom Shortcuts{RESET}")
            print(f"  {DIM}  Command: voiceio toggle{RESET}")

    print()
