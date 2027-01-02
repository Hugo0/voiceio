"""Configuration schema, loading, and v1 migration."""
from __future__ import annotations

import dataclasses
import logging
import os
import stat
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from voiceio import runtime_dir

log = logging.getLogger(__name__)

PYPI_NAME = "python-voiceio"
REPO_URL = "https://github.com/Hugo0/voiceio"

if sys.platform == "win32":
    _APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "voiceio"
    CONFIG_DIR = _APP_DIR / "config"
    LOG_DIR = _APP_DIR / "logs"
    MODELS_DIR = _APP_DIR / "models"
else:
    def _xdg(var: str, default: str) -> Path:
        # XDG spec: ignore unset, empty, or relative values.
        val = os.environ.get(var, "")
        return Path(val) if os.path.isabs(val) else Path.home() / default

    CONFIG_DIR = _xdg("XDG_CONFIG_HOME", ".config") / "voiceio"
    LOG_DIR = _xdg("XDG_STATE_HOME", ".local/state") / "voiceio"
    # Models voiceio downloads itself (sherpa-onnx); Whisper uses the HF cache.
    MODELS_DIR = _xdg("XDG_CACHE_HOME", ".cache") / "voiceio" / "models"

CONFIG_PATH = CONFIG_DIR / "config.toml"
CORRECTIONS_PATH = CONFIG_DIR / "corrections.json"
FLAGGED_PATH = CONFIG_DIR / "flagged.txt"
HISTORY_PATH = LOG_DIR / "history.jsonl"
RECORDINGS_DIR = LOG_DIR / "recordings"
LOG_PATH = LOG_DIR / "voiceio.log"
PID_PATH = LOG_DIR / "voiceio.pid"
# The daemon's state (idle/recording/finalizing), so `voiceio service
# restart` can wait for a dictation to finish instead of killing it.
STATE_PATH = runtime_dir.find() / "voiceio.state"
# STATE_PATH while the daemon shuts down: a daemon that starts meanwhile
# waits for the PID lock instead of quitting as "already running".
STATE_STOPPING = "stopping"
# Intermediate pipeline data kept for debugging/profiling and future training:
# per-pass streaming decode traces and postcorrect before/after pairs. These
# live in their own JSONL files (not the rotating log) so they survive.
TRACES_PATH = LOG_DIR / "streaming_trace.jsonl"
POSTCORRECT_PAIRS_PATH = LOG_DIR / "postcorrect_pairs.jsonl"
# State of pre-1.0 cloud rule mining, removed at daemon start. The first one
# archived a snippet of dictated text every time a correction fired.
LEGACY_STATE_FILES = (
    LOG_DIR / "corrections_audit.jsonl",
    LOG_DIR / "metrics.jsonl",
    CONFIG_DIR / "audit_state.json",
    CONFIG_DIR / "autocorrect_state.json",
)
# Explicit, per-user record that cloud LLM calls (text, never audio) are allowed.
CONSENT_PATH = CONFIG_DIR / "consent.json"


@dataclass
class HotkeyConfig:
    key: str = "ctrl+alt+v"
    backend: str = "auto"
    # "toggle": press to start, press again to stop. "hold": push-to-talk,
    # recording stops when the key comes up. "auto": a tap shorter than
    # hold_ms toggles, holding longer is push-to-talk. Releases need evdev or
    # pynput (a DE shortcut only fires on key down, so it always toggles).
    mode: str = "auto"
    hold_ms: int = 1000
    # Keep recording this long after the release, so the last word isn't cut.
    release_tail_ms: int = 250
    # A key that abandons the dictation (e.g. "escape"), evdev/pynput only.
    # Not grabbed: the focused app gets the key too. Empty: `voiceio cancel`.
    cancel_key: str = ""


@dataclass
class ModelConfig:
    # "auto" (or unset) is the default decoder for the language
    # (catalog.default_model), chosen on construction and by choose(). Set it and that choice always wins — a `voiceio learn`
    # fine-tune too.
    name: str = "auto"
    language: str = "en"
    device: str = "auto"
    compute_type: str = "int8"
    # CTranslate2 threads per decode. 0 = auto (see auto_cpu_threads);
    # the library default is a fixed 4, leaving most of a modern CPU idle.
    cpu_threads: int = 0
    # 2 = a second model process for interim previews, so pressing stop never
    # waits behind one (~+300 MB RAM for "small"). 1 = a single process.
    decode_lanes: int = 2
    # sherpa-onnx models only: "modified_beam_search" (the default where the
    # installed sherpa-onnx has the NeMo TDT fix; required for hotwords) or
    # "greedy_search".
    decoding: str = ""
    vocabulary_file: str = ""  # path to vocabulary.txt
    # Bias each dictation toward rare names on screen: the focused window's
    # title and the selected text (voiceio/context_terms.py). Read locally
    # when recording starts; never stored or sent anywhere.
    screen_vocabulary: bool = True
    # Beam width of the passes whose text you keep (freezes and the final
    # tail); interim previews are always greedy. 1 is greedy: faster stop.
    beam_size: int = 5
    # Other languages you dictate in: a correction rule that would rewrite a
    # real word in one of these is flagged (e.g. ["es"] protects "harina").
    protect_languages: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.automatic = self.name.strip() in ("", "auto")      # not a setting
        self.choose()

    def choose(self, name: str = "", language: str = "") -> None:
        """Another model or language than the config's (command line, server).
        An automatic model is chosen for the language it will hear."""
        self.language = language or self.language
        if name:
            self.name, self.automatic = name, name == "auto"
        if self.automatic:
            from voiceio.core.decoders.catalog import default_model
            self.name = default_model(self.language)


# The decoder contract and the VAD are 16 kHz mono (recorder.CAPTURE_RATE).
CAPTURE_SAMPLE_RATE = 16000
DEFAULT_MAX_RECORDING_SECS = 30 * 60


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    device: str = "default"
    prebuffer_secs: float = 1.0
    silence_threshold: float = 0.01
    silence_duration: float = 0.6
    auto_stop_silence_secs: float = 5.0
    # Safety net for a muted mic: with no signal at all for this long from the
    # start (room noise is signal), stop and notify. The 5s auto-stop above
    # only fires once speech has been heard, so it can't catch a dead mic. For
    # a forgotten hotkey in a room that isn't silent, a streaming dictation
    # also stops after 2 minutes (or this long, if longer) without one word.
    # 0 disables both.
    auto_stop_no_speech_secs: float = 20.0
    vad_backend: str = "silero"  # "silero" | "rms"
    vad_threshold: float = 0.5  # Silero speech probability threshold
    # Quiet the desktop while recording (voiceio/quiet_audio.py). Pause MPRIS
    # players; only the ones that were playing resume afterwards.
    pause_media: bool = False
    # Lower the default output to this fraction of its level (1.0 = off).
    duck_volume: float = 1.0
    # Mic + chime streams while idle (voiceio/idle_audio.py). "always": open
    # for the daemon's lifetime (1s pre-buffer, keeps the audio device awake);
    # "auto": open on mains power, on battery closed warm_minutes after the
    # last dictation; "never": closed between dictations, opened on the hotkey.
    keep_warm: str = "auto"
    warm_minutes: float = 5.0
    # Follow your recordings with the default mic's input volume
    # (voiceio/mic_gain.py): down a fifth after one that clipped, up a fifth
    # after three that were very quiet, never back to a level that clipped.
    # Each microphone keeps its own level.
    auto_gain: bool = True
    # How late your audio reaches voiceio (Bluetooth headsets ~200-500 ms,
    # remote desktops and KVMs up to seconds). Stopping keeps recording this
    # much longer, so words still on their way aren't cut off. 0..5000.
    input_latency_ms: int = 0
    # A recording that reaches this length stops and is transcribed like any
    # other, with a notification: a hotkey left on in steady room noise (which
    # never lets the auto-stops above fire) would otherwise grow memory and
    # the crash spool for as long as the daemon runs. 0 = no limit.
    max_recording_secs: float = DEFAULT_MAX_RECORDING_SECS

    def __post_init__(self):
        if self.sample_rate != CAPTURE_SAMPLE_RATE:
            log.warning("audio.sample_rate = %r is not supported: voiceio always records at "
                        "%d Hz (the speech models and the VAD need it), so it is ignored. "
                        "Remove it from config.toml or set it to %d.",
                        self.sample_rate, CAPTURE_SAMPLE_RATE, CAPTURE_SAMPLE_RATE)
            self.sample_rate = CAPTURE_SAMPLE_RATE
        secs = self.max_recording_secs
        if not isinstance(secs, (int, float)) or isinstance(secs, bool) or secs < 0:
            log.warning("audio.max_recording_secs %r: must be a number of seconds >= 0 "
                        "(0 = no limit), using %d", secs, DEFAULT_MAX_RECORDING_SECS)
            self.max_recording_secs = DEFAULT_MAX_RECORDING_SECS
        ms = self.input_latency_ms
        valid = isinstance(ms, (int, float)) and not isinstance(ms, bool)
        clamped = min(max(int(ms), 0), MAX_INPUT_LATENCY_MS) if valid else 0
        if not valid or clamped != ms:
            log.warning("audio.input_latency_ms %r: must be 0..%d ms, using %d",
                        ms, MAX_INPUT_LATENCY_MS, clamped)
        self.input_latency_ms = clamped


MAX_INPUT_LATENCY_MS = 5000


@dataclass
class OutputConfig:
    method: str = "auto"
    streaming: bool = True
    # Type words while you speak. False: type only the final text, once, and
    # leave the live words to the bubble (bubble.show_text). IBus shows its
    # preview either way: the app doesn't get that text before the end.
    type_live: bool = True
    punctuation_cleanup: bool = True
    number_conversion: bool = True
    # A non-word one or two letters off a vocabulary.txt term is written as
    # that term ("Quilhaven" → "Quillhaven"). Words the language has stay.
    vocabulary_spelling: bool = True
    # Strip spoken disfluencies so dictation reads as writing. Delete-only and
    # meaning-preserving: a free regex layer removes filler sounds (um/uh/er)
    # and duplicate re-decode sentences on every pass; when [postcorrect] is
    # also enabled, its LLM pass additionally removes false starts and filler
    # "like", guarded so it can only delete — never add, rephrase, or reorder.
    # On by default: nobody wants "um" in their notes. Set false for verbatim.
    remove_disfluencies: bool = True
    voice_input_prefix: str = ""           # e.g. "[voice]" — empty disables
    # Incremental finalization: during recording the audio is beam-decoded
    # and frozen in chunks — at each speech pause the VAD reports, and,
    # when no pause comes, once the un-finalized tail grows past this many
    # seconds (cut at its quietest interior point) — so interim passes and
    # the stop-time final decode only cover the short remaining tail.
    # 0 disables both (full re-decode at stop).
    streaming_freeze_secs: float = 8.0
    # Mirror transcribed text to the system clipboard so it can be pasted:
    #   "off"   — never
    #   "final" — the corrected final text, once ready
    #   "live"  — also the best-so-far text at each streaming update and the
    #             instant recording stops (pasteable while the final decode runs)
    copy_to_clipboard: str = "final"
    # Fit a dictation to the sentence it continues: a space where one is
    # missing, a small letter for "The" after "I think that". IBus only, in
    # apps that tell it what is before the cursor.
    continue_sentence: bool = False
    # The paste keystroke (Linux), for the clipboard typer and for IBus when
    # the focused app has no input method (terminals): "ctrl+v",
    # "ctrl+shift+v" or "shift+insert".
    paste_keys: str = "ctrl+v"
    # Used instead of a default ctrl+v while a terminal has focus, where the
    # compositor says which app that is (Hyprland, sway, niri, X11; not GNOME
    # or KDE on Wayland). Empty: always paste_keys.
    terminal_paste_keys: str = "ctrl+shift+v"
    # Clipboard typer only: put back the clipboard text you had before the
    # paste. Inactive while copy_to_clipboard or notify_clipboard leave the
    # transcript on the clipboard on purpose. Text only.
    restore_clipboard: bool = True


@dataclass
class FeedbackConfig:
    sound_enabled: bool = True
    notify_clipboard: bool = False


@dataclass
class TrayConfig:
    enabled: bool = False


@dataclass
class BubbleConfig:
    # A pill at the bottom of the screen while you dictate ("Listening", then
    # "Transcribing…"). It never takes focus. On by default on macOS. On Linux
    # it needs Wayland with layer-shell (not GNOME) and gtk4-layer-shell.
    enabled: bool = sys.platform == "darwin"
    # Also show the words heard so far. Off by default: with live typing they
    # already appear where you dictate. When off, no text reaches the pill.
    show_text: bool = False


@dataclass
class DaemonConfig:
    log_level: str = "INFO"


@dataclass
class CommandsConfig:
    enabled: bool = True
    editing: bool = False


@dataclass
class LLMConfig:
    enabled: bool = False
    model: str = ""          # empty = auto-select first available
    base_url: str = "http://localhost:11434"
    timeout_secs: float = 15.0
    # Editing preset: "auto" (fix), "fix", "clean" (strip fillers), or
    # "ramble" (Rambler-style cleanup, self-corrections, and restructuring).
    mode: str = "auto"
    prompt: str = ""         # inline custom system prompt (overrides mode)
    prompt_file: str = ""    # path to custom prompt file (live-reloaded; overrides prompt/mode)


# Bake-off on the real correction prompt: 0.44 s, with fixes identical to
# kimi-k2's 2.0 s. An OpenRouter id: see llm_api.correction_model for the others.
DEFAULT_CLOUD_MODEL = "google/gemini-2.5-flash-lite"


@dataclass
class CloudConfig:
    """The OpenAI-compatible endpoint for the opt-in cloud features (text only,
    never audio). Was `[autocorrect]` before 1.0; old files are migrated."""
    api_key: str = ""                      # API key, or set OPENROUTER_API_KEY env var
    base_url: str = "https://openrouter.ai/api/v1"  # Any OpenAI-compatible endpoint
    model: str = DEFAULT_CLOUD_MODEL       # as the service at base_url calls it
    timeout_secs: float = 30.0


@dataclass
class PostCorrectConfig:
    """LLM post-processing of final transcripts.

    Uses the [cloud] section's base_url / API key resolution (config key →
    the environment variable of the company whose address it is, never
    another's: llm_api.env_api_key), or runs
    locally with no key when [cloud].base_url points to localhost (e.g. Ollama
    or llama-server). Only the model can be overridden here; empty falls back to
    the [cloud] model.
    """
    enabled: bool = False
    # Latency-critical (blocks the commit): default to a fast cheap model.
    # Left as it is, a service that has no such model gets [cloud].model.
    model: str = DEFAULT_CLOUD_MODEL
    # It blocks the commit: past this the original text is kept.
    timeout_secs: float = 3.0
    min_words: int = 4           # skip utterances shorter than this
    # Editing preset: "auto" ("clean" if output.remove_disfluencies else "fix"),
    # "fix" (ASR words only), "clean" (delete-only disfluency removal), or
    # "ramble" (Rambler-style self-corrections, tightening, and formatting).
    mode: str = "auto"
    prompt: str = ""             # inline custom system prompt (overrides mode)
    prompt_file: str = ""        # path to custom prompt file (live-reloaded; overrides prompt/mode)


@dataclass
class TTSConfig:
    # With engine = "auto" this means "read aloud once an engine is
    # installed": no engine is a quiet no-op (doctor says "off"), never a
    # warning. Naming an engine that is missing does warn.
    enabled: bool = True
    engine: str = "auto"         # "auto" | "pocket" | "piper" | "supertonic" | "espeak" | "edge-tts" | "openai" | "qwen3-mlx" | "zonos3-mlx"
    hotkey: str = "ctrl+alt+s"   # "s" for speak
    voice: str = ""              # empty = engine default (pocket: voice name or local .wav/.safetensors; qwen3-mlx: recording or description; zonos3-mlx: built-in name or recording)
    speed: float = 1.0           # 0.5–2.0
    model: str = ""              # piper .onnx, pocket .safetensors/.pt, or openai model id
    language: str = ""           # supertonic / pocket language (en, es, de…), empty = en
    base_url: str = ""           # openai engine: e.g. "http://localhost:8880/v1" (qwen3_tts serve)
    api_key: str = ""            # openai engine: optional (not needed for localhost)


@dataclass
class HistoryConfig:
    """Retention policy for the transcription history log (history.jsonl).

    All fields stay local. `enabled=False` stops new entries from being
    written. Pruning runs on daemon start and periodically as history grows.
    """
    enabled: bool = True
    max_entries: int = 0   # 0 = unlimited
    max_age_days: int = 0  # 0 = keep forever


@dataclass
class HealthConfig:
    auto_fallback: bool = True


@dataclass
class DataConfig:
    """Local data retention for diagnostics and self-improvement.

    Opt-in: nothing here is kept unless you turn it on (`voiceio setup` asks).
    Everything stays on disk under ~/.local/state/voiceio/ — nothing is
    uploaded. retain_audio keeps a WAV per utterance so (audio, final text)
    pairs accumulate for `voiceio learn` to fine-tune on.
    """
    retain_audio: bool = False
    max_audio_mb: int = 4096   # prune oldest recordings beyond this
    # Never let retention squeeze the disk: skip saving and prune harder
    # when the filesystem has less than this much free space.
    min_free_gb: float = 5.0  # below this, new recordings aren't kept and learning waits
    # Active-window title, stored with each history row and given to the
    # cloud pass as context when that is on.
    capture_context: bool = False
    # Per-pass streaming decode traces + postcorrect before/after pairs
    # (streaming_trace.jsonl / postcorrect_pairs.jsonl) for debugging,
    # profiling, and future fine-tuning.
    capture_intermediates: bool = False


@dataclass
class LearnConfig:
    # A command run after every model switch (promote, auto-promote,
    # rollback), with the model in $VOICEIO_MODEL — e.g. to push a fine-tune
    # to another machine: scripts/push_model.sh HOST. Empty: nothing runs.
    on_promote: str = ""
    # When nightly learning runs (`voiceio learn schedule on`): a time of day,
    # and "day" or "week" (weekly runs on Sunday).
    at: str = "03:30"
    every: str = "week"
    # It works only while nobody is using the computer: no keyboard or mouse
    # input for away_minutes (or the screen locked), on mains power, and
    # starts only when the 1-minute load per CPU is at most max_load. When
    # you come back it stops within seconds and later resumes where it
    # stopped. It waits up to wait_hours each time, then tries again at the
    # next scheduled run.
    away_minutes: float = 10.0
    max_load: float = 0.25
    wait_hours: float = 3.0
    # CPU threads for labeling and training; 0 = half the logical CPUs.
    threads: int = 0
    # What a scheduled run trains (`voiceio learn maintain`'s flags override):
    # the Whisper size or Hugging Face checkpoint to fine-tune, e.g. "medium.en"
    # (while Parakeet dictates, it retrains that Parakeet model instead);
    # the model that labels new clips (empty: large-v3-turbo); epochs per run
    # (at 4, Cohere takes what suits the amount of speech);
    # and how many new labeled clips it waits for before retraining (Cohere
    # learns only from texts you checked, and waits for at most 25 of those).
    base: str = "small"
    teacher: str = ""
    epochs: int = 4
    min_new: int = 50
    # The Python that fine-tunes Parakeet: one with torch, nemo_toolkit[asr],
    # onnx and onnxruntime, kept out of the dictation install (NeMo adds
    # gigabytes and pins numpy). Empty: voiceio's own interpreter.
    python: str = ""


@dataclass
class TelemetryConfig:
    # One anonymous count a week to voiceio.dev (voiceio/telemetry.py):
    # version, distro, desktop, session type and decoder family, nothing
    # else. None means never asked, and sends nothing, like false.
    ping: bool | None = None


# How much a dictation is edited before it is typed, least first.
POLISH_LEVELS = {
    "raw": "the words as recognised; only your corrections and voice commands apply",
    "tidy": "drops um and uh; fixes spacing, capitals and numbers",
    "clean": "also drops repeated words and what you took back; only ever deletes",
    "polish": "also lets your language model mend grammar and run-on sentences",
}


@dataclass
class PolishConfig:
    # "tidy" is what voiceio did before there were levels, and keeps to the
    # switches in [output] and to [postcorrect] and [llm] as configured.
    level: str = "tidy"

    def __post_init__(self) -> None:
        if self.level not in POLISH_LEVELS:
            log.warning("Unknown polish.level %r (expected one of %s); using tidy",
                        self.level, ", ".join(POLISH_LEVELS))
            self.level = "tidy"


@dataclass
class StyleConfig:
    # Text written the way the focused app wants it (style.py). Each value is a
    # style (neutral, casual, lowercase, formal, technical), optionally with a
    # polish level of its own: "casual clean".
    enabled: bool = False
    chat: str = "casual"
    email: str = "formal"
    documents: str = "formal"
    editor: str = "technical"
    terminal: str = "technical"
    # By app id, as `voiceio style` prints it: {"gnome-text-editor": "casual"}
    apps: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    polish: PolishConfig = field(default_factory=PolishConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    tray: TrayConfig = field(default_factory=TrayConfig)
    bubble: BubbleConfig = field(default_factory=BubbleConfig)
    commands: CommandsConfig = field(default_factory=CommandsConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    postcorrect: PostCorrectConfig = field(default_factory=PostCorrectConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    health: HealthConfig = field(default_factory=HealthConfig)
    data: DataConfig = field(default_factory=DataConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    learn: LearnConfig = field(default_factory=LearnConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    # Not settings: the file load() read, and which version of it.
    path: ClassVar[Path | None] = None
    stamp: ClassVar[int] = 0


_REMOVED_KEYS = {
    "output": ("min_recording_secs", "cancel_window_secs"),  # never read
    # Cloud mining was removed in 1.0 (387 mined rules, 4 ever fired).
    "autocorrect": ("mine_corrections",),
}


def _migrate_v1(raw: dict) -> dict:
    """Migrate v1 config values to v2."""
    for section, keys in _REMOVED_KEYS.items():
        for key in keys:
            if key in raw.get(section, {}):
                del raw[section][key]
                log.info("Config: ignoring removed option %s.%s", section, key)

    # [autocorrect] held only the cloud endpoint once mining was gone; a
    # [cloud] key written since wins. Its protect_languages is about
    # correction safety, so it joins the language setting in [model].
    if "autocorrect" in raw:
        old = raw.pop("autocorrect")
        protect = old.pop("protect_languages", None)
        if protect and "protect_languages" not in raw.get("model", {}):
            raw.setdefault("model", {})["protect_languages"] = protect
        raw["cloud"] = old | raw.get("cloud", {})

    # Migrate old output methods
    if "output" in raw and "method" in raw["output"]:
        method = raw["output"]["method"]
        if method in ("xclip", "wl-copy"):
            raw["output"]["method"] = "clipboard"
            log.info("Config migration: output.method '%s' → 'clipboard'", method)

    # Migrate old hotkey backend names
    if "hotkey" in raw and "backend" in raw["hotkey"]:
        if raw["hotkey"]["backend"] == "x11":
            raw["hotkey"]["backend"] = "pynput"
            log.info("Config migration: hotkey.backend 'x11' → 'pynput'")

    return raw


def _stamp(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


LIVE_SECTIONS = ("polish", "style", "data", "history")


def refresh_polish(cfg: Config) -> bool:
    """Re-read what applies without a restart (LIVE_SECTIONS) when the config
    file changed since; True if it did. How you want the next dictation
    written, and what is kept of it: "keep no more recordings" means now.
    Keeping more takes a restart: a dictation still being finished was spoken
    when nothing was to be kept. A file that does not parse (an editor halfway
    through saving) changes nothing."""
    if cfg.path is None or (stamp := _stamp(cfg.path)) == cfg.stamp:
        return False
    try:
        with open(cfg.path, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, ValueError):
        return False
    cfg.polish = _build(PolishConfig, raw.get("polish", {}))
    cfg.style = _build(StyleConfig, raw.get("style", {}))
    for name, cls in (("data", DataConfig), ("history", HistoryConfig)):
        now, new = getattr(cfg, name), _build(cls, raw.get(name, {}))
        off = {f.name: False for f in dataclasses.fields(cls) if getattr(now, f.name) is False}
        setattr(cfg, name, dataclasses.replace(new, **off))
    cfg.stamp = stamp
    return True


def _build(cls, section: dict):
    """Build a dataclass from a dict, ignoring unknown keys."""
    valid = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in section.items() if k in valid}
    unknown = set(section) - valid
    if unknown:
        log.warning("Ignoring unknown config keys in [%s]: %s", cls.__name__, ", ".join(unknown))
    return cls(**filtered)


def load(path: Path | None = None) -> Config:
    path = path or CONFIG_PATH
    raw: dict = {}

    stamp = _stamp(path)
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        raw = _migrate_v1(raw)
    except FileNotFoundError:
        pass

    cfg = Config(
        hotkey=_build(HotkeyConfig, raw.get("hotkey", {})),
        model=_build(ModelConfig, raw.get("model", {})),
        audio=_build(AudioConfig, raw.get("audio", {})),
        output=_build(OutputConfig, raw.get("output", {})),
        polish=_build(PolishConfig, raw.get("polish", {})),
        style=_build(StyleConfig, raw.get("style", {})),
        feedback=_build(FeedbackConfig, raw.get("feedback", {})),
        tray=_build(TrayConfig, raw.get("tray", {})),
        bubble=_build(BubbleConfig, raw.get("bubble", {})),
        commands=_build(CommandsConfig, raw.get("commands", {})),
        daemon=_build(DaemonConfig, raw.get("daemon", {})),
        llm=_build(LLMConfig, raw.get("llm", {})),
        cloud=_build(CloudConfig, raw.get("cloud", {})),
        postcorrect=_build(PostCorrectConfig, raw.get("postcorrect", {})),
        tts=_build(TTSConfig, raw.get("tts", {})),
        health=_build(HealthConfig, raw.get("health", {})),
        data=_build(DataConfig, raw.get("data", {})),
        history=_build(HistoryConfig, raw.get("history", {})),
        learn=_build(LearnConfig, raw.get("learn", {})),
        telemetry=_build(TelemetryConfig, raw.get("telemetry", {})),
    )
    cfg.path, cfg.stamp = path, stamp
    return cfg


# ── File permission hardening ────────────────────────────────────────────
# Everything voiceio persists is either user content (transcripts, audio) or
# a secret (API key in config.toml). On multi-user machines the default umask
# can leave these world-readable, which contradicts the "your data, in files
# you own" promise. We keep files at 0600 and dirs at 0700.

_SECURE_FILE = 0o600
_SECURE_DIR = 0o700


def _content_files() -> list[Path]:
    """Files that may contain user content or secrets (0600)."""
    return [
        CONFIG_PATH,
        CORRECTIONS_PATH,
        FLAGGED_PATH,
        HISTORY_PATH,
        TRACES_PATH,
        POSTCORRECT_PAIRS_PATH,
        CONSENT_PATH,
    ]


def data_dir() -> Path:
    """$XDG_DATA_HOME/voiceio: the learning corpus and the IBus launcher.
    Read at call time, like the learn paths built on it."""
    base = os.environ.get("XDG_DATA_HOME", "")
    root = Path(base) if os.path.isabs(base) else Path.home() / ".local" / "share"
    return root / "voiceio"


def _content_dirs() -> list[Path]:
    """Directories that hold user content (0700)."""
    return [CONFIG_DIR, LOG_DIR, RECORDINGS_DIR, data_dir(), data_dir() / "learn"]


def _chmod(path: Path, mode: int) -> None:
    """chmod, ignoring missing files and unsupported platforms (Windows)."""
    if sys.platform == "win32":
        return
    try:
        path.chmod(mode)
    except (OSError, NotImplementedError):
        log.debug("Could not chmod %s", path, exc_info=True)


def private_dir(path: Path) -> Path:
    """Create `path` (and any missing parents) as 0700 and return it.

    `mkdir(parents=True)` gives every new directory the umask's mode, which
    is 0775 under the 002 umask of user-private-group distros (Debian,
    Fedora): the state dir was group-readable until the daemon's startup
    hardening caught up, and never fixed when only setup, doctor or the CLI
    ran. Missing parents (e.g. ~/.local/state) get 0700 too, as the XDG
    base directory spec asks. Existing parents are left alone.
    """
    missing: list[Path] = []
    p = path
    while not p.exists() and p.parent != p:
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=_SECURE_DIR)
        except FileExistsError:
            pass
        _chmod(d, _SECURE_DIR)   # mkdir's mode is masked by the umask
    if (not missing and sys.platform != "win32" and path.is_dir()
            and stat.S_IMODE(path.stat().st_mode) != _SECURE_DIR):
        _chmod(path, _SECURE_DIR)
    return path


def secure_write(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write text to a file guaranteed to be 0600 with a 0700 parent dir.

    The temp file is created uniquely at 0600 before any byte is written and
    then renamed over the target, so there is no world-readable window,
    concurrent writers cannot collide on a shared temp name, and a crash never
    leaves a half-written file.
    """
    import tempfile

    private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        try:
            with open(fd, "w", encoding=encoding, closefd=False) as f:
                f.write(text)
        finally:
            os.close(fd)
        _chmod(tmp, _SECURE_FILE)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def set_value(section: str, key: str, value: str | int | float | bool,
              path: Path | None = None) -> None:
    """Set one key in config.toml, keeping the user's comments and layout.

    Replaces an existing (or commented-out) `key =` line inside `[section]`,
    else adds it under the header, else appends the section. Written 0600.
    """
    import json as _json
    import re

    path = path or CONFIG_PATH
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    rendered = (str(value).lower() if isinstance(value, bool)
                else str(value) if isinstance(value, (int, float))
                else _json.dumps(value))  # TOML basic strings share JSON escaping
    header = rf"^\[{re.escape(section)}\][ \t]*(#.*)?$"
    m = re.search(header, content, re.MULTILINE)
    if m is None:
        sep = "" if not content or content.endswith("\n\n") else ("\n" if content.endswith("\n") else "\n\n")
        content += f"{sep}[{section}]\n{key} = {rendered}\n"
    else:
        nxt = re.search(r"^\[", content[m.end():], re.MULTILINE)
        end = m.end() + nxt.start() if nxt else len(content)
        body = content[m.end():end]
        live = re.compile(rf"^[ \t]*{re.escape(key)}[ \t]*=.*$", re.MULTILINE)
        commented = re.compile(rf"^#[ \t]*{re.escape(key)}[ \t]*=.*$", re.MULTILINE)
        target = live if live.search(body) else commented if commented.search(body) else None
        if target is not None:
            body = target.sub(lambda _: f"{key} = {rendered}", body, count=1)
        else:
            body = f"\n{key} = {rendered}" + body
        content = content[:m.end()] + body + content[end:]
    # Never leave a file the daemon can't parse.
    tomllib.loads(content)
    secure_write(path, content)


def check_permissions() -> list[tuple[Path, int, int]]:
    """Return [(path, actual_mode, expected_mode)] for anything too permissive.

    Only existing paths are reported. A path is flagged when it grants any
    group/other bits beyond the expected 0600 (files) / 0700 (dirs).
    """
    issues: list[tuple[Path, int, int]] = []
    if sys.platform == "win32":
        return issues
    for f in _content_files():
        if f.is_file():
            mode = stat.S_IMODE(f.stat().st_mode)
            if mode & 0o077:
                issues.append((f, mode, _SECURE_FILE))
    for d in _content_dirs():
        if d.is_dir():
            mode = stat.S_IMODE(d.stat().st_mode)
            if mode & 0o077:
                issues.append((d, mode, _SECURE_DIR))
    # Retained WAVs live under RECORDINGS_DIR.
    if RECORDINGS_DIR.is_dir():
        for wav in RECORDINGS_DIR.glob("*.wav"):
            mode = stat.S_IMODE(wav.stat().st_mode)
            if mode & 0o077:
                issues.append((wav, mode, _SECURE_FILE))
    return issues


def harden_permissions() -> int:
    """Tighten permissions on all existing voiceio state. Idempotent + cheap.

    Called on daemon start and after config writes. Returns the number of
    paths whose mode was changed (best-effort; never raises).
    """
    if sys.platform == "win32":
        return 0
    changed = 0
    for d in _content_dirs():
        if d.is_dir() and stat.S_IMODE(d.stat().st_mode) != _SECURE_DIR:
            _chmod(d, _SECURE_DIR)
            changed += 1
    for f in _content_files():
        if f.is_file() and stat.S_IMODE(f.stat().st_mode) != _SECURE_FILE:
            _chmod(f, _SECURE_FILE)
            changed += 1
    if RECORDINGS_DIR.is_dir():
        for wav in RECORDINGS_DIR.glob("*.wav"):
            if stat.S_IMODE(wav.stat().st_mode) != _SECURE_FILE:
                _chmod(wav, _SECURE_FILE)
                changed += 1
    return changed


def remove_legacy_state() -> None:
    """Delete pre-1.0 mining state nothing reads any more."""
    for path in LEGACY_STATE_FILES:
        path.unlink(missing_ok=True)
