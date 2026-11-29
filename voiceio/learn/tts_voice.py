"""Personal TTS voice fine-tuning dataset builder (Qwen3-TTS).

Selects the cleanest, highest-SNR desktop recordings from the user's own
`voiceio learn` corpus (rejecting noisy, clipped, over-short, or suspect
segments) and exports a ready-to-train `QwenLM/Qwen3-TTS` dataset:

    wavs/utt000001.wav   24 kHz mono PCM16, trimmed to speech
    ref.wav              single cleanest 5-10s clip (consistent speaker ref)
    train_raw.jsonl      {"audio", "text", "ref_audio"}

Why Qwen3-TTS (12 Hz Audio LLM, Apache 2.0): unlike phoneme-level VITS models
(such as Piper), an Audio LLM learns the speaker's actual cadence, natural
pauses, breath, intonation, and bilingual phrasing from real dictations.
Training needs a CUDA GPU (24 GB VRAM fits `Qwen3-TTS-12Hz-1.7B-Base` or
`0.6B-Base`).
"""
from __future__ import annotations

import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceio import config
from voiceio.learn import metrics, store, teacher

DEFAULT_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TARGET_SR = 24000
SOURCE_SR = 16000


@dataclass(frozen=True)
class ClipQuality:
    snr_db: float
    peak: float
    rms: float
    clipped_frac: float
    voiced_frac: float = 0.0


@dataclass(frozen=True)
class TTSExportStats:
    clips: int
    minutes: float
    median_snr_db: float
    ref_snr_db: float
    ref_secs: float
    out_dir: Path


def measure_quality(audio: np.ndarray, *, frame: int = 512) -> ClipQuality:
    """Estimate speech-to-noise ratio (dB), peak, RMS, clipping, and voiced ratio."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < frame * 4:
        return ClipQuality(0.0, 0.0, 0.0, 0.0, 0.0)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    clipped = float(np.mean(np.abs(x) >= 0.98))
    n_frames = len(x) // frame
    frames = x[:n_frames * frame].reshape(n_frames, frame)
    f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_lvl = float(np.percentile(f_rms, 90))
    # Clamp noise floor so digital-zero padding doesn't produce fake ~100 dB SNR.
    noise_lvl = max(float(np.percentile(f_rms, 10)), 1e-4)
    snr_db = 20.0 * math.log10((speech_lvl + 1e-6) / noise_lvl)
    voiced_thr = max(speech_lvl * 0.12, 0.006)
    voiced_frac = float(np.mean(f_rms >= voiced_thr))
    return ClipQuality(
        snr_db=snr_db, peak=peak, rms=rms, clipped_frac=clipped, voiced_frac=voiced_frac,
    )


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Fast dependency-free resampling via FFT bandlimited interpolation."""
    x = np.asarray(audio, dtype=np.float32)
    if src_sr == dst_sr or len(x) == 0:
        return x
    dst_len = max(1, int(round(len(x) * dst_sr / src_sr)))
    spec = np.fft.rfft(x)
    dst_bins = dst_len // 2 + 1
    out_spec = np.zeros(dst_bins, dtype=spec.dtype)
    copy_bins = min(len(spec), dst_bins)
    out_spec[:copy_bins] = spec[:copy_bins]
    y = np.fft.irfft(out_spec, n=dst_len) * (dst_len / len(x))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    config._chmod(path, config._SECURE_FILE)


def _normalize_rms(audio: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
    if rms < 1e-5:
        return audio
    gain = min(target_rms / rms, 0.92 / max(float(np.max(np.abs(audio))), 1e-6))
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def _trim_edges(audio: np.ndarray, *, pad_secs: float = 0.15, sr: int = SOURCE_SR) -> np.ndarray:
    """Trim dead silence at the very start/end of a segment while keeping natural
    breath margins."""
    if len(audio) < 1024:
        return audio
    frame = 256
    n = len(audio) // frame
    rms = np.sqrt(np.mean(audio[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    thr = max(float(np.percentile(rms, 90)) * 0.08, 0.004)
    active = np.flatnonzero(rms >= thr)
    if len(active) == 0:
        return audio
    pad = int(pad_secs * sr)
    start = max(0, int(active[0]) * frame - pad)
    end = min(len(audio), (int(active[-1]) + 1) * frame + pad)
    return audio[start:end]


def _good_text(text: str, secs: float) -> bool:
    t = " ".join(text.split())
    if not t or t.lower() in metrics.HALLUCINATION_MARKERS:
        return False
    if metrics.count_repetitions(t):
        return False
    ws = metrics.words(t)
    if len(ws) < 3:
        return False
    wps = len(ws) / max(secs, 0.5)
    return 0.8 <= wps <= 5.5


def export_qwen_tts(out_dir: Path, *, target_minutes: float = 45.0,
                    min_snr_db: float = 22.0, min_secs: float = 2.5,
                    max_secs: float = 12.0, source: str = "desktop",
                    target_sr: int = TARGET_SR) -> TTSExportStats:
    """Select the cleanest desktop segments from `voiceio learn` and write a
    Qwen3-TTS fine-tuning folder (`wavs/`, `ref.wav`, `train_raw.jsonl`)."""
    labels = store.load_labels()
    candidates: list[tuple[float, float, float, Path, float, float, str]] = []
    for clip in store.clips():
        if source and clip.source != source:
            continue
        lab = labels.get(clip.audio)
        if lab is None:
            continue
        try:
            audio = teacher.load_wav(clip.path)
        except Exception:  # noqa: BLE001
            continue
        # Extract clean 2.5-12s windows using labeled segment boundaries.
        groups = store.window_groups(lab.segments, max_secs=max_secs)
        for grp in groups:
            s0, s1 = grp[0].start, grp[-1].end
            dur = s1 - s0
            if dur < min_secs or dur > max_secs:
                continue
            text = " ".join(s.text.strip() for s in grp if s.text.strip())
            if not _good_text(text, dur):
                continue
            seg_audio = audio[int(s0 * SOURCE_SR):int(s1 * SOURCE_SR)]
            if len(seg_audio) < int(min_secs * SOURCE_SR):
                continue
            q = measure_quality(seg_audio)
            if (q.snr_db < min_snr_db or q.clipped_frac > 0.005
                    or q.rms < 0.008 or q.voiced_frac < 0.50):
                continue
            candidates.append((q.snr_db, q.voiced_frac, dur, clip.path, s0, s1, text))

    if not candidates:
        raise RuntimeError(
            f"no clean {source} clips >= {min_snr_db:.0f} dB SNR found — "
            "lower --min-snr or label more clips first")

    # Highest SNR first so the dataset uses your studio/home-mic recordings.
    candidates.sort(key=lambda c: c[0], reverse=True)
    budget_secs = target_minutes * 60.0
    selected: list[tuple[float, float, float, Path, float, float, str]] = []
    total_secs = 0.0
    for item in candidates:
        if total_secs >= budget_secs:
            break
        selected.append(item)
        total_secs += item[2]

    # Pick a continuous, high-SNR 6-11s clip as the consistent `ref.wav` prompt.
    ref_pool = [c for c in selected if 6.0 <= c[2] <= 11.0 and c[1] >= 0.70]
    if ref_pool:
        ref_item = max(ref_pool, key=lambda c: c[1] * 0.6 + min(c[0], 45.0) / 45.0 * 0.4)
    else:
        ref_item = next((c for c in selected if 5.0 <= c[2] <= 10.0), selected[0])

    config.private_dir(out_dir)
    wavs_dir = out_dir / "wavs"
    config.private_dir(wavs_dir)

    cache: dict[Path, np.ndarray] = {}

    def _slice(path: Path, s0: float, s1: float) -> np.ndarray:
        if path not in cache:
            cache.clear()
            cache[path] = teacher.load_wav(path)
        seg = _trim_edges(cache[path][int(s0 * SOURCE_SR):int(s1 * SOURCE_SR)])
        seg = _normalize_rms(seg)
        return resample_linear(seg, SOURCE_SR, target_sr)

    ref_audio = _slice(ref_item[3], ref_item[4], ref_item[5])
    ref_path = out_dir / "ref.wav"
    _write_wav(ref_path, ref_audio, target_sr)
    (out_dir / "ref.txt").write_text(ref_item[6] + "\n", encoding="utf-8")

    lines: list[str] = []
    written_secs = 0.0
    snrs: list[float] = []
    for i, (snr, _vf, _dur, path, s0, s1, text) in enumerate(selected, 1):
        seg = _slice(path, s0, s1)
        if len(seg) < int(1.5 * target_sr):
            continue
        rel = f"wavs/utt{i:06d}.wav"
        _write_wav(out_dir / rel, seg, target_sr)
        lines.append(json.dumps(
            {"audio": rel, "text": text, "ref_audio": "ref.wav"},
            ensure_ascii=False))
        written_secs += len(seg) / target_sr
        snrs.append(snr)

    manifest = out_dir / "train_raw.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config._chmod(manifest, config._SECURE_FILE)

    return TTSExportStats(
        clips=len(lines),
        minutes=round(written_secs / 60.0, 1),
        median_snr_db=round(float(np.median(snrs)), 1) if snrs else 0.0,
        ref_snr_db=round(ref_item[0], 1),
        ref_secs=round(len(ref_audio) / target_sr, 1),
        out_dir=out_dir,
    )


def remote_recipe(out_dir: Path, *, model: str = DEFAULT_TTS_MODEL,
                  speaker: str = "my_voice") -> str:
    """Commands to clone or fine-tune a personal TTS voice on a CUDA GPU (24 GB VRAM)
    using the exported dataset."""
    return f"""\
# 1. copy your clean personal voice export to a CUDA GPU box (delete when done!)
rsync -a {out_dir}/ gpu:voiceio-tts/
# 2a. fast zero-shot in-context voice clone (Qwen3-TTS — preserves exact accent & timbre)
pip install qwen-tts huggingface_hub soundfile
python -c "
import soundfile as sf, torch
from pathlib import Path
from qwen_tts import Qwen3TTSModel
tts = Qwen3TTSModel.from_pretrained('{model}', device_map='cuda:0', dtype=torch.bfloat16)
prompt = tts.create_voice_clone_prompt(ref_audio='~/voiceio-tts/ref.wav', ref_text=Path('~/voiceio-tts/ref.txt').expanduser().read_text().strip())
wavs, sr = tts.generate_voice_clone(text='Hello from my own cloned voice!', language='English', voice_clone_prompt=prompt)
sf.write('sample.wav', wavs[0], sr)
"
# 2b. permanent weight fine-tuning (Qwen3-TTS SFT, 12 epochs)
git clone --depth 1 https://github.com/QwenLM/Qwen3-TTS.git ~/Qwen3-TTS
BASE_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('{model}'))")
cd ~/voiceio-tts
python ~/Qwen3-TTS/finetuning/prepare_data.py \\
  --device cuda:0 \\
  --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \\
  --input_jsonl train_raw.jsonl \\
  --output_jsonl train_with_codes.jsonl
python ~/Qwen3-TTS/finetuning/sft_12hz.py \\
  --init_model_path "$BASE_DIR" \\
  --output_model_path ~/voiceio-tts-model \\
  --train_jsonl train_with_codes.jsonl \\
  --batch_size 2 --lr 2e-6 --num_epochs 12 --speaker_name {speaker}
# Tip: for highest single-speaker English timbre similarity, F5-TTS (pip install f5-tts)
# fine-tuning on the same wavs/ combines fine-tuned weights with ref.wav prompting."""
