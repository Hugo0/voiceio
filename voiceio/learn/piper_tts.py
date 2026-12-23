"""Fine-tune a fast, offline CPU Piper VITS voice (.onnx) from your recordings.

    prepare   voiceio corpus or audio folder → 22.05 kHz wavs/ + metadata.csv
    train     fine-tune OHF-Voice/piper1-gpl from a pretrained base checkpoint
              and export <name>.onnx + <name>.onnx.json (~60 MB, <150ms on CPU)
    export    convert an existing Lightning .ckpt into .onnx
    speak     synthesize text to WAV using the exported .onnx voice on CPU

Heavy training dependencies (`OHF-Voice/piper1-gpl`, PyTorch Lightning, CUDA GPU)
are only needed on the training box (e.g. Google Colab T4/L4/A100 or a local
NVIDIA GPU):

    git clone --depth 1 https://github.com/OHF-Voice/piper1-gpl.git
    cd piper1-gpl
    pip install -e '.[train]' scikit-build onnx onnxscript
    python3 setup.py build_ext --inplace
    ./build_monotonic_align.sh

Once exported, the resulting `<name>.onnx` + `<name>.onnx.json` run 100% locally
on a laptop CPU via `voiceio`:

    voiceio config set tts.engine piper
    voiceio config set tts.model ~/.local/share/voiceio/tts-models/<name>.onnx
    voiceio say "Running completely offline on CPU."
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceio import config
from voiceio.learn import metrics, store, teacher, tts_voice

log = logging.getLogger(__name__)

TARGET_SR = 22050
AUDIO_EXTS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus"})

# Pretrained 22.05 kHz medium English base checkpoints on Hugging Face
# (rhasspy/piper-checkpoints). Picking a base whose pitch matches the target
# speaker (male vs female) converges much faster and avoids pitch artifacts.
BASE_CHECKPOINTS: dict[str, tuple[str, int]] = {
    "male": (
        "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/"
        "en/en_US/ryan/medium/epoch=1499-step=1380000.ckpt",
        1499,
    ),
    "female": (
        "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/"
        "en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt",
        2164,
    ),
}

_EPOCH_RE = re.compile(r"epoch=(\d+)")


@dataclass(frozen=True)
class PiperPrepStats:
    clips: int
    minutes: float
    median_snr_db: float
    out_dir: Path
    skipped: dict[str, int]


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip pipe chars that break Piper metadata.csv."""
    t = " ".join(text.replace("|", ",").split()).strip()
    return t


def _write_wav22(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    _chmod_private(path)


def _load_audio_mono(path: Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono resampled to target_sr."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != target_sr:
                    arr = tts_voice.resample_linear(arr, sr, target_sr)
                return arr, target_sr
        except wave.Error:
            pass
    # Fallback via ffmpeg (handles m4a/mp3/ogg/opus/flac with zero Python audio deps)
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(target_sr), "-f", "s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    arr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, target_sr


def _iter_manifest_pairs(input_dir: Path) -> list[tuple[Path, str]]:
    """Read (audio_path, text) from metadata.csv or JSONL manifests if present."""
    csv_path = input_dir / "metadata.csv"
    if csv_path.is_file():
        rows: list[tuple[Path, str]] = []
        for line in csv_path.read_text(encoding="utf-8").splitlines():
            if "|" not in line:
                continue
            rel, text = line.split("|", 1)
            rel, text = rel.strip(), text.strip()
            if not rel or not text:
                continue
            p = input_dir / "wavs" / rel if (input_dir / "wavs" / rel).is_file() else input_dir / rel
            if p.is_file():
                rows.append((p, text))
        if rows:
            return rows

    for name in ("dataset.jsonl", "manifest.jsonl", "train_raw.jsonl", "train.jsonl"):
        mf = input_dir / name
        if not mf.is_file():
            continue
        rows = []
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rel = obj.get("audio") or obj.get("audio_filepath") or obj.get("path") or ""
            text = (obj.get("text") or obj.get("transcript") or "").strip()
            if not rel or not text:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p = input_dir / p
            if p.is_file():
                rows.append((p, text))
        if rows:
            return rows
    return []


def prepare_from_voiceio(
    out_dir: Path,
    *,
    target_minutes: float = 45.0,
    min_snr_db: float = 22.0,
    min_secs: float = 1.8,
    max_secs: float = 11.0,
    min_wps: float = 1.5,
    max_wps: float = 3.8,
    source: str = "desktop",
) -> PiperPrepStats:
    """Export clean 22.05 kHz wavs/ + metadata.csv directly from `voiceio learn`."""
    labels = store.load_labels()
    candidates: list[tuple[float, float, Path, float, float, str]] = []
    skipped = {"duration": 0, "pace": 0, "quality": 0}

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
        for grp in store.window_groups(lab.segments, max_secs=max_secs):
            s0, s1 = grp[0].start, grp[-1].end
            dur = s1 - s0
            if dur < min_secs or dur > max_secs:
                skipped["duration"] += 1
                continue
            text = _clean_text(" ".join(s.text.strip() for s in grp if s.text.strip()))
            ws = metrics.words(text)
            if len(ws) < 3 or text.lower() in metrics.HALLUCINATION_MARKERS or metrics.count_repetitions(text):
                skipped["pace"] += 1
                continue
            wps = len(ws) / max(dur, 0.5)
            if wps < min_wps or wps > max_wps:
                skipped["pace"] += 1
                continue
            seg = audio[int(s0 * tts_voice.SOURCE_SR) : int(s1 * tts_voice.SOURCE_SR)]
            if len(seg) < int(min_secs * tts_voice.SOURCE_SR):
                skipped["duration"] += 1
                continue
            q = tts_voice.measure_quality(seg)
            if q.snr_db < min_snr_db or q.clipped_frac > 0.005 or q.rms < 0.008 or q.voiced_frac < 0.50:
                skipped["quality"] += 1
                continue
            candidates.append((q.snr_db, dur, clip.path, s0, s1, text))

    if not candidates:
        raise RuntimeError(
            f"No clean {source} clips >= {min_snr_db:.0f} dB SNR found — "
            "lower --min-snr or label more clips first."
        )

    candidates.sort(key=lambda c: c[0], reverse=True)
    budget_secs = target_minutes * 60.0
    out_dir = Path(out_dir).expanduser().resolve()
    config.private_dir(out_dir)
    wavs_dir = out_dir / "wavs"
    config.private_dir(wavs_dir)

    cache: dict[Path, np.ndarray] = {}
    meta_lines: list[str] = []
    snrs: list[float] = []
    total_secs = 0.0

    for snr, dur, path, s0, s1, text in candidates:
        if total_secs >= budget_secs:
            break
        if path not in cache:
            cache.clear()
            cache[path] = teacher.load_wav(path)
        seg = tts_voice._trim_edges(cache[path][int(s0 * tts_voice.SOURCE_SR) : int(s1 * tts_voice.SOURCE_SR)])
        seg = tts_voice._normalize_rms(seg)
        seg22 = tts_voice.resample_linear(seg, tts_voice.SOURCE_SR, TARGET_SR)
        if len(seg22) < int(1.2 * TARGET_SR):
            continue
        fname = f"utt{len(meta_lines) + 1:05d}.wav"
        _write_wav22(wavs_dir / fname, seg22, TARGET_SR)
        meta_lines.append(f"{fname}|{text}")
        total_secs += len(seg22) / TARGET_SR
        snrs.append(snr)

    return _finalize_prep(out_dir, meta_lines, total_secs, snrs, skipped)


def prepare_from_folder(
    input_dir: Path,
    out_dir: Path,
    *,
    min_secs: float = 1.5,
    max_secs: float = 12.0,
    min_wps: float = 1.4,
    max_wps: float = 4.0,
    whisper_model: str = "small",
    language: str | None = None,
) -> PiperPrepStats:
    """Export clean 22.05 kHz wavs/ + metadata.csv from any audio folder or manifest.

    Uses ``.txt`` sidecars or an existing manifest when present; otherwise
    auto-transcribes clips through voiceio's guarded Whisper loader.
    """
    input_dir = Path(input_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    config.private_dir(out_dir)
    wavs_dir = out_dir / "wavs"
    config.private_dir(wavs_dir)

    pairs = _iter_manifest_pairs(input_dir)
    if not pairs:
        audio_files = sorted(
            p for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not audio_files:
            raise FileNotFoundError(f"No audio files or manifest found in {input_dir}")

        asr = None
        for p in audio_files:
            sidecar = p.with_suffix(".txt")
            if sidecar.is_file():
                text = sidecar.read_text(encoding="utf-8").strip()
            else:
                if asr is None:
                    from voiceio.core.decoders.faster_whisper import worker
                    asr = worker.load_model(whisper_model, "auto", "int8")
                segs, _ = asr.transcribe(str(p), language=language, beam_size=2)
                text = " ".join(s.text.strip() for s in segs).strip()
            if text:
                pairs.append((p, text))

    meta_lines: list[str] = []
    snrs: list[float] = []
    total_secs = 0.0
    skipped = {"duration": 0, "pace": 0, "quality": 0}

    for src_path, raw_text in pairs:
        text = _clean_text(raw_text)
        ws = metrics.words(text)
        if len(ws) < 2:
            skipped["pace"] += 1
            continue
        wav, sr = _load_audio_mono(src_path, TARGET_SR)
        dur = len(wav) / sr
        if dur < min_secs or dur > max_secs:
            skipped["duration"] += 1
            continue
        q = tts_voice.measure_quality(wav)
        if q.peak < 0.01 or q.clipped_frac > 0.01:
            skipped["quality"] += 1
            continue
        wps = len(ws) / max(dur, 0.5)
        if wps < min_wps or wps > max_wps:
            skipped["pace"] += 1
            continue
        wav = tts_voice._trim_edges(wav, sr=TARGET_SR)
        wav = tts_voice._normalize_rms(wav)
        fname = f"utt{len(meta_lines) + 1:05d}.wav"
        _write_wav22(wavs_dir / fname, wav, TARGET_SR)
        meta_lines.append(f"{fname}|{text}")
        total_secs += len(wav) / TARGET_SR
        snrs.append(q.snr_db)

    if not meta_lines:
        raise RuntimeError(f"No clips passed filtering (skipped={skipped})")

    return _finalize_prep(out_dir, meta_lines, total_secs, snrs, skipped)


def _finalize_prep(
    out_dir: Path,
    meta_lines: list[str],
    total_secs: float,
    snrs: list[float],
    skipped: dict[str, int],
) -> PiperPrepStats:
    csv_path = out_dir / "metadata.csv"
    csv_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    _chmod_private(csv_path)

    stats = PiperPrepStats(
        clips=len(meta_lines),
        minutes=round(total_secs / 60.0, 2),
        median_snr_db=round(float(np.median(snrs)), 1) if snrs else 0.0,
        out_dir=out_dir,
        skipped=skipped,
    )
    meta_path = out_dir / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "clips": stats.clips,
                "minutes": stats.minutes,
                "median_snr_db": stats.median_snr_db,
                "sample_rate": TARGET_SR,
                "skipped": stats.skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _chmod_private(meta_path)
    return stats


# ── Checkpoint helpers + piper1-gpl training & ONNX export ───────────────

def parse_checkpoint_epoch(ckpt_path: Path, fallback: int = 0) -> int:
    """Extract the starting epoch from a Lightning checkpoint filename (or fallback)."""
    m = _EPOCH_RE.search(ckpt_path.name)
    return int(m.group(1)) if m else fallback


def resolve_base_checkpoint(base: str, cache_dir: Path) -> tuple[Path, int]:
    """Resolve ``male`` / ``female`` / local path / URL to a local ``.ckpt`` + base epoch."""
    p = Path(base).expanduser()
    if p.is_file():
        return p.resolve(), parse_checkpoint_epoch(p)

    cache_dir.mkdir(parents=True, exist_ok=True)
    if base in BASE_CHECKPOINTS:
        url, epoch = BASE_CHECKPOINTS[base]
        dest = cache_dir / Path(url).name
    elif base.startswith(("http://", "https://")):
        url = base
        dest = cache_dir / Path(url.split("?", 1)[0]).name
        epoch = parse_checkpoint_epoch(dest)
    else:
        raise ValueError(
            f"Unknown --base {base!r}: use 'male', 'female', a local .ckpt path, or an HTTPS URL"
        )

    if not dest.is_file():
        log.info("Downloading base Piper checkpoint: %s", url)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest, parse_checkpoint_epoch(dest, epoch)


def build_train_argv(
    dataset_dir: Path,
    out_dir: Path,
    *,
    voice_name: str,
    ckpt_path: Path,
    base_epoch: int,
    extra_epochs: int = 120,
    batch_size: int = 16,
    espeak_voice: str = "en-us",
    checkpoint_every: int = 25,
    num_workers: int = 4,
) -> list[str]:
    """Construct the ``python -m piper.train fit`` command line.

    PyTorch Lightning counts ``--trainer.max_epochs`` cumulatively from the
    resumed checkpoint's epoch, so we add ``extra_epochs`` on top of
    ``base_epoch`` automatically.
    """
    max_epochs = base_epoch + max(1, extra_epochs)
    return [
        sys.executable, "-P", "-m", "piper.train", "fit",
        "--data.voice_name", voice_name,
        "--data.csv_path", str(dataset_dir / "metadata.csv"),
        "--data.audio_dir", str(dataset_dir / "wavs"),
        "--model.sample_rate", str(TARGET_SR),
        "--data.espeak_voice", espeak_voice,
        "--data.cache_dir", str(out_dir / "cache"),
        "--data.config_path", str(out_dir / f"{voice_name}.onnx.json"),
        "--data.batch_size", str(batch_size),
        "--data.num_workers", str(num_workers),
        "--ckpt_path", str(ckpt_path),
        "--trainer.default_root_dir", str(out_dir),
        "--trainer.max_epochs", str(max_epochs),
        "--trainer.check_val_every_n_epoch", str(min(checkpoint_every, max(1, extra_epochs))),
    ]


def find_latest_checkpoint(out_dir: Path) -> Path:
    """Locate the best Lightning .ckpt produced under ``out_dir``.

    Prefers ``last.ckpt`` when present and newer than named validation
    checkpoints (final epoch after ``max_epochs``), otherwise picks the
    highest-epoch checkpoint (preferring ``val_mos`` over ``val_mel``).
    """
    ckpts = list(out_dir.rglob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found under {out_dir}")
    named = [p for p in ckpts if parse_checkpoint_epoch(p, -1) >= 0]
    lasts = [p for p in ckpts if p.name == "last.ckpt"]
    if named:
        best_named = max(
            named,
            key=lambda p: (
                parse_checkpoint_epoch(p, -1),
                1 if "val_mos=" in p.name else 0,
                p.stat().st_mtime,
            ),
        )
        if lasts:
            newest_last = max(lasts, key=lambda p: p.stat().st_mtime)
            if newest_last.stat().st_mtime > best_named.stat().st_mtime + 1.0:
                return newest_last
        return best_named
    return max(ckpts, key=lambda p: p.stat().st_mtime)


def export_onnx(ckpt_path: Path, out_onnx: Path) -> Path:
    """Export a trained Piper Lightning checkpoint to ``.onnx`` via piper1-gpl."""
    out_onnx = Path(out_onnx).expanduser().resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-P", "-m", "piper.train.export_onnx",
        "--checkpoint", str(ckpt_path),
        "--output-file", str(out_onnx),
    ]
    subprocess.run(cmd, check=True)
    _chmod_private(out_onnx)
    return out_onnx


def train_piper_voice(
    dataset_dir: Path,
    out_dir: Path,
    *,
    voice_name: str = "custom",
    base: str = "male",
    epochs: int = 120,
    batch_size: int = 16,
    espeak_voice: str = "en-us",
) -> Path:
    """Fine-tune a Piper VITS voice and export ``<voice_name>.onnx`` + ``.onnx.json``."""
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (dataset_dir / "metadata.csv").is_file():
        raise FileNotFoundError(f"Missing {dataset_dir / 'metadata.csv'} — run prepare first")

    ckpt_path, base_epoch = resolve_base_checkpoint(base, out_dir / "base_ckpt")
    argv = build_train_argv(
        dataset_dir, out_dir,
        voice_name=voice_name,
        ckpt_path=ckpt_path,
        base_epoch=base_epoch,
        extra_epochs=epochs,
        batch_size=batch_size,
        espeak_voice=espeak_voice,
    )
    log.info("Running Piper training (%d extra epochs on top of epoch %d)...", epochs, base_epoch)
    subprocess.run(argv, check=True)

    # Find the trained checkpoint under lightning_logs (exclude base_ckpt/)
    trained_dir = out_dir / "lightning_logs"
    best_ckpt = find_latest_checkpoint(trained_dir if trained_dir.is_dir() else out_dir)
    out_onnx = out_dir / f"{voice_name}.onnx"
    export_onnx(best_ckpt, out_onnx)
    cfg_json = out_dir / f"{voice_name}.onnx.json"
    if cfg_json.is_file():
        _chmod_private(cfg_json)
    return out_onnx


# ── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m voiceio.learn.piper_tts",
        description="Prepare, fine-tune, export, and test a local CPU Piper VITS voice (.onnx).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Export 22.05 kHz wavs/ + metadata.csv")
    p_prep.add_argument("out_dir", type=Path)
    src_grp = p_prep.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--from-voiceio", action="store_true",
                         help="Export cleanest recordings from your local voiceio learn corpus")
    src_grp.add_argument("--input-dir", type=Path,
                         help="Audio folder (.wav/.m4a/.mp3/.ogg) or manifest directory")
    p_prep.add_argument("--minutes", type=float, default=45.0)
    p_prep.add_argument("--min-snr", type=float, default=22.0)
    p_prep.add_argument("--whisper-model", default="small")
    p_prep.add_argument("--language", default=None)

    p_trn = sub.add_parser("train", help="Fine-tune piper1-gpl on GPU and export .onnx")
    p_trn.add_argument("dataset_dir", type=Path)
    p_trn.add_argument("out_dir", type=Path)
    p_trn.add_argument("--name", default="custom")
    p_trn.add_argument("--base", default="male",
                       help="'male' (ryan), 'female' (lessac), local .ckpt path, or HTTPS URL")
    p_trn.add_argument("--epochs", type=int, default=120)
    p_trn.add_argument("--batch-size", type=int, default=16)
    p_trn.add_argument("--espeak-voice", default="en-us")

    p_exp = sub.add_parser("export", help="Export a trained Lightning .ckpt to .onnx")
    p_exp.add_argument("ckpt_path", type=Path)
    p_exp.add_argument("out_onnx", type=Path)

    p_spk = sub.add_parser("speak", help="Synthesize text on CPU with an exported .onnx voice")
    p_spk.add_argument("onnx_path", type=Path)
    p_spk.add_argument("--text", required=True)
    p_spk.add_argument("--out", type=Path, required=True)
    p_spk.add_argument("--speed", type=float, default=1.0)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "prepare":
        if args.from_voiceio:
            stats = prepare_from_voiceio(
                args.out_dir, target_minutes=args.minutes, min_snr_db=args.min_snr,
            )
        else:
            stats = prepare_from_folder(
                args.input_dir, args.out_dir,
                whisper_model=args.whisper_model, language=args.language,
            )
        print(json.dumps({
            "clips": stats.clips,
            "minutes": stats.minutes,
            "median_snr_db": stats.median_snr_db,
            "out_dir": str(stats.out_dir),
            "skipped": stats.skipped,
        }, indent=2))
    elif args.cmd == "train":
        onnx = train_piper_voice(
            args.dataset_dir, args.out_dir,
            voice_name=args.name, base=args.base,
            epochs=args.epochs, batch_size=args.batch_size,
            espeak_voice=args.espeak_voice,
        )
        print(f"Exported Piper voice: {onnx} ({onnx.stat().st_size / 1e6:.1f} MB)")
    elif args.cmd == "export":
        onnx = export_onnx(args.ckpt_path, args.out_onnx)
        print(f"Exported: {onnx}")
    elif args.cmd == "speak":
        from voiceio.tts.piper_engine import PiperEngine
        eng = PiperEngine(model=str(args.onnx_path))
        audio, sr = eng.synthesize(args.text, voice="", speed=args.speed)
        _write_wav22(args.out, audio.astype(np.float32) / 32768.0, sr=sr)
        print(f"Wrote {args.out} ({len(audio) / sr:.2f}s @ {sr} Hz)")


if __name__ == "__main__":
    main()
