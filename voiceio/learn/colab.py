"""One-command Google Colab GPU fine-tuning for `voiceio learn train --colab`.

Automates the entire remote GPU lifecycle using `google-colab-cli` (`colab`):
1. Compresses the exported WAV windows to 48 kbps Opus and splits into 40 MB
   chunks (to stay cleanly under Colab's `/api/contents` upload limit).
2. Allocates a Colab GPU VM (`T4`, `L4`, `A100`, or `H100`).
3. Uploads the trainer + chunks, runs full encoder+decoder PEFT LoRA with
   multi-device microphone augmentation, and immediately wipes all personal
   audio and transcripts from the VM in a `finally:` block.
4. Downloads the compact (~25 MB) LoRA adapter into `<run_dir>/cohere` and
   terminates the Colab VM.
"""
from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from voiceio.learn.cohere import CohereTrainConfig

CHUNK_BYTES = 40 * 1024 * 1024  # 40 MiB — safe under Colab /api/contents limit


def require_colab_cli() -> str:
    """Return path to `colab` binary or raise a helpful RuntimeError."""
    exe = shutil.which("colab")
    if not exe:
        raise RuntimeError(
            "`--colab` needs google-colab-cli (`colab` on PATH): "
            "uv tool install google-colab-cli && colab auth"
        )
    if not shutil.which("ffmpeg"):
        raise RuntimeError("`--colab` needs `ffmpeg` on PATH to compress audio for fast upload.")
    return exe


def pack_opus_chunks(dataset_dir: Path, chunks_dir: Path) -> list[Path]:
    """Encode `<dataset_dir>/train/*.wav` to 48 kbps Opus and split into <=40 MiB chunks."""
    wavs = sorted((dataset_dir / "train").glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"no training WAVs found under {dataset_dir / 'train'}")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voiceio-opus-") as tmp:
        stage = Path(tmp)
        (stage / "train").mkdir()
        shutil.copy2(dataset_dir / "train.jsonl", stage / "train.jsonl")

        def _enc(w: Path) -> None:
            out = stage / "train" / (w.stem + ".ogg")
            subprocess.check_call(
                [
                    "ffmpeg", "-v", "error", "-y", "-i", str(w),
                    "-c:a", "libopus", "-b:a", "48k", "-ar", "16000", "-ac", "1",
                    str(out),
                ]
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
            list(ex.map(_enc, wavs))

        tar_path = stage / "dataset.tar"
        subprocess.check_call(
            ["tar", "-C", str(stage), "-cf", str(tar_path), "train.jsonl", "train"]
        )
        parts: list[Path] = []
        with tar_path.open("rb") as src:
            idx = 0
            while True:
                buf = src.read(CHUNK_BYTES)
                if not buf:
                    break
                part = chunks_dir / f"part_{idx:03d}"
                part.write_bytes(buf)
                parts.append(part)
                idx += 1
        return parts


def _remote_train_script(cfg: CohereTrainConfig) -> str:
    aug_flag = "" if cfg.device_augment else " --no-device-augment"
    return f"""import concurrent.futures, os, shutil, subprocess
from pathlib import Path

def sh(cmd):
    print(f"$ {{cmd}}", flush=True)
    subprocess.check_call(cmd, shell=True)

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q -U 'transformers>=5.27.0' peft sentencepiece protobuf")
sh("which ffmpeg || (apt-get -qq update && apt-get -qq install -y ffmpeg)")

ds = Path("/content/voiceio_ds")
if ds.exists():
    shutil.rmtree(ds)
ds.mkdir(parents=True)
sh("cat /content/part_* | tar -C /content/voiceio_ds -xf -")
sh("rm -f /content/part_*")

oggs = sorted((ds / "train").glob("*.ogg"))
def dec(o: Path):
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", str(o), "-ar", "16000", "-ac", "1", str(o.with_suffix(".wav"))])
    o.unlink()
with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
    list(ex.map(dec, oggs))

try:
    sh(
        "python3 /content/cohere.py train "
        "--dataset /content/voiceio_ds "
        "--out /content/voiceio_run "
        "--base {cfg.base!r} "
        "--epochs {cfg.epochs} "
        "--lora-r {cfg.lora_r} "
        "--lora-alpha {cfg.lora_alpha} "
        "--batch-size {cfg.batch_size} "
        "--grad-accum {cfg.grad_accum} "
        "--lr {cfg.lr} "
        "--language {cfg.language!r} "
        "--transcript-mode {cfg.transcript_mode!r}{aug_flag}"
    )
    sh("tar -C /content/voiceio_run -czf /content/cohere_adapter.tar.gz cohere train.json")
finally:
    shutil.rmtree("/content/voiceio_ds", ignore_errors=True)
    print("Wiped personal audio from Colab VM.", flush=True)
"""


def train_on_colab(
    dataset_dir: Path,
    run_dir: Path,
    cfg: CohereTrainConfig,
    *,
    gpu: str = "T4",
    session: str = "voiceio-learn",
) -> Path:
    """Run full GPU LoRA training on Google Colab, download `<run_dir>/cohere`, and stop the VM."""
    colab = require_colab_cli()
    trainer = Path(__file__).resolve().parent / "cohere.py"

    with tempfile.TemporaryDirectory(prefix="voiceio-colab-") as tmp:
        tmp_path = Path(tmp)
        print(f"[colab] Compressing {dataset_dir} into 48 kbps Opus chunks...", flush=True)
        parts = pack_opus_chunks(dataset_dir, tmp_path / "chunks")
        print(f"[colab] Packed {len(parts)} chunk(s); allocating Colab {gpu} GPU ({session})...", flush=True)

        subprocess.check_call([colab, "new", "-s", session, "--gpu", gpu])
        try:
            subprocess.check_call([colab, "upload", "-s", session, str(trainer), "/content/cohere.py"])
            for p in parts:
                subprocess.check_call([colab, "upload", "-s", session, str(p), f"/content/{p.name}"])
            script_path = tmp_path / "run_train.py"
            script_path.write_text(_remote_train_script(cfg), encoding="utf-8")
            subprocess.check_call([colab, "exec", "-s", session, "--timeout", "0", "-f", str(script_path)])

            out_tar = tmp_path / "cohere_adapter.tar.gz"
            subprocess.check_call([colab, "download", "-s", session, "/content/cohere_adapter.tar.gz", str(out_tar)])
            run_dir.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["tar", "-C", str(run_dir), "-xzf", str(out_tar)])
        finally:
            print(f"[colab] Stopping Colab session {session}...", flush=True)
            subprocess.run([colab, "stop", "-s", session], check=False)

    return run_dir
