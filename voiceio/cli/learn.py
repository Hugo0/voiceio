"""`voiceio learn` — personalize recognition from your own dictation."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import time
from pathlib import Path

from voiceio.learn import store


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("learn", help="Personalize recognition from your own dictation",
                       description=__doc__)
    lsub = p.add_subparsers(dest="learn_cmd", metavar="STEP")
    p.set_defaults(func=lambda a: (p.print_help(), cmd_status(a)))

    lsub.add_parser("status", help="What has been captured, labeled and trained").set_defaults(
        func=cmd_status)

    rp = lsub.add_parser("report", help="Numbers-only summary of the last 7 days (no words, no paths)")
    rp.add_argument("--json", action="store_true", help="Print it as JSON")
    rp.set_defaults(func=cmd_report)

    c = lsub.add_parser("clean", help="Remove test-fixture rows from your data files")
    c.add_argument("--apply", action="store_true", help="rewrite the files (backups first)")
    c.set_defaults(func=cmd_clean)

    im = lsub.add_parser("import", help="Add your own recordings from elsewhere (e.g. phone voice notes)")
    im.add_argument("folder", type=Path, help="searched recursively for audio files")
    im.add_argument("--source", default="import",
                    help="tag for where these came from, e.g. phone (default: import)")
    im.set_defaults(func=cmd_import)

    lab = lsub.add_parser("label", help="Transcribe retained clips with a stronger teacher model")
    lab.add_argument("--teacher", default=None, help="model name or path (default large-v3-turbo)")
    lab.add_argument("--limit", type=int, default=None)
    lab.add_argument("--relabel", action="store_true")
    lab.set_defaults(func=cmd_label)

    r = lsub.add_parser("review", help="Fix the teacher's text where it matters")
    r.add_argument("--limit", type=int, default=None, help="max segments this session")
    r.add_argument("--test", action="store_true",
                   help="verify every segment of the held-out clips (the eval's ground truth)")
    r.add_argument("--web", action="store_true",
                   help="open the interactive local web reviewer in your browser")
    r.add_argument("--port", type=int, default=0,
                   help="port for --web (default: random free port on 127.0.0.1)")
    r.add_argument("--no-open", action="store_true",
                   help="with --web, print the URL without opening a browser")
    r.set_defaults(func=cmd_review)

    a = lsub.add_parser("augment", help="Synthesize extra examples of your hard words (local TTS)")
    a.add_argument("--terms", type=int, default=40, help="how many vocabulary terms")
    a.add_argument("--per-term", type=int, default=8)
    a.set_defaults(func=cmd_augment)

    b = lsub.add_parser("build", help="Freeze labeled clips into a dataset version")
    b.add_argument("--reviewed-only", action="store_true")
    b.set_defaults(func=cmd_build)

    e = lsub.add_parser("eval", help="Score a model on your held-out clips")
    e.add_argument("--model", default=None, help="model name or path (default: configured)")
    e.add_argument("--dataset", default=None, help="dataset version (default: latest)")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--streaming", action="store_true",
                   help="replay clips in real time through the dictation path; "
                        "also measures stop→text latency")
    e.add_argument("--lanes", type=int, default=None, help="decode lanes (default: 1; with --streaming the config's)")
    e.add_argument("--freeze", type=float, default=None,
                   help="streaming freeze seconds (default: config)")
    e.add_argument("--pipeline", action="store_true",
                   help="no decoding: score what each text stage (corrections, numbers, "
                        "what a model wrote then…) did to past dictations")
    e.add_argument("--beam", type=int, default=None,
                   help="beam width of the passes you keep (default: [model] beam_size)")
    e.add_argument("--speed", type=float, default=1.0,
                   help="streaming replay speed; >1 is faster but skews latency")
    e.set_defaults(func=cmd_eval)

    t = lsub.add_parser("train", help="Fine-tune on the latest dataset (LoRA)")
    t.add_argument("--base", default="small",
                   help="model to fine-tune (default: small; pass parakeet-tdt-0.6b-v2 "
                        "with --remote for Parakeet on a GPU, or cohere-transcribe-2.0-nano)")
    t.add_argument("--epochs", type=int, default=None,
                   help="training epochs (default: 4 for Whisper, 8 for Parakeet)")
    t.add_argument("--synthetic-share", type=float, default=0.3)
    t.add_argument("--lora-r", type=int, default=None,
                   help="LoRA rank for Parakeet and Cohere (default: 16; for Parakeet 0 = full fine-tune)")
    t.add_argument("--no-device-augment", action="store_true",
                   help="disable multi-device (home/laptop/phone) audio augmentation for Parakeet and Cohere")
    t.add_argument("--full", action="store_true",
                   help="also adapt the encoder to your voice/mic (slow on CPU; default on a CUDA GPU)")
    t.add_argument("--remote", action="store_true",
                   help="only export, and print the commands for a GPU box")
    t.add_argument("--colab", action="store_true",
                   help="with a Cohere --base: train on a Google Colab GPU via the `colab` CLI "
                        "(downloads the adapter and wipes/stops the VM automatically)")
    t.add_argument("--colab-gpu", default="T4", choices=("T4", "L4", "A100", "H100"),
                   help="Colab GPU type when using --colab (default: T4)")
    t.set_defaults(func=cmd_train)

    mt = lsub.add_parser("maintain", help="Label new clips; retrain and compare once enough piled up")
    mt.add_argument("--min-new", type=int, default=None,
                    help="new labeled clips needed before retraining (default: [learn] min_new); "
                         f"for Cohere, texts you checked, and {_CHECKED_ENOUGH} at most")
    mt.add_argument("--base", default=None, help="Whisper model to fine-tune (default: [learn] base). While Parakeet or Cohere "
                         "dictates, that one is retrained instead")
    mt.add_argument("--epochs", type=int, default=None, help="default: [learn] epochs")
    mt.add_argument("--auto-promote", action="store_true",
                    help="switch to the fine-tune when it wins, and restart the daemon")
    mt.add_argument("--when-idle", action="store_true",
                    help="work only while you're away from the computer, on mains power "
                         "([learn] away_minutes, max_load, wait_hours): stop when you're "
                         "back, resume later; the scheduled run uses this")
    mt.set_defaults(func=cmd_maintain)

    sc = lsub.add_parser("schedule", help="Run `maintain` on a schedule (systemd timer, "
                         "launchd agent on macOS)")
    sc.add_argument("state", nargs="?", choices=("on", "off"), help="omit to show (--at and --every are saved all the same)")
    sc.add_argument("--at", help="time of day, e.g. 02:00 (saved as [learn] at; default 03:30)")
    sc.add_argument("--every", choices=("day", "week"),
                    help="daily, or weekly on Sunday (saved as [learn] every)")
    sc.add_argument("--auto-promote", action="store_true",
                    help="with on: switch to a fine-tune that wins, without asking")
    sc.set_defaults(func=cmd_schedule)

    st = lsub.add_parser("stop", help="Stop a scheduled learning run that is in progress")
    st.set_defaults(func=cmd_stop)

    pr = lsub.add_parser("promote", help="Use a trained model for dictation")
    pr.add_argument("run", help="run name under learn/models (see `learn status`)")
    pr.add_argument("--force", action="store_true",
                    help="promote without a winning eval on the latest dataset")
    pr.set_defaults(func=cmd_promote)

    lsub.add_parser("rollback", help="Return to the model used before the last promote"
                    ).set_defaults(func=cmd_rollback)

    tts_p = lsub.add_parser("tts", help="Export your cleanest recordings to fine-tune a personal TTS voice (Qwen3-TTS)")
    tts_p.add_argument("--minutes", type=float, default=45.0,
                       help="target minutes of cleanest speech to export (default: 45)")
    tts_p.add_argument("--min-snr", type=float, default=22.0,
                       help="minimum estimated SNR in dB (default: 22)")
    tts_p.add_argument("--speaker", default="my_voice",
                       help="speaker name for Qwen3-TTS fine-tuning (default: my_voice)")
    tts_p.add_argument("--out", type=Path, default=None,
                       help="export directory (default: learn/exports/tts)")
    tts_p.set_defaults(func=cmd_tts)


def _yield_cpu() -> None:
    """Run heavy learn jobs on CPU nobody else wants, so dictation never waits.

    Re-execs into a transient systemd scope with CPUWeight=idle: a cgroup-
    level idle class that yields to every other cgroup. SCHED_IDLE or nice
    alone only rank threads *inside* one cgroup — measured here, a SCHED_IDLE
    labeler in another slice still took ~5 cores from the dictation service.
    Skipped when already inside an idle or resource-capped cgroup so we never
    escape a supervisor's CPUQuota/MemoryMax limits into a sibling scope.
    """
    if (os.environ.get("VOICEIO_IDLE_SCOPE") != "1"
            and not _in_constrained_cgroup()
            and _idle_scope_available()):
        import sys
        os.environ["VOICEIO_IDLE_SCOPE"] = "1"
        # orig_argv keeps "-m voiceio": re-running __main__.py as a script
        # would put voiceio/ first on sys.path, where numbers.py and
        # platform.py shadow the standard library.
        os.execvp("systemd-run", [*_IDLE_SCOPE, "--", sys.executable, *sys.orig_argv[1:]])
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError):
        try:
            os.nice(19)
        except OSError:
            pass


_IDLE_SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
               "-p", "CPUWeight=idle", "-p", "IOWeight=1"]


def _in_constrained_cgroup(cgroup_proc: Path = Path("/proc/self/cgroup"),
                           cgroup_root: Path = Path("/sys/fs/cgroup")) -> bool:
    """True when the process already runs in an idle or resource-capped cgroup."""
    try:
        rel = ""
        for line in cgroup_proc.read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):
                rel = line[3:].lstrip("/")
                break
        if not rel:
            return False
        cg = cgroup_root / rel
        cpu_idle = cg / "cpu.idle"
        if cpu_idle.is_file() and cpu_idle.read_text(encoding="utf-8").strip() == "1":
            return True
        cpu_max = cg / "cpu.max"
        if cpu_max.is_file() and not cpu_max.read_text(encoding="utf-8").strip().startswith("max"):
            return True
        mem_max = cg / "memory.max"
        if mem_max.is_file() and mem_max.read_text(encoding="utf-8").strip() != "max":
            return True
    except OSError:
        return False
    return False


def _idle_scope_available() -> bool:
    import shutil
    import subprocess
    if not shutil.which("systemd-run"):
        return False
    try:  # needs a user manager and systemd >= 252 for CPUWeight=idle
        return subprocess.run([*_IDLE_SCOPE, "--", "true"], capture_output=True,
                              timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _cfg():
    from voiceio import config
    return config.load()


def _run_spec(run: Path, *, strict: bool = True) -> str | None:
    from voiceio.learn.train import run_model_spec
    return run_model_spec(run, strict=strict)


def _whisper_unused() -> str:
    """Why a local Whisper fine-tune does nothing right now, or ""."""
    from voiceio.core.decoders.catalog import is_cohere, is_parakeet, is_whisper
    active = _cfg().model.name
    if is_whisper(active):
        return ""
    if is_cohere(active):
        return (f"dictation decodes with {active}: a Whisper fine-tune isn't used; "
                "`voiceio learn maintain` retrains the Cohere model instead")
    if is_parakeet(active):
        return (f"dictation decodes with {active}: a Whisper fine-tune isn't used; "
                "`voiceio learn maintain` retrains the Parakeet model instead")
    return (f"dictation decodes with {active}, not Whisper: a Whisper fine-tune "
            "isn't used unless you switch back (voiceio learn promote RUN)")


def _retrain_base(learn_cfg) -> str | None:
    """What `maintain` fine-tunes: the stock Cohere or Parakeet model dictation
    uses (a fine-tune's train.json names it: every retrain starts from the stock
    model, as Whisper's does), else `[learn] base` while Whisper dictates.
    None when dictation uses none of them."""
    from voiceio.core.decoders.catalog import info, is_cohere, is_parakeet, training_base
    active = _cfg().model.name
    if is_cohere(active):
        if info(active) is not None:
            return active
        train_json = Path(active.removeprefix("cohere:")).expanduser().parent / "train.json"
        with contextlib.suppress(OSError, ValueError):
            meta = json.loads(train_json.read_text(encoding="utf-8"))
            return meta.get("base") or meta.get("base_id") or "cohere-transcribe-2.0-nano"
        return "cohere-transcribe-2.0-nano"
    if not is_parakeet(active):
        return None if _whisper_unused() else learn_cfg.base
    return training_base(active)


# Checked texts a Cohere model learns from: with 25 it wrote more like the texts
# it was given for 9 of 12 public speakers.
_CHECKED_ENOUGH = 25


def _checked_only(base: str | None) -> bool:
    """Whether scheduled training of `base` learns only from texts the user
    checked. Cohere's own errors are fewer than the labeling model's: taught its
    texts, the model got worse for 9 of 12 public speakers. Taught correct ones,
    it came to write like them (false starts and all) and heard no better."""
    from voiceio.learn import cohere
    return base is not None and cohere.is_cohere_base(base)


def learns_from_checked() -> bool:
    return _checked_only(_retrain_base(_cfg().learn))


def _clips_needed(learn_cfg, base: str | None) -> int:
    """New recordings a scheduled run waits for before it trains `base`."""
    return min(learn_cfg.min_new, _CHECKED_ENOUGH) if _checked_only(base) else learn_cfg.min_new


def _new_checked() -> int:
    last = store.latest_checked_dataset()
    return len(store.checked_clips() - (store.dataset_clips(last) if last else set()))


def _enough_checked(have: int, need: int) -> bool:
    """Whether to train on the checked texts now. If not, say what is missing:
    in a notification once, as a scheduled run has no other way."""
    import collections

    from voiceio import config, feedback
    from voiceio.learn import evaluate, metrics
    labels = store.load_labels()
    kept = collections.Counter(store.split_of(c.audio) for c in store.clips()
                               if c.audio in labels and metrics.words(labels[c.audio].text))
    if kept["test"] < evaluate.MIN_EVAL_CLIPS:
        # Trained now, the model could not be compared, and the texts would be used up.
        print(f"{kept['test']} recordings to test a new model on; it waits for {evaluate.MIN_EVAL_CLIPS}")
        return False
    if have >= need:
        return True
    print(f"{have} of {need} texts checked; it learns only from those: voiceio learn review --web")
    asked = store.learn_dir() / "asked-to-check"
    if kept["train"] >= need and not asked.exists():
        feedback.notify("VoiceIO: weekly learning needs your corrections",
                        f"It trains on texts you corrected, {need - have} more to go: "
                        "voiceio learn review --web", urgent=True)
        config.secure_write(asked, "")
    return False


def _train_accelerator() -> bool:
    """CUDA (an NVIDIA GPU) or Apple MPS (Apple silicon), asked of the OS:
    voiceio's own Python need not have torch."""
    import platform
    import sys

    from voiceio.platform import nvidia_gpu_present
    return nvidia_gpu_present() or (sys.platform == "darwin" and platform.machine() == "arm64")


def _training_python() -> str:
    """The interpreter that fine-tunes Parakeet (`[learn] python`)."""
    import sys
    return os.path.expanduser(_cfg().learn.python) or sys.executable


def _missing_train_deps(base: str) -> tuple[list[str], str]:
    """(packages fine-tuning `base` lacks, how to install them)."""
    from voiceio.learn import parakeet, train
    if parakeet.is_parakeet_base(base):
        python = _training_python()
        return parakeet.missing_parakeet_deps(python), (
            f"install them in an environment of their own ({parakeet.PARAKEET_HINT}) and point "
            f"[learn] python at it: voiceio config set learn.python /path/to/venv/bin/python "
            f"(now {python})")
    return train.missing_train_deps(), train.train_hint()


def retrain_blocker(learn_cfg=None) -> str:
    """Why scheduled learning would only label clips on this machine, or ""."""
    from voiceio.learn import parakeet
    base = _retrain_base(learn_cfg or _cfg().learn)
    if base is None:
        # Labels still pay off (evals, a later switch back); nightly training
        # of a model dictation doesn't use would only burn the CPU.
        return f"not retraining — {_whisper_unused()}. `voiceio learn train` trains anyway."
    if parakeet.is_parakeet_base(base) and not _cfg().learn.python and not _train_accelerator():
        # A CPU fine-tune of a 600M model would hold the machine for hours.
        return (f"not retraining {base}: no CUDA GPU or Apple MPS here. Set [learn] python "
                "to fine-tune anyway; `voiceio learn train` trains now.")
    if _is_whisper_base(base) and _cfg().model.language == "auto":
        return ("fine-tuning Whisper needs one language: set yours with "
                "`voiceio config set model.language es`")
    missing, hint = _missing_train_deps(base)
    if missing:
        return f"fine-tuning {base} needs {', '.join(missing)}: {hint}"
    return ""


def _is_whisper_base(base: str) -> bool:
    from voiceio.learn import cohere, parakeet
    return not parakeet.is_parakeet_base(base) and not cohere.is_cohere_base(base)


def _vocabulary() -> list[str]:
    from voiceio.vocabulary import VocabularyLoader
    return VocabularyLoader(_cfg().model).get_all()


def _models_dir() -> Path:
    return store.learn_dir() / "models"


# ── commands ─────────────────────────────────────────────────────────────

def cmd_status(args: argparse.Namespace) -> None:
    clips = list(store.clips())
    labels = store.load_labels()
    hours = sum(c.duration for c in clips) / 3600
    human = sum(1 for c in clips if c.audio in labels and labels[c.audio].reviewed)
    teacher = sum(1 for c in clips if c.audio in labels) - human
    import collections
    by_source = collections.Counter(c.source for c in clips)
    print(f"captured   {len(clips)} clips with audio ({hours:.1f} h): "
          + ", ".join(f"{n} {s}" for s, n in by_source.most_common()))
    print(f"labeled    {teacher} by teacher, {human} reviewed by you")
    learn_cfg = _cfg().learn
    base = _retrain_base(learn_cfg)
    checked, have, need = _checked_only(base), _new_checked(), _clips_needed(learn_cfg, base)
    if checked:
        print(f"checked    {have} new texts; it learns from those alone, once there are {need}")
    ds = store.latest_dataset()
    if ds:
        m = json.loads((ds / "manifest.json").read_text())
        print(f"dataset    {m['version']}: " + ", ".join(
            f"{s} {m['counts'][s]} ({m['hours'][s]} h)" for s in store.SPLITS))
    from voiceio.learn import augment
    synth = augment.augment_dir() / "manifest.jsonl"
    if synth.exists():
        print(f"synthetic  {len(synth.read_text().splitlines())} clips")
    runs = sorted(p.name for p in _models_dir().glob("*") if _run_spec(p, strict=False)) \
        if _models_dir().exists() else []
    if runs:
        print(f"models     {', '.join(runs)}")
    active = _cfg().model.name
    print(f"active     {active}")
    if unused := _whisper_unused():
        print(f"note       {unused}")
    print(f"nightly    {_schedule_state()}")
    promotable = _print_scores(ds, active, runs) if ds else None
    from voiceio.learn import testset
    if promotable:
        nxt = f"promote {promotable}"
    elif runs and ds and any(not row["checked"] for row in testset.rows(ds)):
        nxt = "review --test    (until then nobody can say whether a new model is better)"
    elif waiting := _waiting_run(ds, active, runs):
        nxt = f"promote {waiting}    (compares it with your current model first)"
    else:
        nxt = ("label" if teacher + human < len(clips) else
               "review --web" if checked and have < need else "maintain" if checked else
               "review" if human == 0 else "build" if not ds else "eval / train")
    print(f"\nnext: voiceio learn {nxt}")


def cmd_report(args: argparse.Namespace) -> None:
    from voiceio.learn import summary
    data = summary.build()
    print(summary.to_json(data) if args.json else summary.format_text(data))


def _waiting_run(ds: Path | None, active: str, runs: list[str]) -> str | None:
    """The newest model of `ds` that was never compared on its present texts."""
    from voiceio.core.decoders.catalog import runtime_of
    from voiceio.learn import switching
    for name in reversed(runs if ds else []):
        spec = _run_spec(_models_dir() / name, strict=False)
        if (name.startswith(f"{ds.name}-") and spec and not switching.same(spec, active)
                and runtime_of(spec) == runtime_of(active)):
            return name if _scored(spec, ds, complete=True) is None else None
    return None


def _print_scores(ds: Path, active: str, runs: list[str]) -> str | None:
    """Scores on `ds` for the active model and each fine-tune; returns the
    same-runtime run that beats the active model on everything, if any."""
    from voiceio.core.decoders.catalog import runtime_of
    from voiceio.learn import evaluate, testset
    texts = testset.texts_id(testset.rows(ds))      # scores against older ones prove nothing
    active_rt = runtime_of(active)
    current = _scored(active, ds)
    run_specs = [(run, _run_spec(_models_dir() / run, strict=False)) for run in runs]
    rows = [(active + " (active)", active, current)] + [
        (run, spec, _scored(spec, ds) if spec else None)
        for run, spec in run_specs
    ]
    if not any(r for _, _, r in rows):
        return None
    print(f"\nscores on {ds.name} test clips:")
    best = None
    for name, spec, r in rows:
        if r is None:
            print(f"  {name:<34} not evaluated — voiceio learn eval --model {spec or '…'}")
            continue
        print(f"  {name:<34} WER {r['wer']:.1%}  vocab {r['term_recall']:.0%}  "
              f"loops {r['repetitions']}  [{r.get('gold', 0)}/{r['clips']} human-verified]")
        if (current and r is not current and spec and runtime_of(spec) == active_rt
                and not r.get("unchecked", 0) and r.get("texts") == texts and evaluate.promotion_verdict(r, current)[0]):
            if best is None or r["wer"] < best[1]["wer"]:
                best = (name, r)
    return best[0] if best else None


def cmd_clean(args: argparse.Namespace) -> None:
    from voiceio.learn.clean import clean
    for r in clean(apply=args.apply):
        verb = "removed" if args.apply else "would remove"
        detail = ", ".join(f"{n} {why}" for why, n in r.reasons.items()) or "nothing"
        print(f"{r.path.name}: {verb} {r.removed}/{r.total} ({detail})")
    if not args.apply:
        print("\ndry run — re-run with --apply to rewrite (backups are kept)")


def cmd_import(args: argparse.Namespace) -> None:
    import re

    from voiceio.learn import importer
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.source):
        raise SystemExit("--source: letters, digits, - and _ only")
    r = importer.import_dir(args.folder, args.source)
    print(f"imported {r.added} clips ({r.seconds / 3600:.2f} h) as '{args.source}'"
          f"; {r.duplicate} already imported, {r.rejected} unreadable or out of range")
    if r.added:
        print("next: voiceio learn label")


def cmd_label(args: argparse.Namespace) -> None:
    _yield_cpu()
    from voiceio.learn.teacher import DEFAULT_TEACHER, WhisperTeacher, label_clips
    cfg = _cfg()
    name = args.teacher or DEFAULT_TEACHER
    print(f"Loading teacher {name}…", flush=True)
    teacher = WhisperTeacher(name, vocabulary=_vocabulary(), language=cfg.model.language,
                             device="cpu" if cfg.model.device == "cpu" else "auto",
                             threads=cfg.learn.threads)
    clips = sorted(store.clips(), key=lambda c: c.duration)
    t0 = time.monotonic()

    def progress(n, clip, secs):
        print(f"  [{n}] {clip.audio} {clip.duration:.0f}s audio in {secs:.0f}s", flush=True)

    n = label_clips(clips, teacher, relabel=args.relabel, limit=args.limit, progress=progress)
    print(f"labeled {n} clips in {time.monotonic() - t0:.0f}s")


def cmd_review(args: argparse.Namespace) -> None:
    if getattr(args, "web", False):
        from voiceio.learn import web_review
        web_review.serve(
            test_only=args.test,
            for_training=learns_from_checked(),
            limit=args.limit,
            port=getattr(args, "port", 0),
            open_browser=not getattr(args, "no_open", False),
        )
        return
    from voiceio.learn import review
    from voiceio.learn.teacher import load_wav

    clips, labels = list(store.clips()), store.load_labels()
    if args.test:
        items = review.queue_all([c for c in clips if store.split_of(c.audio) == "test"], labels)
    else:
        pick = review.queue_training if learns_from_checked() else review.queue
        items = pick(clips, labels, _vocabulary())
    if args.limit:
        items = items[:args.limit]
    if not items:
        print("Nothing to review.")
        return
    try:
        from voiceio.tts.player import TTSPlayer
        player = TTSPlayer()
    except Exception:  # noqa: BLE001 — review works without audio
        player = None
    print(f"{len(items)} segments to review. Enter = keep, type a correction, "
          f"{review.NOTHING_SAID!r} = nothing was said, 'p' = replay, 'q' = stop.\n")
    audio_cache: dict[str, object] = {}

    def ask(it: review.Item) -> str | None:
        seg = it.label.segments[it.index]
        print(f"── {it.clip.audio} {seg.start:.1f}-{seg.end:.1f}s  ({it.reason})")
        print(f"   teacher: {seg.text}")
        live = review.live_span(seg.text, it.clip.raw) if it.clip.raw else None
        if live:
            print(f"   live:    {live}")
        while True:
            if player is not None:
                if it.clip.audio not in audio_cache:
                    audio_cache.clear()
                    audio_cache[it.clip.audio] = load_wav(it.clip.path)
                a = audio_cache[it.clip.audio][int(seg.start * 16000):int(seg.end * 16000)]
                player.play((a * 32767).astype("int16"), 16000)
            answer = input("   > ").strip()
            if answer == "q":
                return None
            if answer != "p":
                return answer or seg.text

    saved = review.run(items, ask=ask,
                       save=lambda clip, segs: store.add_label(clip.audio, segs, "human"))
    print(f"\nsaved {saved} reviewed clips")


def cmd_augment(args: argparse.Namespace) -> None:
    _yield_cpu()
    from voiceio import tts
    from voiceio.learn import augment
    cfg = _cfg()
    engine = tts.select(cfg.tts, allow_network=False)
    if engine is None:
        raise SystemExit("no local TTS engine (install piper-tts or espeak-ng)")
    # Rarest words first: common words need no help.
    from voiceio.wordfreq import is_common
    terms = [t for t in _vocabulary() if not is_common(t, cfg.model.language)][:args.terms]
    n = augment.synthesize(terms, engine, per_term=args.per_term,
                           progress=lambda term, n: print(f"  {term}: {n} clips", flush=True))
    print(f"synthesized {n} clips with {engine.name}")


def cmd_build(args: argparse.Namespace) -> None:
    out = store.build_dataset(reviewed_only=args.reviewed_only)
    m = json.loads((out / "manifest.json").read_text())
    print(f"built {m['version']}: " + ", ".join(
        f"{s} {m['counts'][s]} ({m['hours'][s]} h)" for s in store.SPLITS))


def cmd_eval(args: argparse.Namespace) -> None:
    if args.pipeline:
        return _eval_pipeline()
    if not args.streaming:  # streaming measures latency: run at dictation priority
        _yield_cpu()
    ds = store.learn_dir() / "datasets" / args.dataset if args.dataset else store.latest_dataset()
    if ds is None or not ds.exists():
        raise SystemExit("no dataset — run `voiceio learn build` first")
    _run_eval(args.model, ds, limit=args.limit, streaming=args.streaming, lanes=args.lanes,
              freeze=args.freeze, speed=args.speed, beam=args.beam)


def _run_eval(model: str | None, ds: Path, *, limit: int | None = None,
              streaming: bool = False, lanes: int | None = None,
              freeze: float | None = None, speed: float = 1.0, beam: int | None = None):
    """Score `model` (default: the configured one) on `ds`; print and save."""
    from voiceio.core.bias import BiasProvider
    from voiceio.core.decoders import build_decoder
    from voiceio.learn import evaluate
    from voiceio.vocabulary import VocabularyLoader
    cfg = _cfg()
    if model:
        cfg.model.name = model
    if beam:
        cfg.model.beam_size = beam
    print(f"Loading {cfg.model.name}…", flush=True)
    # Offline scoring needs one lane; streaming mirrors the live setup.
    try:
        decoder = build_decoder(cfg.model, lanes=lanes if lanes is not None else
                                (None if streaming else 1))
    except Exception as e:
        raise CannotLoad(f"{type(e).__name__}: {e}") from e
    try:
        bias = BiasProvider(VocabularyLoader(cfg.model)).bias_for(decoder.capabilities)
        result = evaluate.evaluate(
            decoder, ds, bias=bias, terms=_vocabulary(), limit=limit, streaming=streaming,
            freeze_secs=cfg.output.streaming_freeze_secs if freeze is None else freeze,
            speed=speed)
    finally:
        decoder.close()
    print(result.summary())
    print(f"saved {evaluate.save(result, cfg.model.name)}")
    return result


def _scored(model: str, ds: Path, *, complete: bool = False) -> dict | None:
    """The saved scores of `model` on `ds`. `complete`: fit to promote on, so
    every test clip, decoded the way dictation decodes now."""
    from voiceio.learn import evaluate
    m = _cfg().model
    return evaluate.latest(model, ds.name, beam=m.beam_size,
                           decoding=m.decoding if complete else None, complete=complete,
                           vocabulary=evaluate.terms_id(_vocabulary()) if complete else "")


def _live_hotwords() -> str:
    """The hotword string dictation prepends to every decode right now."""
    from voiceio.core.bias import BiasProvider
    from voiceio.core.decoders.faster_whisper import Transcriber
    from voiceio.vocabulary import VocabularyLoader
    model = _cfg().model
    return BiasProvider(VocabularyLoader(model)).bias_for(Transcriber.capabilities).hotwords or ""


def _eval_pipeline() -> None:
    from voiceio.commands import CommandProcessor
    from voiceio.core.pipeline import Pipeline
    from voiceio.corrections import CorrectionDict
    from voiceio.learn import evaluate
    from voiceio.vocabulary import VocabularyLoader
    cfg = _cfg()
    pipeline = Pipeline.from_config(cfg, corrections=CorrectionDict(),
                                    vocabulary=VocabularyLoader(cfg.model),
                                    commands=CommandProcessor(), prefix=False)
    audit = evaluate.pipeline_audit(store.clips(), store.load_labels(), pipeline)
    print(audit.summary())
    if not any(lab.reviewed for lab in store.load_labels().values()):
        print("References are teacher transcripts: a stage that deletes fillers on purpose "
              "scores as \"further\".")


def cmd_train(args: argparse.Namespace) -> None:
    _yield_cpu()
    from voiceio.core.decoders.catalog import training_base
    from voiceio.learn.cohere import is_cohere_base
    from voiceio.learn.parakeet import ParakeetTrainConfig, is_parakeet_base
    base = args.base or "small"
    if (trainable := training_base(base)) != base:
        raise SystemExit(f"{base} is published without the NeMo files training needs: "
                         f"use --base {trainable}, the model it was made from")
    parakeet = is_parakeet_base(base)
    cohere = is_cohere_base(base)
    if not parakeet and not cohere and (unused := _whisper_unused()):
        print(f"note: {unused}")
    ds = store.latest_dataset()
    if ds is None:
        raise SystemExit("no dataset — run `voiceio learn build` first")
    epochs = args.epochs if args.epochs is not None else (
        ParakeetTrainConfig.epochs if parakeet else (None if cohere else 4))
    from voiceio.learn import switching
    try:
        with switching.locked("training"):
            run = _train(ds, base=base, epochs=epochs, synthetic_share=args.synthetic_share,
                         full=args.full, remote=args.remote,
                         colab=getattr(args, "colab", False),
                         colab_gpu=getattr(args, "colab_gpu", "T4"),
                         lora_r=getattr(args, "lora_r", None),
                         device_augment=not getattr(args, "no_device_augment", False))
    except switching.Busy:
        raise SystemExit("`voiceio learn` is already training; stop it with `voiceio learn stop`") from None
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    if run is not None:
        spec = _run_spec(run) or str(run / "ct2")
        print(f"\ntrained {run.name}\nnext: voiceio learn eval --model {spec}"
              f"  (compare with the current model, then `voiceio learn promote {run.name}`)")


def _train_language() -> str:
    """The language a fine-tune is trained under: the one dictation decodes
    with. "auto" has no single answer, so it has to be set first."""
    lang = _cfg().model.language or "en"
    if lang == "auto":
        raise SystemExit("Fine-tuning needs one language: set it with "
                         "`voiceio config set model.language es` (your dictation language).")
    return lang


def _export_dir(ds: Path) -> Path:
    return store.learn_dir() / "exports" / ds.name


def _exported(ds: Path) -> bool:
    """Whether every window of `ds` has its copy: training then no longer
    needs the recordings."""
    from voiceio.learn.train import HOTWORDS_FILE
    return all((_export_dir(ds) / f).exists() for f in ("train.jsonl", "dev.jsonl", HOTWORDS_FILE))


def _runs_of(ds: Path, base: str) -> list[Path]:
    """Run dirs that fine-tuned `base` on `ds`, oldest first."""
    import re
    pattern = re.compile(rf"{re.escape(ds.name)}-{re.escape(Path(base).name)}-\d{{8}}-\d{{4}}")
    root = _models_dir()
    return sorted(p for p in root.glob(f"{ds.name}-*") if pattern.fullmatch(p.name)) \
        if root.exists() else []


def _finished(run: Path) -> bool:
    return _run_spec(run) is not None


def _finished_run(ds: Path, base: str) -> Path | None:
    return next((r for r in reversed(_runs_of(ds, base)) if _finished(r)), None)


def _train(ds: Path, *, base: str = "small", epochs: int | None = 4, synthetic_share: float = 0.3,
           full: bool = False, remote: bool = False, colab: bool = False, colab_gpu: str = "T4",
           lora_r: int | None = None, device_augment: bool = True, mark: str = "") -> Path | None:
    """Export `ds` and fine-tune on it; returns the run dir (None for --remote).
    An interrupted run of the same dataset and base carries on where it was.
    `epochs` None (Cohere only): what suits the amount of speech.
    `mark`: a file to leave in every folder made here (see _tidy)."""
    from voiceio.learn import augment, cohere, parakeet, switching, train
    is_pk = parakeet.is_parakeet_base(base)
    is_coh = cohere.is_cohere_base(base)
    folder = _export_dir(ds)
    unfinished = [r for r in _runs_of(ds, base) if not _finished(r)]
    run = unfinished[-1] if unfinished and not remote else None
    if not mark:    # yours from here on, whoever began it
        for made in (folder, run):
            if made is not None:
                (made / switching.SCHEDULED).unlink(missing_ok=True)
    if run is not None and _exported(ds):
        again = is_pk and full      # keeps nothing to carry on from (parakeet.train)
        print(f"{'starting' if again else 'resuming'} {run.name} (windows exported before)")
    else:
        real = len(store.read_split(ds, "train"))
        synth = augment.rows(max_share=synthetic_share, real_rows=real)
        if mark and not folder.exists():
            folder.mkdir(parents=True)
            (folder / mark).touch()
        counts = train.export(ds, folder, extra_train_rows=synth, hotwords=_live_hotwords())
        print(f"exported {counts} windows ({len(synth)} synthetic) to {folder}")
    # A Hugging Face id or path names the run by its last part: one directory.
    if run is None:
        now = time.time()
        while (run := _models_dir() / (f"{ds.name}-{Path(base).name}-"
                                       + time.strftime('%Y%m%d-%H%M', time.localtime(now)))).exists():
            now += 60       # a finished model is never written over
        if mark:
            run.mkdir(parents=True)
            (run / mark).touch()
    if is_pk:
        r_val = 0 if full else (parakeet.ParakeetTrainConfig.lora_r if lora_r is None else lora_r)
        if remote:
            print("\n" + parakeet.remote_recipe(folder, run, base, lora_r=r_val, epochs=epochs))
            return None
        missing, hint = _missing_train_deps(base)
        if missing:
            raise SystemExit(f"Parakeet fine-tuning needs {', '.join(missing)}: {hint}\n"
                             f"(or export for a GPU box with: voiceio learn train --base {base} --remote)")
        lr_val = 1e-5 if r_val == 0 else parakeet.ParakeetTrainConfig.lr
        cfg = parakeet.ParakeetTrainConfig(
            base=base, epochs=epochs, lr=lr_val, lora_r=r_val, lora_alpha=max(r_val * 2, 16),
            device_augment=device_augment)
        # Its own process, in the training interpreter: the dictation install
        # needs no NeMo, and the GPU memory is free again before the evals.
        import subprocess
        code = subprocess.run(parakeet.train_command(_training_python(), folder, run, cfg)).returncode
        if code:
            raise RuntimeError(f"Parakeet training exited with {code}")
        return run
    if is_coh:
        if remote:
            print("\n" + cohere.remote_recipe(folder, run, base))
            return None
        r_val = (64 if colab else cohere.CohereTrainConfig.lora_r) if lora_r is None else lora_r
        lang = _cfg().model.language or "en"
        few = not colab and len(store.read_split(ds, "train")) < cohere.FEW_CLIPS
        default = cohere.CohereTrainConfig
        cfg = cohere.CohereTrainConfig(
            base=base,
            epochs=epochs or (cohere.FEW_EPOCHS if few else default.epochs),
            grad_accum=cohere.FEW_GRAD_ACCUM if few else default.grad_accum,
            lora_r=r_val,
            lora_alpha=max(r_val * 2, 16),
            language="en" if lang == "auto" else lang,
            decoder_only=False if (full or colab) else None,
            device_augment=device_augment,
            threads=_cfg().learn.threads,
        )
        if colab:
            from voiceio.learn.colab import train_on_colab
            return train_on_colab(folder, run, cfg, gpu=colab_gpu)
        train.require_train_deps()
        cohere.train(folder, run, cfg)
        return run
    if remote:
        print("\n" + train.remote_recipe(folder, run, base))
        return None
    train.require_train_deps()
    hotwords = (folder / train.HOTWORDS_FILE).read_text(encoding="utf-8")
    # The language token the model is trained under must be the one it decodes
    # with: training a Spanish voice under "en" taught it the wrong prompt.
    hf = train.train(folder, run, train.TrainConfig(
        base=base, epochs=epochs, decoder_only=False if full else None, hotwords=hotwords,
        language=_train_language(), threads=_cfg().learn.threads))
    train.convert(hf, run / "ct2")
    train.discard_resume_state(run)
    shutil.rmtree(hf, ignore_errors=True)   # a gigabyte nothing reads again
    return run


# A dataset `maintain` built and has not finished with (trained, scored,
# decided): a stopped run picks it up again instead of waiting for min_new
# more clips past it.
def _pending_path() -> Path:
    return store.learn_dir() / "maintain-pending.json"


def _pending() -> dict:
    try:
        found = json.loads(_pending_path().read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _pending_dataset() -> Path | None:
    name = _pending().get("dataset")
    if not isinstance(name, str):
        return None
    ds = store.learn_dir() / "datasets" / name
    if not (ds / "manifest.json").exists():
        _set_pending(None)
        return None
    return ds


def _pending_retried() -> bool:
    """Whether the pending dataset had its second chance after failed decodes
    (one only: a clip that never decodes must not hold up learning for good)."""
    return bool(_pending().get("retried"))


def _set_pending(ds: Path | None, **notes: bool | int) -> None:
    """`notes`: `retried`, `not_loaded`, `damaged`; the dataset's earlier ones stay."""
    path = _pending_path()
    if ds is None:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(path.name + ".tmp")
    earlier = _pending()
    if earlier.get("dataset") != ds.name:
        earlier = {}
    tmp.write_text(json.dumps(earlier | {"dataset": ds.name} | notes) + "\n")
    os.replace(tmp, path)


_KEEP_RUNS = 3


def _on_disk(path: Path) -> int:
    """Bytes really used: the encoder cache is a sparse file."""
    return sum(p.stat().st_blocks * 512 for p in path.rglob("*") if p.is_file())


def _no_room(ds: Path, base: str) -> str:
    """Why training on `ds` would leave the disk too full, or ""."""
    from voiceio.learn.parakeet import is_parakeet_base
    from voiceio.retention import _free_gb
    rows = store.read_split(ds, "train") + store.read_split(ds, "dev")
    secs = sum(r["end"] - r["start"] for r in rows)
    need = 1.4 * 32000 * secs           # a copy of the audio, synthetic too
    if _is_whisper_base(base):
        size = 3 if "medium" in base or "large" in base else 1
        need += 2e9 * size                  # the model, twice
        if not _train_accelerator():        # what the encoder makes of every window
            need += 3e6 * size * len(rows)
    else:
        # Cohere: and what its encoder makes of the audio (12.5 x 768 numbers a second).
        need += 4e9 if is_parakeet_base(base) else 1e9 + 1.4 * 40e3 * secs
    need -= sum(_on_disk(p) for p in (store.learn_dir() / "exports" / ds.name,
                                      *(r for r in _runs_of(ds, base)[-1:] if not _finished(r))))
    need_gb = max(0, need) / 1024**3
    free, floor = _free_gb(store.learn_dir()), _cfg().data.min_free_gb
    if free - need_gb >= floor:
        return ""
    return (f"training needs {need_gb:.1f} GB for a while and leaves {floor:g} GB free; "
            f"this disk has {free:.1f} GB")


def _in_use(run: Path) -> bool:
    """Whether the config or an earlier switch names a model in `run`."""
    from voiceio.learn import switching
    cfg = _cfg()
    names = [cfg.model.name, cfg.learn.base, cfg.learn.teacher,
             *(row[k] for row in switching.history() for k in ("from", "to"))]
    folders = [f for f in map(switching.folder_of, filter(None, names)) if f]
    return any(f.is_relative_to(run.resolve()) for f in folders)


def _tidy(keep: Path | None = None) -> None:
    """Delete what scheduled runs left behind: copied audio, half-done work, and
    models older than the last three that were never in use. Without this every
    week adds gigabytes. `keep`: the dataset still being worked on. Hold both
    locks: nothing is trained or switched to meanwhile."""
    from voiceio.learn import train
    from voiceio.learn.switching import SCHEDULED
    from voiceio.learn.train import run_model_spec

    def ours(folder: Path) -> list[Path]:
        return sorted((d for d in folder.glob("*") if (d / SCHEDULED).exists()),
                      key=lambda d: (d / SCHEDULED).stat().st_mtime)
    for folder in ours(store.learn_dir() / "exports"):
        if keep is None or folder.name != keep.name:
            shutil.rmtree(folder, ignore_errors=True)
    finished = []
    for run in ours(_models_dir()):
        if _in_use(run):
            if run_model_spec(run):
                train.discard_resume_state(run)
            continue
        if run_model_spec(run) and not run.name.endswith("-broken"):
            finished.append(run)
            train.discard_resume_state(run)
            shutil.rmtree(run / "hf", ignore_errors=True)
        elif keep is None or not run.name.startswith(f"{keep.name}-"):
            shutil.rmtree(run, ignore_errors=True)
    for run in finished[:-_KEEP_RUNS]:
        shutil.rmtree(run, ignore_errors=True)
        print(f"deleted the older model {run.name}, which was never used")


class CannotLoad(Exception):
    """The model itself doesn't load (as opposed to: scoring it failed)."""


def cmd_maintain(args: argparse.Namespace) -> None:
    """Label what's new; once enough has piled up, rebuild, retrain and say
    whether the result beats the current model. Never promotes by itself.

    With --when-idle this process only watches: the work runs in a child
    that is stopped the moment you're back and started again (it resumes)
    once you're away (voiceio.learn.quiet)."""
    _yield_cpu()
    from voiceio.learn import lastrun, quiet
    if os.environ.get(quiet.WORKER_ENV) == "1":   # a --when-idle worker: the parent records
        _maintain(args, _maintain_settings(args))
        return
    with lastrun.recording():   # what `learn report` says about the last run
        _maintain_recorded(args)


def _maintain_recorded(args: argparse.Namespace) -> None:
    from voiceio.learn import quiet
    learn_cfg = _maintain_settings(args)
    if getattr(args, "when_idle", False):
        from voiceio.config import private_dir
        private_dir(store.learn_dir())
        code = quiet.run_while_away(
            quiet.worker_argv(), max_load=learn_cfg.max_load,
            away_minutes=learn_cfg.away_minutes, wait_hours=learn_cfg.wait_hours,
            threads=learn_cfg.threads, hold_file=store.learn_dir() / "maintain.hold")
        if code:
            raise SystemExit(code)
        return
    _maintain(args, learn_cfg)


def _maintain(args: argparse.Namespace, learn_cfg) -> None:
    from voiceio import service
    from voiceio.learn import switching
    try:
        with switching.locked("training"):
            with switching.locked("switch", wait=30):
                undone = switching.recover()
            if undone:
                print(f"the last run was stopped while it switched to {undone['to']}: undone")
                if service.is_installed():
                    service.restart_when_idle()
            switched = _learn(args, learn_cfg)
            with switching.locked("switch", wait=30):
                _tidy(keep=_pending_dataset())
    except switching.Busy as busy:
        print(f"not now: `voiceio learn` is already {_BUSY[str(busy)]}")
        return
    if switched:
        _on_promote(switched)       # up to an hour: after the restart, and nothing waits for it


_BUSY = {"training": "training", "switch": "switching models"}


def _learn(args: argparse.Namespace, learn_cfg) -> str | None:
    """One run's work. Returns the model it switched dictation to, if any."""
    from voiceio import feedback
    from voiceio.learn import evaluate, lastrun, quiet, switching
    if not os.environ.get(quiet.RESUMED_ENV):
        _announce_learning(_clips_needed(learn_cfg, _retrain_base(learn_cfg)))
    cmd_label(argparse.Namespace(teacher=learn_cfg.teacher or None, limit=None, relabel=False))
    base = _retrain_base(learn_cfg)
    checked, need = _checked_only(base), _clips_needed(learn_cfg, base)
    if blocker := retrain_blocker(learn_cfg):
        # Labeling alone is worth it. Exit 0: a nightly timer must not fail
        # every night over an optional install or a missing GPU.
        print(f"labeled; {blocker}")
        return None
    ds = _pending_dataset()
    started = ds is not None and _finished_run(ds, base) is None
    if started and store.reviewed_only(ds) != checked:
        # Left by an older voiceio, or you dictate with another kind of model now.
        print(f"not finishing {ds.name}: {base} learns from other texts")
        _set_pending(None)
        ds, started = None, False
    if started and not _exported(ds) and store.missing_audio(ds):
        if checked and not _enough_checked(len(store.checked_clips()), need):
            return None
        print(f"some recordings of {ds.name} were deleted since: building it again without them")
        ds = store.build_dataset(reviewed_only=checked)
        _set_pending(ds)
    elif ds is not None:
        print(f"carrying on with {ds.name}, which a stopped run had not finished")
    elif checked:
        new = _new_checked()
        if not _enough_checked(new, need):
            return None
        ds = store.build_dataset(reviewed_only=True)
        _set_pending(ds)
        print(f"built {ds.name} ({new} newly checked texts)")
    else:
        labels = store.load_labels()
        labeled = {c.audio for c in store.clips() if c.audio in labels}
        latest = store.latest_dataset()
        new = len(labeled - store.dataset_clips(latest)) if latest else len(labeled)
        if new < need:   # the first dataset too: a handful of clips trains nothing
            since = f" since {latest.name}" if latest else ""
            print(f"{new} new labeled clips{since}; retraining waits for {need}.")
            return None
        ds = store.build_dataset()
        _set_pending(ds)
        print(f"built {ds.name} ({new} new clips)")
    run = _finished_run(ds, base)
    if run is None:
        with switching.locked("switch", wait=30):
            _tidy(keep=ds)      # what earlier runs left, before asking for room
        if full := _no_room(ds, base):
            print(f"not retraining: {full}")
            feedback.notify("VoiceIO can't learn: the disk is too full", full, urgent=True)
            return None
    # Scores already saved for this dataset are reused: a resumed run doesn't
    # spend its time again on evals it finished before it was stopped.
    before = _cfg().model.name
    current = _scored(before, ds, complete=True) or evaluate.as_dict(_run_eval(None, ds))
    if run is None:
        # The default leaves the number to the model and the amount of speech.
        epochs = None if checked and learn_cfg.epochs == type(learn_cfg).epochs else learn_cfg.epochs
        run = _train(ds, base=base, epochs=epochs, mark=switching.SCHEDULED)
    lastrun.mark_retrained()
    model = _run_spec(run) or str(run / "ct2")
    if switching.same(model, before):
        _set_pending(None)
        return None
    try:
        candidate = _scored(model, ds, complete=True) or evaluate.as_dict(_run_eval(model, ds))
        if current.get("texts", "") != candidate.get("texts", ""):     # you corrected some meanwhile
            current = evaluate.as_dict(_run_eval(None, ds))
    except CannotLoad as e:
        _set_aside(run, ds, e)
    with quiet.hold(), switching.locked("switch", wait=30):     # must not be torn
        failed = current.get("failures", 0) + candidate.get("failures", 0)
        if failed and not _pending_retried():
            _set_pending(ds, retried=True)
            print(f"{failed} test clips could not be decoded; the next run scores {ds.name} again")
            return None
        switched = _decide(args, run, ds, candidate, current, before)
        _set_pending(None)
        return switched


def _set_aside(run: Path, ds: Path, why: Exception) -> None:
    """A model that doesn't load: try it again next time (memory may have been
    short), then train it once more, then let the dataset go.
    Only one that a scheduled run made and nobody uses is moved out of the way."""
    from voiceio.learn import switching
    if not _pending().get("not_loaded"):
        _set_pending(ds, not_loaded=True)
        raise SystemExit(f"{run.name} did not load ({why}); the next run tries it again")
    with switching.locked("switch", wait=30):
        again = (not _pending().get("damaged") and (run / switching.SCHEDULED).exists()
                 and not _in_use(run))
        if again:
            os.replace(run, run.with_name(f"{run.name}-broken"))
            _set_pending(ds, damaged=True, not_loaded=False)
        else:
            _set_pending(None)
    raise SystemExit(f"{run.name} can't be used ({why}); "
                     + ("the next run trains it again" if again else "giving up on it"))


_CHECK = "`voiceio learn review --test` (or --test --web)"


def _decide(args: argparse.Namespace, run: Path, ds: Path, candidate: dict,
            current: dict, before: str) -> str | None:
    """Report the comparison with `before`, the model that dictated; switch
    (returns the new model) or say how to."""
    from voiceio import feedback, service
    from voiceio.learn import evaluate, switching
    ok, table = evaluate.promotion_verdict(candidate, current)
    print(f"\n{before} → {run.name} on {ds.name}:\n{table}")
    unchecked = candidate.get("unchecked", 0)
    open_ = bool(unchecked) and (ok or store.reviewed_only(ds) and evaluate.checking_decides(candidate, current))
    print("not better on everything — keeping the current model" if not ok and not open_ else
          f"it may be better: check {unchecked} test texts to find out — {_CHECK}, then "
          f"`voiceio learn promote {run.name}`" if open_ else
          f"better or equal on everything — `voiceio learn promote {run.name}`")
    if not ok and not open_:
        return None
    if open_:
        feedback.notify("VoiceIO: a new model is ready to be tested",
                        f"Is it better? Listen to {unchecked} short recordings and correct their text: "
                        f"voiceio learn review --test --web. Then: voiceio learn promote {run.name}", urgent=True)
        return None
    # Often runs unattended at night: say so where it will be seen.
    doubt = ""
    if auto := getattr(args, "auto_promote", False):
        doubt = ("you undid the last switch" if switching.paused_path().exists()
                 else "you chose another model meanwhile" if not switching.same(before, switching.active())
                 else evaluate.not_sure_enough(candidate, current))
        if doubt:
            print(f"not switching by itself: {doubt}")
    if not auto or doubt:
        feedback.notify("VoiceIO: a new model is ready",
                        "Trained on your dictation, and at least as good on your test clips. "
                        f"Use it: voiceio learn promote {run.name}", urgent=True)
        return None
    spec = _run_spec(run) or str(run / "ct2")
    row = switching.switch(spec, unproven=True)
    outcome = _restart_with_new_model() if service.is_installed() else "ok"
    if outcome == "failed":
        if switching.undo(row):
            service.restart_when_idle()
            print(f"voiceio did not start with {run.name}: back to {before}")
            feedback.notify("VoiceIO kept your model",
                            "The new one did not start, so you still have the one before.", urgent=True)
        return None
    switching.proven()
    feedback.notify("VoiceIO: switched to a better model",
                    f"Trained on your dictation: {run.name}. "
                    + ("Restart voiceio to use it (a dictation was in progress). " if outcome == "busy" else "")
                    + "Undo: voiceio learn rollback", urgent=True)
    return spec


def _restart_with_new_model() -> str:
    """"ok", "busy" (a dictation went on and on) or "failed"."""
    from voiceio import service
    from voiceio.cli.servicecmd import wait_until_idle
    if not wait_until_idle():
        return "busy"
    return "ok" if service.restart_service() and _dictation_is_back() else "failed"


def _dictation_is_back(timeout: float = 180, poll: float = 1.0) -> bool:
    """Whether the restarted daemon came up: it writes its state once its
    model is loaded."""
    from voiceio import config
    from voiceio.pidlock import daemon_alive
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = config.STATE_PATH.read_text().strip()
        except OSError:
            state = ""
        if state not in ("", "error", config.STATE_STOPPING) and daemon_alive(config.PID_PATH):
            return True
        time.sleep(poll)
    return False


def _maintain_settings(args: argparse.Namespace | None = None):
    """`[learn]` with `maintain`'s flags applied, validated: an unattended run
    must fail on a bad setting with a message, not deep inside training."""
    import dataclasses
    cfg = _cfg()
    flags = {k: getattr(args, k, None) for k in ("base", "epochs", "min_new")}
    learn = dataclasses.replace(cfg.learn, **{k: v for k, v in flags.items() if v is not None})
    if not learn.base.strip():
        raise SystemExit("[learn] base must name a model to fine-tune, e.g. small")
    for key in ("epochs", "min_new"):
        if getattr(learn, key) < 1:
            raise SystemExit(f"[learn] {key} must be at least 1, not {getattr(learn, key)}")
    language = cfg.model.language
    if learn.base.endswith(".en") and language not in ("en", "auto"):
        raise SystemExit(f"[learn] base {learn.base} is English-only; [model] language is {language}")
    return learn


def _announce_learning(min_new: int) -> None:
    """Tell the user a run is starting (it takes a while and uses the CPU),
    with buttons to stop it or to learn weekly instead. Silent when there is
    nothing to do."""
    labels = store.load_labels()
    clips = [c.audio for c in store.clips()]
    to_label = sum(1 for a in clips if a not in labels)
    ds = store.latest_dataset()
    new = (_new_checked() if learns_from_checked() else
           len(set(clips) - (store.dataset_clips(ds) if ds else set())))
    retrain = new >= min_new or _pending_dataset() is not None
    if not to_label and not retrain:
        return
    from voiceio import feedback
    what = (f"Labeling {to_label} new recordings" if to_label else "") + \
        (", then retraining" if to_label and retrain else "Retraining" if retrain else "")
    feedback.notify_actions(
        "VoiceIO is learning your voice",
        f"{what}, on this computer while you're away; it stops the moment you're back.",
        {"stop": "Stop for now", "weekly": "Weekly instead"},
        _on_learning_action)


def _on_learning_action(key: str) -> None:
    import signal

    from voiceio import config, feedback, service
    if key == "weekly":
        config.set_value("learn", "every", "week")
        service.install_learn_timer(auto_promote=service.learn_timer_auto_promotes())
        feedback.notify("VoiceIO: learning weekly now",
                        f"{service.learn_schedule_summary()}. This run continues; "
                        "change it with voiceio learn schedule on --every day")
    elif key == "stop":
        # Under the timer, stop the unit so training subprocesses go too.
        if not (os.environ.get("INVOCATION_ID") and service.stop_learning()):
            os.kill(os.getpid(), signal.SIGINT)


def _schedule_state() -> str:
    from voiceio import service
    summary = service.learn_schedule_summary()
    return "off (voiceio learn schedule on)" if summary == "off" else f"on, {summary}"


def cmd_stop(args: argparse.Namespace) -> None:
    from voiceio import service
    if not service.learning_now():
        print("no learning run in progress")
    elif service.stop_learning():
        print("stopped; it runs again at the next scheduled time")
    else:
        raise SystemExit("could not stop the learning run")


def cmd_schedule(args: argparse.Namespace) -> None:
    from voiceio import config, service
    if args.at or args.every:
        learn = config.load().learn
        try:   # validate before saving: the timer is generated from these
            service.learn_calendar(args.at or learn.at, args.every or learn.every)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        for key in ("at", "every"):
            if getattr(args, key):
                config.set_value("learn", key, getattr(args, key))
        if args.state is None and service.learn_timer_enabled():   # reschedule in place
            service.install_learn_timer(auto_promote=service.learn_timer_auto_promotes())
            print(f"on, {service.learn_schedule_summary()}")
            return
    if args.state == "on":
        learn_cfg = _maintain_settings()
        base = _retrain_base(learn_cfg)
        need = _clips_needed(learn_cfg, base)
        when = (f"you've checked the text of {need}+ new ones (voiceio learn review --web)"
                if _checked_only(base) else f"{need}+ clips are new")
        if not config.load().data.retain_audio:
            print("note: [data] retain_audio is off, so there is nothing new to learn from;\n"
                  "      turn it on with: voiceio config set data.retain_audio true")
        if blocker := retrain_blocker(learn_cfg):
            print(f"note: for now it only labels new clips; {blocker}")
        if args.auto_promote:
            from voiceio.learn import switching
            switching.paused_path().unlink(missing_ok=True)
        if not service.install_learn_timer(auto_promote=args.auto_promote):
            raise SystemExit("could not load the launchd agent" if service._IS_MAC
                             else "could not enable the timer (needs systemd --user)")
        learn = config.load().learn
        print(f"on, {service.learn_schedule_summary()}: once you've been away from the computer "
              f"{learn.away_minutes:g} min (or locked the screen), on mains power and with load "
              f"per CPU ≤ {learn.max_load:g} (waiting up to {learn.wait_hours:g} h), "
              "`voiceio learn maintain` labels new dictation at idle priority, retrains once "
              f"{when} — stopping within seconds when you're back and "
              "carrying on once you're away — and "
              + ("switches to the result when it clearly wins on your held-out clips "
                 "(undo: voiceio learn rollback)." if args.auto_promote else
                 "tells you if the result is better. It never switches models by itself."))
    elif args.state == "off":
        if not service.uninstall_learn_timer():
            raise SystemExit("could not unload the learning agent; run this again")
        print("off")
    else:
        print(_schedule_state())


def cmd_promote(args: argparse.Namespace) -> None:
    from voiceio.learn import switching
    spec = _run_spec(_models_dir() / args.run)
    if spec is None:
        raise SystemExit(f"no converted model in {_models_dir() / args.run} "
                         "(expected ct2/model.bin or sherpa/*.onnx)")
    if not args.force:
        _score_both(spec)       # minutes: before the lock
    try:
        with switching.locked("switch", wait=240):
            if not args.force:
                _check_beats_current(spec)
            switching.switch(spec)
            switching.paused_path().unlink(missing_ok=True)
    except switching.Busy:
        raise SystemExit("`voiceio learn` is switching models right now; try again in a minute") from None
    print(f"now dictating with {args.run} — restart the daemon: voiceio service restart")
    _on_promote(spec)


def _on_promote(model: str) -> None:
    """Run `[learn] on_promote` for a model switch. Its failure is reported,
    never fatal: the switch on this machine already happened."""
    import os
    import subprocess
    cmd = _cfg().learn.on_promote
    if not cmd:
        return
    print(f"on_promote: {cmd}", flush=True)
    try:
        rc = subprocess.run(cmd, shell=True, env={**os.environ, "VOICEIO_MODEL": model},
                            timeout=3600).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    if rc != 0:
        print(f"on_promote failed ({rc})")
        from voiceio import feedback
        feedback.notify("VoiceIO: model switched here, but on_promote failed",
                        f"`{cmd}` exited {rc}; run it again by hand.")


def _score_both(model_spec: str) -> None:
    """The evidence `_check_beats_current` needs, or why there can't be any."""
    from voiceio.learn import testset
    ds = store.latest_dataset()
    if ds is None:
        raise SystemExit("no dataset to compare on — `voiceio learn build`, or --force")
    if unchecked := sum(not row["checked"] for row in testset.rows(ds)):
        raise SystemExit(f"nobody can say yet whether it is better: {unchecked} test texts are only what the "
                         "labeling model heard, and the new model learned from it.\n"
                         f"Check them with {_CHECK}, or promote anyway with --force.")
    for model in (_cfg().model.name, model_spec):
        if _scored(model, ds, complete=True) is None:
            try:
                _run_eval(model, ds)
            except CannotLoad as e:
                raise SystemExit(f"{model} does not load, so the two can't be compared: {e}") from None


def _check_beats_current(model_spec: str) -> None:
    """Refuse a promotion the evals don't support (a fine-tune can regress)."""
    from voiceio.learn import evaluate
    ds = store.latest_dataset()
    current = _cfg().model.name
    scores = {m: _scored(m, ds, complete=True) for m in (current, model_spec)} if ds else {}
    if not scores or None in scores.values():
        raise SystemExit("not every test clip could be decoded by both models, so they can't be "
                         "compared (--force promotes anyway)")
    ok, table = evaluate.promotion_verdict(scores[model_spec], scores[current])
    print(f"on {ds.name} test clips, {current} → fine-tune:\n{table}")
    if not ok:
        raise SystemExit("the fine-tune is worse on something — not promoting (--force overrides)")


def cmd_rollback(args: argparse.Namespace) -> None:
    from voiceio import service
    from voiceio.learn import switching
    try:
        with switching.locked("switch", wait=240):
            before = switching.roll_back()
    except switching.Busy:
        raise SystemExit("`voiceio learn` is switching models right now; try again in a minute") from None
    print(f"back to {before} — restart the daemon: voiceio service restart")
    if service.learn_timer_enabled() and service.learn_timer_auto_promotes():
        print("From now on learning asks before it switches models, until your next "
              "`voiceio learn promote`.")
    _on_promote(before)


def cmd_tts(args: argparse.Namespace) -> None:
    from voiceio.learn import tts_voice
    out = args.out or (store.learn_dir() / "exports" / "tts")
    try:
        stats = tts_voice.export_qwen_tts(
            out, target_minutes=args.minutes, min_snr_db=args.min_snr)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    print(f"exported {stats.clips} clean clips ({stats.minutes} min, median SNR "
          f"{stats.median_snr_db} dB) to {stats.out_dir}")
    print(f"reference clip: ref.wav ({stats.ref_secs}s, SNR {stats.ref_snr_db} dB)")
    print("\n" + tts_voice.remote_recipe(stats.out_dir, speaker=args.speaker))
