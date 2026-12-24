"""The models, each behind the same small interface.

decode(pcm, lang, names) -> text. A streaming arm also has stream(lang, names)
-> object with feed(pcm) -> text so far, finish() -> final text.
Files come from the sherpa-onnx release (sha256 checked) or a pinned
Hugging Face revision.
"""
import hashlib
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # voiceio itself, for its own decoders
MODELS = Path(os.environ.get("ASR_MODELS", "/tmp/asr-models"))
THREADS = int(os.environ.get("ASR_THREADS", "2"))
RATE = 16000
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
UNI = "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-"
TARS = {
    "v2": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714"),
    "v3": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1"),
    "ultra": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8", "d216b71d7f628b3f2f2a20ee7ead39ff0b075984959eb4bf6ddf8dc8da737c09"),
    "redux": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int8", "6f76c0ff70de59cc4f23fa046a7449e6d7448ac6473496e923b2a65afe4dba32"),
    "unified": (UNI + "non-streaming", "99f63605b3a85a54c250c0869670a687b7d6598a47bf2421515e1f839a76e150"),
    "unified-s240": (UNI + "streaming-240ms", "dead05a9149f6f02d373f3eb4553c74af4f189ff74889b5e210b35ca102655da"),
    "unified-s560": (UNI + "streaming-560ms", "dd2c2698f102eafbf0ee54bdfd7cd842ec00fa6cf2475cbbb048887f794ff52e"),
    "unified-s1120": (UNI + "streaming-1120ms", "4788229a6dd03be33f8243ccee48e33a8d15df7b448cb99150b0ccddd1b02d74"),
    "p110m": ("sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8", "f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b"),
    "nemo-en-stream": ("sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25", "78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358"),
    "nemotron35": ("sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11", "c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a"),
    "cohere-onnx-int8": ("sherpa-onnx-cohere-transcribe-2.0-nano-int8", "9ebcb7a6e2717f685111d515e39e872bc54e9c2bd45c2b16a52e8b619b9cafb3"),
    "qwen3": ("sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25", "393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96"),
    "rumble2": ("sherpa-onnx-rumble-2-flash-int8-2026-12-04", "c79f486d5a042af4c1ab7b53e481422fa7692a02a5f3bc8985e2c984439d1c41"),
    "sensevoice": ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17", "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"),
    "gigaam4": ("sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28", "e4221f872c942dd8b552df3c855eb7a7a01ab11893a0aceae7578bef2b5b2b23"),
    "haas-ja": ("sherpa-onnx-nemo-haas-ja-v1.0-int8", "a5e4c4a05ea49587b4c3b1b269aad3e247f0f19d966f9df3d6813210a0f2edb1"),
    "x-asr": ("sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03", "5d02c36d7b44e886b7c8f0d8e051f8713acab96c264bb6ef9e718be39a6a2224"),
    "omni300": ("sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05", "951b32409aade32bd525310bb39e9666773ba3fc611a39e817f620936d76c631"),
}
NAME = dict(zh="Chinese", ja="Japanese", ko="Korean", ar="Arabic", hi="Hindi", vi="Vietnamese",
            tr="Turkish", th="Thai", id="Indonesian", en="English")
EN = ["test-clean", "test-other", "noisy-5db", "fleurs-en", "dictations", "names"]
RAW = ["disfluent"]
EU24 = [f"fleurs-{x}" for x in "bg hr cs da nl et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()]
WORLD = [f"fleurs-{x}" for x in "zh ja ko ar hi vi tr th id".split()]


def fl(langs):
    return [f"fleurs-{x}" for x in langs.split()]


COHERE = fl("fr de it es pt el nl pl ar vi zh ja ko")


def fetch(url, dest, sha):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        if subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(dest), url]).returncode == 0:
            break
        time.sleep(15 * (i + 1))
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    if h.hexdigest() != sha:
        raise SystemExit(f"{url}: sha256 {h.hexdigest()}, want {sha}")


def tar_model(key):
    name, sha = TARS[key]
    d = MODELS / name
    if not d.is_dir():
        t = MODELS / f"{name}.tar.bz2"
        fetch(REL + t.name, t, sha)
        with tarfile.open(t) as f:
            f.extractall(MODELS, filter="data")
        print("SIZE", key, "download MB", round(t.stat().st_size / 1e6), "on disk MB",
              round(sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and "test_wavs" not in str(p)) / 1e6), flush=True)
        t.unlink()
    return d


def chunks30(pcm):
    from voiceio.core.decoders.sherpa import split_long
    return split_long(pcm) if len(pcm) else []


class Transducer:
    """voiceio's own Parakeet decoder with its own settings (beam 4, length
    reward 0.5, hotword score 2.0)."""

    def __init__(self, key, fixed=False, lowram=False):
        self.key, self.fixed, self.lowram = key, fixed, lowram

    def prepare(self):
        d = tar_model(self.key)
        if self.fixed:   # same decoder, joiner and tokens; only the encoder is quantised again
            new = MODELS / f"{self.key}-fixed"
            if not new.is_dir():
                new.mkdir()
                for p in d.iterdir():
                    if p.is_file() and not p.name.startswith("encoder"):
                        (new / p.name).symlink_to(p)
                (new / "encoder.int8.onnx").symlink_to(Path(os.environ["ASR_REQUANT"]) / self.key / "encoder.int8.onnx")
            d = new
        if self.lowram:   # k2-fsa/sherpa-onnx#4557: weights mapped from disk, not copied
            new = MODELS / f"{self.key}-lowram"
            if not new.is_dir():
                import onnx
                new.mkdir()
                for p in d.iterdir():
                    if p.is_file() and not p.name.startswith("encoder"):
                        (new / p.name).symlink_to(p)
                onnx.save(onnx.load(str(d / "encoder.int8.onnx")), str(new / "encoder.int8.onnx"),
                          save_as_external_data=True, all_tensors_to_one_file=True, location="encoder.int8.weights")
                (new / "ort.config").write_text("SessionConfig.session.disable_prepacking=1\n")
                os.execv(sys.executable, [sys.executable, *sys.argv])   # a clean process for the memory figure
            d = new
        self.dir = d

    def load(self):
        import sherpa_onnx
        from voiceio.core.decoders.sherpa import SherpaTransducer
        if self.lowram:
            import functools
            R = sherpa_onnx.OfflineRecognizer
            R.from_transducer = functools.partial(R.from_transducer, provider=f"cpu:{self.dir}/ort.config")
        self.dec = SherpaTransducer(self.dir, threads=THREADS)

    def decode(self, pcm, lang, names=()):
        from voiceio.core.decoders.base import Bias
        return self.dec.decode(pcm, final=True, bias=Bias(hotwords=", ".join(names) or None)).text


class Online:
    """A real streaming transducer: sherpa-onnx's OnlineRecognizer. Parakeet
    unified has only greedy search there, so no hotwords."""

    def __init__(self, key, greedy=False):
        self.key, self.greedy = key, greedy

    def prepare(self):
        self.dir = tar_model(self.key)

    def load(self):
        import sherpa_onnx
        from voiceio.core.decoders.sherpa import Tokenizer, _bpe_vocab_file, _find
        self.tok = Tokenizer(self.dir / "tokens.txt")
        kw = dict(decoding_method="greedy_search") if self.greedy else dict(
            decoding_method="modified_beam_search", max_active_paths=4, hotwords_score=2.0,
            modeling_unit="bpe", bpe_vocab=_bpe_vocab_file(self.dir, self.tok))
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=_find(self.dir, "encoder"), decoder=_find(self.dir, "decoder"),
            joiner=_find(self.dir, "joiner"), tokens=str(self.dir / "tokens.txt"),
            num_threads=THREADS, **kw)

    def stream(self, lang, names=()):
        arm = self

        class S:
            def __init__(self):
                hw = "/".join(" ".join(p) for n in names if (p := arm.tok.encode(n)))
                self.s = arm.rec.create_stream(hw) if hw else arm.rec.create_stream()
                self.s.set_option("language", lang)

            def feed(self, pcm):
                if len(pcm):
                    self.s.accept_waveform(RATE, pcm)
                while arm.rec.is_ready(self.s):
                    arm.rec.decode_stream(self.s)
                return arm.rec.get_result(self.s).strip()

            def finish(self):
                self.s.accept_waveform(RATE, np.zeros(int(0.8 * RATE), np.float32))
                self.s.input_finished()
                return self.feed(())
        return S()

    def decode(self, pcm, lang, names=()):
        s = self.stream(lang, names)
        for i in range(0, len(pcm), RATE):
            s.feed(pcm[i:i + RATE])
        return s.finish()


class Moonshine:
    ARCH = dict(tiny=2, small=4, medium=5)

    def __init__(self, size):
        self.size = size

    def prepare(self):
        from moonshine_voice.download import download_model_from_info, find_model_info
        from moonshine_voice.moonshine_api import ModelArch
        self.path, self.lang = {}, None
        for s in self.sets:
            lang = s.split("-")[-1] if s.startswith("fleurs") else "en"
            if lang in self.path:
                continue
            info = find_model_info(lang, ModelArch(self.ARCH[self.size]))
            self.path[lang] = download_model_from_info(info)[0]
            files = sorted(p for p in Path(self.path[lang]).rglob("*") if p.is_file())
            print("SIZE moonshine", lang, self.size, "MB", round(sum(p.stat().st_size for p in files) / 1e6), info, flush=True)
            for p in files:
                print("  ", p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)

    def load(self, lang="en"):
        from moonshine_voice.moonshine_api import ModelArch
        from moonshine_voice.transcriber import Transcriber
        opts = {"identify_speakers": "false"}
        if lang in ("ja", "zh", "ar"):
            opts["max_tokens_per_second"] = "13.0"
        self.t = Transcriber(self.path[lang], ModelArch(self.ARCH[self.size]), options=opts)
        self.lang, self.names = lang, None

    def _bias(self, lang, names):
        if lang != self.lang:
            self.load(lang)
        if self.names != tuple(names):
            self.t.set_keyterms(list(names) or None)
            self.names = tuple(names)

    def decode(self, pcm, lang, names=()):
        self._bias(lang, names)
        return " ".join(x.text.strip() for x in self.t.transcribe_without_streaming(pcm.tolist(), RATE).lines)

    def stream(self, lang, names=()):
        self._bias(lang, names)
        arm = self

        class S:
            def __init__(self):
                self.text = ""
                self.s = arm.t.create_stream(update_interval=0.5)
                self.s._notify_from_transcript = self._keep
                self.s.start()

            def _keep(self, tr):
                self.text = " ".join(x.text.strip() for x in tr.lines).strip()

            def feed(self, pcm):
                self.s.add_audio(pcm.tolist(), RATE)
                return self.text

            def finish(self):
                self.s.stop()
                self.s.close()
                return self.text
        return S()


class Whisper:
    def prepare(self):
        from faster_whisper import download_model
        self.dir = download_model("small")
        print("SIZE whisper small MB", round(sum(p.stat().st_size for p in Path(self.dir).iterdir()) / 1e6), flush=True)

    def load(self):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(self.dir, device="cpu", compute_type="int8", cpu_threads=THREADS)

    def decode(self, pcm, lang, names=()):   # voiceio's worker settings, final pass
        segs, _ = self.m.transcribe(pcm, language=lang, beam_size=5, hotwords=", ".join(names) or None,
                                    condition_on_previous_text=False, vad_filter=True,
                                    vad_parameters={"min_silence_duration_ms": 300})
        return " ".join(s.text.strip() for s in segs)


class Cohere:
    """voiceio's [cohere] decoder: PyTorch, bf16 or int8 as it picks for the CPU."""

    def __init__(self, mode="clean", compute="int8"):
        self.mode, self.compute = mode, compute

    def prepare(self):
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download("CohereLabs/cohere-transcribe-2.0-nano"))
        print("SIZE cohere", d.name, "MB", round(sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6), flush=True)
        self.lang = self.dec = None

    def load(self, lang="en"):
        from voiceio.core.decoders.cohere import CohereDecoder
        if self.dec is not None:
            self.dec.close()
        self.dec = CohereDecoder("CohereLabs/cohere-transcribe-2.0-nano", language=lang,
                                 transcript_mode=self.mode, compute_type=self.compute, threads=THREADS)
        self.lang = lang
        print("cohere dtype", self.dec._dtype, flush=True)

    def decode(self, pcm, lang, names=()):
        from voiceio.core.decoders.base import Bias
        if lang != self.lang:
            self.load(lang)
        return self.dec.decode(pcm, final=True, bias=Bias(hotwords=", ".join(names) or None)).text


class CohereOnnx:
    def prepare(self):
        self.dir, self.lang = tar_model("cohere-onnx-int8"), None

    def load(self, lang="en"):
        import sherpa_onnx
        from voiceio.core.decoders.sherpa import _find
        self.rec = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=_find(self.dir, "cohere-encoder"), decoder=_find(self.dir, "cohere-decoder"),
            tokens=str(self.dir / "tokens.txt"), num_threads=THREADS, language=lang)
        self.lang = lang

    def decode(self, pcm, lang, names=()):
        if lang != self.lang:
            self.load(lang)
        out = []
        for c in chunks30(pcm):
            s = self.rec.create_stream()
            s.set_option("transcript_mode", "clean")
            s.accept_waveform(RATE, c)
            self.rec.decode_stream(s)
            out.append(s.result.text.strip())
        return " ".join(out)


class Qwen:
    def __init__(self, key):
        self.key = key

    def prepare(self):
        self.dir = tar_model(self.key)

    def load(self):
        import sherpa_onnx
        d = self.dir
        self.rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(next(d.glob("conv_frontend*.onnx"))), encoder=str(next(d.glob("encoder*.onnx"))),
            decoder=str(next(d.glob("decoder*.onnx"))), tokenizer=str(d / "tokenizer"),
            num_threads=THREADS, max_total_len=2048, max_new_tokens=400)

    def decode(self, pcm, lang, names=()):
        out = []
        for c in chunks30(pcm):
            s = self.rec.create_stream()
            s.set_option("language", NAME[lang])
            if names:
                s.set_option("hotwords", ",".join(names))
            s.accept_waveform(RATE, c)
            self.rec.decode_stream(s)
            out.append(s.result.text.strip())
        return " ".join(out)


class Simple:
    """One-shot sherpa-onnx models without biasing."""

    def __init__(self, key):
        self.key = key

    def prepare(self):
        self.dir = tar_model(self.key)

    def load(self, lang="en"):
        import sherpa_onnx
        self.lang = lang
        d, R = self.dir, sherpa_onnx.OfflineRecognizer
        model = next(iter(sorted(d.glob("model*.onnx"), key=lambda p: "int8" not in p.name)), None)
        tok = str(d / "tokens.txt")
        if self.key == "sensevoice":
            self.rec = R.from_sense_voice(model=str(model), tokens=tok, num_threads=THREADS, use_itn=True, language=lang)
        elif self.key == "omni300":
            self.rec = R.from_omnilingual_asr_ctc(model=str(model), tokens=tok, num_threads=THREADS)
        else:
            from voiceio.core.decoders.sherpa import _find
            self.rec = R.from_transducer(encoder=_find(d, "encoder"), decoder=_find(d, "decoder"),
                                         joiner=_find(d, "joiner"), tokens=tok, num_threads=THREADS)

    def decode(self, pcm, lang, names=()):
        if self.key == "sensevoice" and lang != self.lang:
            self.load(lang)
        out = []
        for c in chunks30(pcm):
            s = self.rec.create_stream()
            s.accept_waveform(RATE, c)
            self.rec.decode_stream(s)
            out.append(s.result.text.strip())
        return " ".join(out)


class GigaMulti:
    """GigaAM Multilingual v2 (MIT) with onnx-asr on plain onnxruntime."""
    REPO, REV = "istupakov/gigaam-multilingual-v2-onnx", "39b9977f675ece233cb98c6a6aad03262bc47165"

    def prepare(self):
        from huggingface_hub import snapshot_download
        self.dir = snapshot_download(self.REPO, revision=self.REV,
                                     allow_patterns=["*e2e*int8*", "*encoder.int8*", "*.json", "*.txt", "*.model", "*.yaml"])
        print(sorted(p.name for p in Path(self.dir).iterdir()), flush=True)

    def load(self):
        import onnx_asr
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = THREADS
        self.m = onnx_asr.load_model("gigaam-multilingual-v2-e2e-rnnt", self.dir, quantization="int8", sess_options=o)

    def decode(self, pcm, lang, names=()):
        return " ".join(self.m.recognize(c, sample_rate=RATE) for c in chunks30(pcm))


class Granite:
    beam = None      # a number: beam search with that name bonus
    """Granite Speech 5.0 470M TurboCTC: community int8 export, features from
    transformers (PyTorch, only for the bench), greedy CTC."""
    REPO, REV = "qwertz92/granite-speech-5.0-470m-turboctc-multilingual-onnx", "208430c2b4f47a7211e6984fbee9f790fac92e60"

    def prepare(self):
        from huggingface_hub import snapshot_download
        self.dir = snapshot_download(self.REPO, revision=self.REV)

    def load(self):
        import onnxruntime as ort
        import torch
        from transformers import AutoFeatureExtractor, AutoTokenizer
        torch.set_num_threads(THREADS)
        o = ort.SessionOptions()
        o.intra_op_num_threads = THREADS
        self.s = ort.InferenceSession(f"{self.dir}/onnx/model_int8.onnx", o, providers=["CPUExecutionProvider"])
        self.fe = AutoFeatureExtractor.from_pretrained(self.dir)
        self.tok = AutoTokenizer.from_pretrained(self.dir)

    def decode(self, pcm, lang, names=()):
        out = []
        for c in chunks30(pcm):
            x = self.fe(c, sampling_rate=RATE, return_tensors="pt")
            feats = np.asarray(x["input_features"], np.float32)
            logits = self.s.run(None, {"input_features": feats})[0][0]
            if self.beam is None:
                ids = logits.argmax(-1)
                keep = [int(t) for i, t in enumerate(ids) if t and (i == 0 or t != ids[i - 1])]
            else:
                from ctc_bias import beam_search, build_trie
                if names != getattr(self, "names", None):
                    enc = lambda n: self.tok(n, add_special_tokens=False)["input_ids"]   # noqa: E731
                    self.names, self.trie = names, build_trie([enc(n) for n in names])
                    print("trie sample", [(n, self.tok.convert_ids_to_tokens(enc(n))) for n in names[:3]], flush=True)
                x = logits.astype(np.float64)
                x -= x.max(-1, keepdims=True)
                x -= np.log(np.exp(x).sum(-1, keepdims=True))
                keep = beam_search(x, self.trie, self.beam)
            out.append(self.tok.decode(keep, skip_special_tokens=True).strip())
        return " ".join(out)


class GraniteBeam(Granite):
    def __init__(self, bonus):
        self.beam = bonus


def arm(name):
    """An arm by name; `name@2` is the same model again (the control)."""
    T = Transducer
    make = {
        "v2": lambda: (T("v2"), EN + RAW), "v2-fixed": lambda: (T("v2", True), EN + RAW),
        "v2-lowram": lambda: (T("v2", lowram=True), EN),
        "v3": lambda: (T("v3"), EN + EU24), "ultra": lambda: (T("ultra"), EN + EU24),
        "ultra-fixed": lambda: (T("ultra", True), EN + RAW + EU24), "redux": lambda: (T("redux"), EN + EU24),
        "unified": lambda: (T("unified"), EN + RAW), "unified-fixed": lambda: (T("unified", True), EN + RAW),
        "unified-s240": lambda: (Online("unified-s240", True), ["test-clean", "test-other", "dictations"]),
        "unified-s560": lambda: (Online("unified-s560", True), EN),
        "unified-s1120": lambda: (Online("unified-s1120", True), EN + RAW),
        "p110m": lambda: (T("p110m"), EN), "p110m-fixed": lambda: (T("p110m", True), EN),
        "gigaam4": lambda: (T("gigaam4"), fl("ru")), "haas-ja": lambda: (T("haas-ja"), fl("ja")),
        "nemo-en-stream": lambda: (Online("nemo-en-stream"), EN),
        "nemotron35": lambda: (Online("nemotron35"), EN + fl("zh ja ko ar hi vi tr th")),
        "nemotron35-eu": lambda: (Online("nemotron35"), EU24),
        "moonshine-tiny": lambda: (Moonshine("tiny"), EN + fl("es de ja zh ar vi")),
        "moonshine-small": lambda: (Moonshine("small"), EN + fl("es de ja")),
        "moonshine-medium": lambda: (Moonshine("medium"), EN),
        "whisper-small": lambda: (Whisper(), EN + RAW + WORLD),
        "cohere-torch": lambda: (Cohere(), EN + RAW + COHERE),
        "cohere-verbatim": lambda: (Cohere("verbatim"), RAW + ["test-clean", "test-other"]),
        "cohere-onnx-int8": lambda: (CohereOnnx(), EN + COHERE),
        "qwen3": lambda: (Qwen("qwen3"), EN + WORLD), "rumble2": lambda: (Qwen("rumble2"), EN + WORLD),
        "sensevoice": lambda: (Simple("sensevoice"), fl("zh ja ko en")),
        "x-asr": lambda: (Simple("x-asr"), fl("zh en")), "omni300": lambda: (Simple("omni300"), WORLD),
        "gigaam-multi": lambda: (GigaMulti(), fl("en de fr es it nl pl pt ro ru")),
        "granite-beam2": lambda: (GraniteBeam(2.0), EN), "granite-beam3": lambda: (GraniteBeam(3.0), EN),
        "cohere-f32": lambda: (Cohere(compute="float32"), EN + COHERE),
        "granite": lambda: (Granite(), EN + fl("fr de es pt it ja")),
    }[name.split("@")[0]]
    a, a_sets = make()
    a.name, a.sets = name, a_sets
    return a
