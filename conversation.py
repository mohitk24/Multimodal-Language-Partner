import os
import io
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import uuid
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional
import numpy as np
import configuration as cfg

def _cache_first(load: Callable, **kw):
    if cfg.hf_cache_first:
        try:
            return load(local_files_only=True, **kw)
        except Exception:
            print("[engine] not in the local cache yet - downloading once from Hugging Face ...")
    return load(**kw)
 
def _lang(name: str) -> Dict[str, str]:
    key = (name or "").strip().lower()
    if not key or key == cfg.select_language.lower():
        raise ValueError("Please choose a language first (the dropdown still says 'Select a Language').")
    if key not in cfg.languages:
        raise ValueError(f"Unsupported language '{name}'. Choose from: {', '.join(cfg.language_names)}")
    return cfg.languages[key]
 
def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").strip().lower())
    return "".join(c for c in s if not unicodedata.combining(c))
 
def _run_with_timeout(fn: Callable, seconds: float, *args):
    box: Dict = {}
 
    def work():
        try:
            box["value"] = fn(*args)
        except BaseException as e:
            box["error"] = e
 
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"no answer after {seconds:.0f}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")
 
class Breaker:
 
    def __init__(self, seconds: float):
        self.seconds, self._until = seconds, 0.0
 
    @property
    def open(self) -> bool:
        return time.time() < self._until
 
    def trip(self) -> None:
        self._until = time.time() + self.seconds
 
    def reset(self) -> None:
        self._until = 0.0
 
_role_label = re.compile(r"(?im)^\s*(user|assistant|system)\s*:\s*")
_meta = [
    r"(?i)\bas an ai\b.*", r"(?i)\bi am (an?|the) (ai|language model|assistant)\b.*",
    r"(?i)\bi was created\b.*", r"(?i)\bmy name is\b.*",
]
 
def clean_reply(text: str) -> str:
    if not text:
        return ""
    text = _role_label.sub("", text)
    for pat in _meta:
        text = re.sub(pat, "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
 
    if text and text[-1] not in ".!?。！？…\\\"'»)":
        cut = max(text.rfind(c) for c in ".!?。！？")
        if cut > 0:
            text = text[: cut + 1]
    return text.strip()
 
_en_words = set("the is are you your what how does i am thank thanks well good hello yes very my it this that "
                "and to of with have has not but would can't don't it's i'm".split())
_scripts = {
    "japanese": ([(0x3040, 0x30FF), (0x4E00, 0x9FFF)], 0.4),
    "chinese": ([(0x4E00, 0x9FFF)], 0.5),
    "korean": ([(0xAC00, 0xD7AF), (0x1100, 0x11FF)], 0.5),
    "russian": ([(0x0400, 0x04FF)], 0.5),
}
 
def looks_like(text: str, target: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 4:
        return True
    t = (target or "").lower()
    if t in _scripts:
        ranges, need = _scripts[t]
        hits = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
        return hits / len(letters) >= need
    words = re.findall(r"[^\W\d_']+(?:'[^\W\d_]+)?", text.lower())
    english = sum(w in _en_words for w in words) / max(1, len(words))
    if t == "english":
        return english >= 0.12 or len(words) < 4
    latin = sum(c.isascii() or unicodedata.category(c).startswith("L") and ord(c) < 0x250 for c in letters)
    return english < 0.25 and latin / len(letters) > 0.8
 
def _resample(x: np.ndarray, rate: int, target: int = 16000) -> np.ndarray:
    if rate == target or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(len(x) * target / rate)
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
 
def _load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"unsupported WAV sample width {width}")
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128.0) / 128.0 if width == 1 else x / float(2 ** (8 * width - 1))
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return _resample(x, rate)
 
def _load_with_av(path: str) -> np.ndarray:
    import av
    parts: List[np.ndarray] = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
 
    def take(frames):
        if frames is None:
            return
        for f in (frames if isinstance(frames, (list, tuple)) else [frames]):
            parts.append(f.to_ndarray().reshape(-1))
 
    with av.open(path) as container:
        for frame in container.decode(audio=0):
            take(resampler.resample(frame))
    take(resampler.resample(None))
    if not parts:
        raise ValueError("no audio frames found")
    return np.concatenate(parts).astype(np.float32) / 32768.0
 
def _load_with_ffmpeg(path: str) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, timeout=60, check=True).stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
 
def load_audio(path: str) -> np.ndarray:
    problems = []
    for name, fn in (("wav", _load_wav), ("PyAV", _load_with_av), ("ffmpeg", _load_with_ffmpeg)):
        if name == "ffmpeg" and not shutil.which("ffmpeg"):
            continue
        try:
            return fn(path)
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError("Couldn't read that recording. Try again, or run `pip install -U av`. (" + " | ".join(problems) + ")")
 
class SpeechToText:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
 
    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as e:
                    raise RuntimeError("Speech-to-text needs faster-whisper. Run: pip install faster-whisper") from e
                t0 = time.time()
                print(f"[engine] loading Whisper '{cfg.whisper_model_size}' on {cfg.whisper_device} "
                      "(first run downloads the model)")
                self._model = _cache_first(lambda **kw: WhisperModel(
                    cfg.whisper_model_size, device=cfg.whisper_device, compute_type=cfg.whisper_compute_type, **kw))
                print(f"[engine] Whisper ready in {time.time() - t0:.0f}s")
            return self._model
 
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict:
        audio = load_audio(audio_path)
        if len(audio) < 1600:
            raise ValueError("The recording is empty - hold the record button a little longer.")
        model = self._load()
        hint = _lang(language)["whisper"] if language else None
        segments, info = model.transcribe(audio, language=hint, task="transcribe",
                                          beam_size=cfg.whisper_beam_size, temperature=0.0, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return {"text": text, "language": info.language, "confidence": round(float(info.language_probability), 3)}
 
class Partner:
    def __init__(self):
        self._tok = None
        self._model = None
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self.device = "not loaded"
        self.model_name = ""
 
    @staticmethod
    def _pick_model(use_cuda: bool) -> str:
        if cfg.qwen_model_name != "auto":
            return cfg.qwen_model_name
        return cfg.qwen_gpu_model if use_cuda else cfg.qwen_cpu_model
 
    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                except ImportError as e:
                    raise RuntimeError(
                        "The Qwen partner needs `torch` and `transformers` (Qwen has no Keras/TensorFlow build). "
                        "Run: pip install torch transformers"
                    ) from e
 
                use_cuda = torch.cuda.is_available()
                name = self._pick_model(use_cuda)
                t0 = time.time()
                print(f"[engine] loading {name} on {'GPU' if use_cuda else 'CPU'} (first run downloads the weights)")
                tok = _cache_first(lambda **kw: AutoTokenizer.from_pretrained(name, **kw))
                model = _cache_first(lambda **kw: AutoModelForCausalLM.from_pretrained(
                    name, dtype=torch.float16 if use_cuda else torch.float32, **kw))
                model.to("cuda" if use_cuda else "cpu").eval()
                self._tok, self._model = tok, model
                self.device = "cuda" if use_cuda else "cpu"
                self.model_name = name
                print(f"[engine] {name} ready on {self.device} in {time.time() - t0:.0f}s")
                if not use_cuda:
                    print("[engine] PyTorch can't see a GPU, so replies run on the CPU. If you have an NVIDIA GPU, "
                          "install a CUDA build of torch.")
            return self._tok, self._model
 
    def generate(self, messages: List[Dict], max_new_tokens: int, do_sample: bool = True,
                 repetition_penalty: Optional[float] = None) -> str:
        tok, model = self._load()
        import torch
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id,
                      repetition_penalty=repetition_penalty or cfg.gen_repetition_penalty)
        if do_sample:
            kwargs.update(do_sample=True, temperature=cfg.gen_temperature, top_p=cfg.gen_top_p)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        t_wait = time.time()
        with self._gen_lock, torch.inference_mode():
            t0 = time.time()
            out = model.generate(**enc, **kwargs)
            if self.device == "cuda":
                torch.cuda.synchronize()
        new = out[0][enc["input_ids"].shape[-1]:]
        dt = time.time() - t0
        print(f"[model] waited {t0 - t_wait:.1f}s for the model | {enc['input_ids'].shape[-1]} prompt + {len(new)} new "
              f"tokens in {dt:.1f}s ({len(new) / max(dt, 1e-6):.0f} tokens/s) on {self.device}")
        return tok.decode(new, skip_special_tokens=True).strip()
 
    @staticmethod
    def system_prompt(target: str, native: str, level: str, topic: str) -> str:
        who = f"Their native language is {native}. " if native else ""
        return (
            f"You are a friendly conversation partner helping someone practise {target}. {who}"
            f"You ALWAYS write your reply in {target}, even when the user writes in another language. "
            f"CEFR level {level}: {cfg.cefr_prompts.get(level, '')} "
            "Keep replies natural, 1-3 short sentences, and end with exactly ONE follow-up question. "
            "Answer the user's question first. Do not explain grammar or translate unless the user asks. "
            "If the user makes a mistake, just reply naturally using the correct form. "
            "Never mention being an AI. Never say goodbye unless the user does. "
            f"Topic of conversation: {topic or 'general conversation'}."
        )
 
    def build_messages(self, history: List[Dict], user_text: str, target: str, native: str, level: str,
                       topic: str, memory: Optional[List[str]] = None) -> List[Dict]:
        system = self.system_prompt(target, native, level, topic)
        if memory:
            system += " Things the user said earlier that may be relevant: " + " | ".join(memory)
        messages = [{"role": "system", "content": system}]
        example = cfg.examples.get(target.lower())
        if example:
            messages += [{"role": "user", "content": example[0]}, {"role": "assistant", "content": example[1]}]
        messages += [{"role": h["role"], "content": h["content"]} for h in history[-cfg.history_turns * 2:]]
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "system", "content": f"Write your reply in {target} only. Do not use any other language."})
        return messages
 
    def reply(self, history, user_text, target, native, level, topic, memory=None, max_new_tokens=None):
        messages = self.build_messages(history, user_text, target, native, level, topic, memory)
        limit = max_new_tokens or cfg.gen_max_new_tokens
        text = clean_reply(self.generate(messages, limit))
        if text and not looks_like(text, target):
            print(f"[chat] reply wasn't in {target}, retrying once")
            messages[-1] = {"role": "system", "content": f"IMPORTANT: your whole reply must be in {target}. "
                                                         f"No English. Reply to the user's last message in {target}."}
            retry = clean_reply(self.generate(messages, limit, do_sample=False))
            if retry and looks_like(retry, target):
                text = retry
        return text
 
def _chunks(text: str, size: int = 320) -> List[str]:
    pieces = [p for p in re.split(r"(?<=[.!?。！？\n])\s*", text) if p.strip()]
    out, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) > size:
            out.append(cur.strip())
            cur = ""
        cur += p + " "
    if cur.strip():
        out.append(cur.strip())
    return out or [text]
 
def _strip_translation(s: str) -> str:
    s = re.sub(r"(?i)^\s*(translation|traducci[oó]n|übersetzung)\s*:\s*", "", s.strip())
    s = s.split("\n\n")[0]
    s = re.sub(r"(?is)\s*\((note|nota|translation)\b.*$", "", s)
    return s.strip().strip('\\\"“”«»').strip()
 
_separators = (" - ", " – ", " — ", "→", "->", "=>", "=", ": ")
 
def _clean_word(val: str, original: str) -> str:
    val = re.sub(r"\s*[\(\[（].*?[\)\]）]", "", val).strip()
    for sep in _separators:
        if sep in val:
            left, right = (p.strip() for p in val.split(sep, 1))
            if _fold(left) == _fold(original):
                val = right
            elif _fold(right) == _fold(original):
                val = left
            break
    val = re.split(r"[;,/]", val)[0]
    return val.strip().strip('\\\"“”«»\'.').strip()
 
class Translator:
 
    def __init__(self, partner: Partner):
        self.partner = partner
        self.breaker = Breaker(cfg.breaker_seconds)
 
    def _google(self, text: str, source: str, target: str) -> str:
        import httpx
        params = {"client": "gtx", "sl": _lang(source)["translate"] if source else "auto",
                  "tl": _lang(target)["translate"], "dt": "t", "q": text}
        r = httpx.get("https://translate.googleapis.com/translate_a/single", params=params, timeout=cfg.net_timeout)
        r.raise_for_status()
        return "".join(part[0] for part in r.json()[0] if part and part[0]).strip()
 
    def _use_google(self) -> bool:
        return cfg.translator in ("google", "auto") and not self.breaker.open
 
    def _try_google(self, text: str, source: str, target: str) -> Optional[str]:
        try:
            out = _run_with_timeout(self._google, cfg.net_timeout + 1, text, source, target)
            if out:
                return out
        except Exception as e:
            self.breaker.trip()
            print(f"[translate] Google unreachable ({type(e).__name__}: {e}); skipping it for "
                  f"{cfg.breaker_seconds // 60} min")
            if cfg.translator == "google":
                raise
        return None
 
    def _qwen(self, text: str, source: str, target: str) -> str:
        src = f"{source.title()} " if source else ""
        system = (f"You are a translation engine. Translate the user's {src}text into {target.title()}. "
                  f"Output ONLY the {target.title()} translation, with no notes, quotes or explanations.")
        parts = []
        for chunk in _chunks(text):
            budget = min(400, max(40, int(len(chunk) * 1.6) + 16))
            raw = self.partner.generate([{"role": "system", "content": system}, {"role": "user", "content": chunk}],
                                        budget, do_sample=False, repetition_penalty=1.0)
            parts.append(_strip_translation(raw))
        return ("\n" if "\n" in text else " ").join(p for p in parts if p).strip()
 
    def translate(self, text: str, source: str, target: str, strict: bool = False) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        if source and _fold(source) == _fold(target):
            return text
        try:
            _lang(target)
            if source:
                _lang(source)
            if self._use_google():
                out = self._try_google(text, source, target)
                if out:
                    return out
            return self._qwen(text, source, target)
        except ValueError:
            raise
        except Exception as e:
            if strict:
                raise RuntimeError(f"{type(e).__name__}: {e}") from e
            print(f"[translate] failed: {type(e).__name__}: {e}")
            return ""
 
    def many(self, words: List[str], source: str, target: str) -> Dict[str, str]:
        words = [w for w in dict.fromkeys(words) if w.strip()]
        _lang(source), _lang(target)
        result: Dict[str, str] = {}
        if self._use_google() and words:
            try:
                got = self._try_google("\n".join(words), source, target)
                lines = [l.strip() for l in (got or "").split("\n")]
                if len(lines) == len(words):
                    result = {w: _clean_word(l, w) for w, l in zip(words, lines) if l}
            except Exception as e:
                print(f"[translate] Google batch failed: {e}")
        todo = [w for w in words if w not in result]
        src, tgt = source.title(), target.title()
        for i in range(0, len(todo), 12):
            chunk = todo[i:i + 12]
            system = (f"You are a dictionary. Translate each numbered {src} word into {tgt}. Reply with the same "
                      "numbered list only: one short translation (1-3 words) per line, no explanations, no brackets, "
                      "do not repeat the original word.")
            raw = self.partner.generate(
                [{"role": "system", "content": system},
                 {"role": "user", "content": "\n".join(f"{n}. {w}" for n, w in enumerate(chunk, 1))}],
                len(chunk) * 10 + 20, do_sample=False, repetition_penalty=1.0)
            for line in raw.splitlines():
                m = re.match(r"^\s*(\d+)\s*[.):]\s*(.+?)\s*$", line)
                if m and 1 <= int(m.group(1)) <= len(chunk):
                    w = chunk[int(m.group(1)) - 1]
                    val = _clean_word(m.group(2), w)
                    if val:
                        result.setdefault(w, val)
        for w in [w for w in todo if w not in result]:
            raw = self.partner.generate(
                [{"role": "system", "content": f"Translate this {src} word into {tgt}. Reply with just the "
                                                f"translation (1-3 words), nothing else."},
                 {"role": "user", "content": w}], 16, do_sample=False, repetition_penalty=1.0)
            val = _clean_word(_strip_translation(raw), w)
            if val:
                result[w] = val
        return result
 
_tts_breaker = Breaker(cfg.breaker_seconds)
 
def text_to_speech(text: str, language: str) -> Optional[str]:
    text = re.sub(r"[<>*_`#]", "", text or "").strip()
    if not text:
        return None
    code = _lang(language)["tts"]
    if _tts_breaker.open:
        raise RuntimeError("web voice skipped (it was unreachable a moment ago)")
    name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}.mp3"
 
    def work():
        from gtts import gTTS
        gTTS(text=text, lang=code, slow=False).save(str(cfg.audio_dir / name))
 
    try:
        _run_with_timeout(work, cfg.tts_timeout)
    except Exception as e:
        _tts_breaker.trip()
        raise RuntimeError(f"{type(e).__name__}: {e}") from e
    _prune_audio()
    return name
 
def _prune_audio(keep: int = 50) -> None:
    files = sorted(cfg.audio_dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    for p in files[:-keep]:
        p.unlink(missing_ok=True)
 
_apt_all = "tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa tesseract-ocr-deu tesseract-ocr-rus " \
           "tesseract-ocr-jpn tesseract-ocr-chi-sim tesseract-ocr-kor"
 
def ocr_image(image_bytes: bytes, language: str) -> str:
    try:
        import pytesseract
        from PIL import Image, ImageOps
    except ImportError as e:
        raise RuntimeError("OCR needs pytesseract and Pillow. Run: pip install pytesseract pillow") from e
    code = _lang(language)["tesseract"]
    custom_tesseract = os.getenv("TESSERACT_CMD", "").strip()
    if custom_tesseract:
        pytesseract.pytesseract.tesseract_cmd = custom_tesseract
    try:
        installed = set(pytesseract.get_languages(config=""))
    except (pytesseract.TesseractNotFoundError, FileNotFoundError) as e:
        raise RuntimeError(
            "Tesseract OCR was not found. Install Tesseract, add it to PATH, "
            "or set TESSERACT_CMD to the full path of tesseract.exe."
        ) from e
    if code not in installed:
        raise RuntimeError(f"Tesseract is installed but has no '{language}' language pack. "
                           f"Run:  sudo apt install -y tesseract-ocr-{code.replace('_', '-')}")
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("L")
    img = ImageOps.autocontrast(img)
    if min(img.size) < 600:
        scale = 600 / min(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    return pytesseract.image_to_string(img, lang=code).strip()
 
class ConversationMemory:
 
    def __init__(self):
        self._col = None
        self._failed = False
        self._lock = threading.Lock()
 
    def _collection(self):
        with self._lock:
            if self._col is None and not self._failed:
                try:
                    import chromadb
                    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
                    self._col = client.get_or_create_collection(cfg.chroma_collection)
                except Exception as e:
                    print(f"[engine] ChromaDB unavailable, memory disabled: {e}")
                    self._failed = True
            return self._col
 
    def add(self, user: str, text: str, language: str) -> None:
        col = self._collection()
        if col is None or not text.strip():
            return
        try:
            col.add(ids=[uuid.uuid4().hex], documents=[text],
                    metadatas=[{"user": user, "language": language, "ts": time.time()}])
        except Exception as e:
            print(f"[engine] memory add failed: {e}")
 
    def recall(self, user: str, query: str, k: int = cfg.memory_recall_k) -> List[str]:
        col = self._collection()
        if col is None or not query.strip():
            return []
        try:
            res = col.query(query_texts=[query], n_results=k, where={"user": user})
            return res["documents"][0] if res.get("documents") else []
        except Exception:
            return []
 
class LanguageEngine:
    def __init__(self):
        self.stt = SpeechToText()
        self.partner = Partner()
        self.memory = ConversationMemory()
        self.translator = Translator(self.partner)
        self._mem_breaker = Breaker(60)
 
    def _recall(self, user: str, message: str) -> List[str]:
        if self._mem_breaker.open:
            return []
        try:
            return _run_with_timeout(self.memory.recall, cfg.memory_timeout, user, message) or []
        except TimeoutError:
            self._mem_breaker.trip()
            print("[chat] memory lookup is slow (first run downloads its model) - skipping it for a minute")
            return []
 
    def chat_turn(self, user: str, message: str, history: List[Dict], target: str, native: str,
                  level: str, topic: str, speak: bool = True) -> Dict:
 
        _lang(target)
        if native:
            _lang(native)
        t0 = time.time()
        recalled = self._recall(user, message)
        t1 = time.time()
        reply = self.partner.reply(history, message, target, native, level, topic, recalled) or "…"
        t2 = time.time()
 
        warnings: List[str] = []
        box: Dict = {}
 
        def voice():
            try:
                box["audio"] = text_to_speech(reply, target)
            except Exception as e:
                box["voice_error"] = str(e)
 
        voice_thread = None
        if speak:
            voice_thread = threading.Thread(target=voice, daemon=True)
            voice_thread.start()
        gloss = ""
        if native and native.lower() != target.lower():
            try:
                gloss = self.translator.translate(reply, target, native, strict=True)
            except Exception as e:
                warnings.append(f"Translation unavailable ({e}).")
        if voice_thread:
            voice_thread.join(cfg.tts_timeout + 2)
        audio = box.get("audio")
        browser_voice = bool(speak and not audio)
        if box.get("voice_error"):
            print(f"[chat] web voice unavailable: {box['voice_error']}")
 
        threading.Thread(target=self.memory.add, args=(user, message, target), daemon=True).start()
        print(f"[chat] memory {t1 - t0:.1f}s | model {t2 - t1:.1f}s on {self.partner.device} | "
              f"translate+voice {time.time() - t2:.1f}s")
        return {"reply": reply, "translation": gloss, "audio": audio, "warnings": warnings,
                "browser_voice": browser_voice}
 
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict:
        return self.stt.transcribe(audio_path, language)
 
    def read_image(self, image_bytes: bytes, language: str, translate_to: Optional[str] = None) -> Dict:
        text = ocr_image(image_bytes, language)
        out = {"text": text, "translation": "", "warning": ""}
        if not text:
            out["warning"] = "No text was found in that picture. Try a sharper, well-lit photo with the text filling the frame."
        elif translate_to:
            try:
                out["translation"] = self.translator.translate(text, language, translate_to, strict=True)
            except ValueError:
                raise
            except Exception as e:
                out["warning"] = f"The text was read, but translating it failed: {e}"
        return out
 
    def translate_text(self, text: str, source: str, target: str) -> str:
        return self.translator.translate(text, source, target, strict=True)
 
    def translate_many(self, words: List[str], source: str, target: str) -> Dict[str, str]:
        return self.translator.many(words, source, target)
 
    @staticmethod
    def audio_path(name: str) -> Optional[Path]:
        p = (cfg.audio_dir / Path(name).name)
        return p if p.exists() else None