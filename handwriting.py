import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import gzip
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageFilter
import configuration as cfg
 
emnist_chars = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
mnist_chars = list("0123456789")
mnist_mirror = "https://ossci-datasets.s3.amazonaws.com/mnist/"
mnist_files = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
               "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
 
short_ratio = 0.8
Report = Callable[[str, float], None]
 
def _read_idx(gz_bytes: bytes) -> np.ndarray:
    data = gzip.decompress(gz_bytes)
    ndim = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)
 
def _download(url: str, dest: Path, report: Report, label: str) -> Path:
    if dest.exists():
        return dest
    import httpx
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with httpx.stream("GET", url, headers=headers, follow_redirects=True,
                          timeout=httpx.Timeout(15, read=30)) as r:
            if r.status_code == 416:
                part.rename(dest)
                return dest
            r.raise_for_status()
            resumed = r.status_code == 206
            if not resumed:
                have = 0
            total = have + int(r.headers.get("content-length", 0))
            done, last = have, 0.0
            with open(part, "ab" if resumed else "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 1:
                        last = time.time()
                        report(f"Downloading {label}: {done >> 20} of {total >> 20} MB", done / total if total else 0.0)
    except Exception as e:
        raise RuntimeError(f"couldn't download {label} ({type(e).__name__}: {e}). You can download it yourself "
                           f"from {url} and save it as {dest}") from e
    part.rename(dest)
    return dest
 
def _load_emnist(report: Report):
    dest = cfg.models_dir / "emnist_gzip.zip"
    try:
        zpath = _download(cfg.emnist_url, dest, report, "EMNIST letters data (one time)")
    except RuntimeError as primary_error:
        mirror = getattr(cfg, "emnist_mirror_url", "")
        if not mirror:
            raise
        print(f"[handwriting] primary EMNIST source failed ({primary_error}); trying mirror")
        if dest.with_suffix(dest.suffix + ".part").exists():
            dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
        zpath = _download(mirror, dest, report, "EMNIST letters data (mirror)")
    report("Reading the EMNIST files ...", 0.0)
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
 
        def get(suffix: str) -> np.ndarray:
            hit = [n for n in names if n.endswith(suffix)]
            if not hit:
                raise RuntimeError(f"EMNIST file '{suffix}' not found inside the zip.")
            return _read_idx(zf.read(hit[0]))
 
        xt = get("emnist-balanced-train-images-idx3-ubyte.gz")
        yt = get("emnist-balanced-train-labels-idx1-ubyte.gz")
        xv = get("emnist-balanced-test-images-idx3-ubyte.gz")
        yv = get("emnist-balanced-test-labels-idx1-ubyte.gz")
    return xt.transpose(0, 2, 1), yt, xv.transpose(0, 2, 1), yv
 
def _load_mnist(report: Report):
    folder = cfg.models_dir / "mnist"
    folder.mkdir(exist_ok=True)
    try:
        arrays = [_read_idx(_download(mnist_mirror + n, folder / n, report, "MNIST digits").read_bytes())
                  for n in mnist_files]
        return arrays[0], arrays[1], arrays[2], arrays[3]
    except Exception as e:
        print(f"[handwriting] MNIST mirror failed ({e}); trying keras.datasets")
        import keras
        (xt, yt), (xv, yv) = keras.datasets.mnist.load_data()
        return xt, yt, xv, yv
 
def _runs(mask: np.ndarray, max_gap: int) -> List[Tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs, start, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev - 1 > max_gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    return runs
 
def _split_wide(band: np.ndarray, x0: int, x1: int, k: int) -> List[Tuple[int, int]]:
    w = x1 - x0
    col_ink = (band[:, x0:x1] > 0).sum(axis=0)
    cuts = [0]
    for j in range(1, k):
        centre, reach = int(j * w / k), max(1, int(0.25 * w / k))
        lo, hi = max(cuts[-1] + 1, centre - reach), min(w - 1, centre + reach)
        if lo >= hi:
            continue
        cuts.append(lo + int(np.argmin(col_ink[lo:hi])))
    cuts.append(w)
    return [(x0 + a, x0 + b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 1]
 
def segment(g: np.ndarray, max_chars: int) -> List[List[List[np.ndarray]]]:
    ink = g > 0
    rows = _runs(ink.any(axis=1), 2)
    if not rows:
        return []
    tall = max(b - a for a, b in rows)
    lines_out: List[List[List[np.ndarray]]] = []
    count = 0
    for a, b in _runs(ink.any(axis=1), max(2, int(0.25 * tall))):
        band = g[a:b]
        h_band = b - a
        blobs = _runs((band > 0).any(axis=0), max(2, int(0.04 * h_band)))
        if not blobs:
            continue
        ink_amount = [(band[:, x0:x1] > 0).sum() for x0, x1 in blobs]
        floor = max(10, 0.05 * float(np.median(ink_amount)))
        blobs = [bl for bl, amount in zip(blobs, ink_amount) if amount >= floor]
        if not blobs:
            continue
        widths = [x1 - x0 for x0, x1 in blobs]
        med_w = float(np.median(widths))
        if len(blobs) >= 3:
            fixed = []
            for x0, x1 in blobs:
                ys = np.flatnonzero((band[:, x0:x1] > 0).any(axis=1))
                h = int(ys.max() - ys.min() + 1)
                w = x1 - x0
                if w > 1.5 * h and w > 1.8 * med_w:
                    k = max(2, min(round(w / med_w), round(w / (0.7 * h))))
                    fixed += _split_wide(band, x0, x1, k)
                else:
                    fixed.append((x0, x1))
            blobs = fixed
        crops = []
        for x0, x1 in blobs:
            piece = band[:, x0:x1]
            ys = np.flatnonzero((piece > 0).any(axis=1))
            crops.append((x0, x1, piece[ys.min():ys.max() + 1]))
        heights = [c[2].shape[0] for c in crops]
        gaps = [crops[i + 1][0] - crops[i][1] for i in range(len(crops) - 1)]
        mh = float(np.median(heights))
        space_at = max(0.4 * mh, 3.0 * float(np.median(gaps))) if len(gaps) >= 3 else 0.6 * mh
        words: List[List[np.ndarray]] = [[crops[0][2]]]
        for gap, c in zip(gaps, crops[1:]):
            if gap > space_at:
                words.append([])
            words[-1].append(c[2])
        count += sum(len(w) for w in words)
        lines_out.append(words)
        if count >= max_chars:
            break
    return lines_out
 
def to_28(piece: np.ndarray) -> np.ndarray:
    side = int(max(piece.shape) * 1.4)
    canvas = np.zeros((side, side), dtype=np.float32)
    oy, ox = (side - piece.shape[0]) // 2, (side - piece.shape[1]) // 2
    canvas[oy:oy + piece.shape[0], ox:ox + piece.shape[1]] = piece
    small = Image.fromarray(np.clip(canvas, 0, 255).astype("uint8")).resize((28, 28), Image.BOX)
    if (np.asarray(small) > 80).mean() < 0.11:
        small = small.filter(ImageFilter.MaxFilter(3))
    small = small.filter(ImageFilter.GaussianBlur(0.6))
    x = np.asarray(small, dtype=np.float32)
    return x / max(1.0, float(x.max()))
 
def ink_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img.convert("RGBA"))
    g = np.asarray(img.convert("L"), dtype=np.float32)
    if g.mean() > 127:
        g = 255.0 - g
    return np.where(g > 40, g, 0.0)
 
def fix_case(letters: List[str], heights: List[int]) -> List[str]:
    alpha = [i for i, c in enumerate(letters) if c.isalpha()]
    if len(alpha) < 2:
        return letters
    tall = max(heights[i] for i in alpha)
    if min(heights[i] for i in alpha) >= short_ratio * tall:
        return letters
    out = list(letters)
    for i in alpha:
        if i > 0 or heights[i] < short_ratio * tall:
            out[i] = out[i].lower()
    return out
 
datasets = ("emnist", "mnist")
charsets = {"emnist": emnist_chars, "mnist": mnist_chars}
 
def _find_files(dataset: str) -> Optional[Tuple[Path, Path]]:
    base = cfg.models_dir / f"handwriting_{dataset}"
    model, labels = base.with_suffix(".keras"), base.with_suffix(".labels.json")
    if model.exists() and labels.exists():
        return model, labels
    legacy, legacy_labels = cfg.handwriting_model_path, cfg.handwriting_model_path.with_suffix(".labels.json")
    if legacy.exists() and legacy_labels.exists():
        try:
            if len(json.loads(legacy_labels.read_text(encoding="utf-8"))) == len(charsets[dataset]):
                return legacy, legacy_labels
        except Exception:
            pass
    return None
 
_synced_pretrained = False
 
def sync_pretrained_models() -> None:
    global _synced_pretrained
    if _synced_pretrained:
        return
    _synced_pretrained = True
    repo_id = getattr(cfg, "partner_repo_id", "")
    if not repo_id or all(_find_files(d) for d in datasets):
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[handwriting] huggingface_hub not installed; skipping pretrained-model sync")
        return
    try:
        print(f"[handwriting] syncing pretrained models from {repo_id} ...")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(cfg.models_dir),
            token=getattr(cfg, "hf_token", None),
            allow_patterns=["handwriting_*.keras", "handwriting_*.labels.json"],
        )
        print("[handwriting] pretrained-model sync done")
    except Exception as e:
        print(f"[handwriting] pretrained-model sync skipped: {e}")
 
class HandwritingRecognizer:
    def __init__(self):
        self.models: Dict[str, Tuple[object, List[str]]] = {}
        self._load_lock = threading.Lock()
        self.status = "idle"
        self.message = ""
        self.progress = 0.0
        self._train_thread: Optional[threading.Thread] = None
        self._train_lock = threading.Lock()
 
    def _set(self, status: Optional[str] = None, message: Optional[str] = None, progress: Optional[float] = None):
        if status is not None:
            self.status = status
        if message is not None:
            self.message = message
        if progress is not None:
            self.progress = progress
 
    def info(self) -> Dict:
        if self.status in ("downloading", "training"):
            return {"status": self.status, "ready": False, "message": self.message, "progress": round(self.progress, 3)}
        have = [d for d in datasets if d in self.models or _find_files(d)]
        if not have:
            return {"status": "preparing", "ready": False, "message": "Getting ready ...", "progress": 0.0}
        names = {"emnist": "letters + digits (EMNIST)", "mnist": "digits only (MNIST)"}
        return {"status": "ready", "ready": True, "progress": 1.0,
                "message": "Ready: " + " and ".join(names[d] for d in have) + ".", "datasets": have}
 
    @staticmethod
    def _build(num_classes: int):
        import keras
        from keras import layers
        return keras.Sequential([
            layers.Input((28, 28, 1)),
            layers.RandomRotation(0.06), layers.RandomTranslation(0.08, 0.08), layers.RandomZoom(0.08),
            layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Flatten(), layers.Dropout(0.35),
            layers.Dense(256, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ])
 
    def _load_data(self, dataset: str):
        def report(msg: str, frac: float):
            self._set("downloading", msg, frac * 0.5)
 
        if dataset == "mnist":
            xt, yt, xv, yv = _load_mnist(report)
        elif dataset == "emnist":
            xt, yt, xv, yv = _load_emnist(report)
        else:
            raise ValueError("dataset must be 'mnist' or 'emnist'")
        prep = lambda x: (x.astype("float32") / 255.0)[..., None]
        return prep(xt), yt, prep(xv), yv, charsets[dataset]
 
    def train(self, dataset: str = "emnist", epochs: int = 5) -> Dict:
        self._set("downloading", f"Preparing the {dataset.upper()} data ...", 0.0)
        try:
            x, y, xv, yv, chars = self._load_data(dataset)
            import keras
            model = self._build(len(chars))
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            batch = 256
            steps = int(np.ceil(len(x) * 0.95 / batch))
            outer = self
 
            class Progress(keras.callbacks.Callback):
                epoch = 0
 
                def on_epoch_begin(self, epoch, logs=None):
                    self.epoch = epoch
 
                def on_train_batch_end(self, b, logs=None):
                    done = (self.epoch + (b + 1) / steps) / epochs
                    acc = (logs or {}).get("accuracy", 0.0)
                    outer._set("training", f"Training the model: epoch {self.epoch + 1} of {epochs} "
                                           f"(accuracy so far {acc:.0%})", 0.5 + 0.5 * done)
 
            self._set("training", "Training the model ...", 0.5)
            model.fit(x, y, epochs=epochs, batch_size=batch, validation_split=0.05, verbose=2, callbacks=[Progress()])
            _, acc = model.evaluate(xv, yv, verbose=0, batch_size=1024)
            base = cfg.models_dir / f"handwriting_{dataset}"
            model.save(base.with_suffix(".keras"))
            base.with_suffix(".labels.json").write_text(json.dumps(chars), encoding="utf-8")
            self.models[dataset] = (model, chars)
            self._set("ready", f"Ready ({dataset}, test accuracy {acc:.0%}).", 1.0)
            print(f"[handwriting] trained on {dataset}: test accuracy {acc:.1%}")
            return {"dataset": dataset, "epochs": epochs, "test_accuracy": round(float(acc), 4), "classes": len(chars)}
        except Exception as e:
            self._set("error", f"{type(e).__name__}: {e}", 0.0)
            raise
 
    def _get(self, dataset: str):
        if dataset in self.models:
            return self.models[dataset]
        with self._load_lock:
            if dataset not in self.models:
                files = _find_files(dataset)
                if files is None:
                    return None
                import keras
                model = keras.models.load_model(files[0])
                chars = json.loads(files[1].read_text(encoding="utf-8"))
                model(np.zeros((1, 28, 28, 1), dtype="float32"), training=False)
                self.models[dataset] = (model, chars)
                print(f"[handwriting] loaded the {dataset} model")
        return self.models[dataset]
 
    def _train_missing(self) -> None:
        sync_pretrained_models()
        for dataset, epochs in (("mnist", 3), ("emnist", 5)):
            if _find_files(dataset) is None:
                try:
                    self.train(dataset, epochs)
                except Exception as e:
                    print(f"[handwriting] automatic training of {dataset} failed: {e}")
 
    def _train_missing_in_background(self) -> None:
        if cfg.IS_HF:
            return
        with self._train_lock:
            if self._train_thread is not None and self._train_thread.is_alive():
                return
            if all(_find_files(d) for d in datasets):
                return
            self._train_thread = threading.Thread(target=self._train_missing, daemon=True, name="hw-train")
            self._train_thread.start()
 
    def autostart(self) -> None:
        sync_pretrained_models()
        for d in datasets:
            if _find_files(d):
                self._get(d)
        self._train_missing_in_background()
 
    def ensure_ready(self) -> Dict:
        self.autostart()
        return self.info()
 
    def prepare(self, dataset: str = "emnist") -> Dict:
        return self.ensure_ready()
 
    @staticmethod
    def analyse(image_bytes: bytes):
        lines = segment(ink_image(image_bytes), cfg.handwriting_max_chars)
        crops: List[np.ndarray] = []
        layout: List[List[List[int]]] = []
        for words in lines:
            layout.append([])
            for word in words:
                layout[-1].append(list(range(len(crops), len(crops) + len(word))))
                crops += word
        if not crops:
            return None, [], []
        x = np.stack([to_28(c) for c in crops])[..., None].astype("float32")
        return x, layout, [c.shape[0] for c in crops]
 
    @staticmethod
    def _predict(model, x: np.ndarray) -> np.ndarray:
        out = model(x, training=False)
        return np.asarray(out.numpy() if hasattr(out, "numpy") else out)
 
    def recognize(self, image_bytes: bytes, expected: str = "", dataset: str = "emnist", top_k: int = 3) -> Dict:
        dataset = dataset if dataset in datasets else "emnist"
        empty = {"ready": True, "text": "", "characters": [], "predictions": []}
        entry = self._get(dataset)
        if entry is None and cfg.IS_HF:
            return {**empty, "ready": False, "feedback": (
                "Handwriting model is not installed on this Space. Add handwriting_emnist.keras "
                "and handwriting_emnist.labels.json to your configured Hugging Face dataset repo, "
                "then set HANDWRITING_DATASET_ID (and HF_TOKEN if the repo is private)."
            )}
        if entry is None:
            self._train_missing_in_background()
            deadline = time.time() + 60
            while entry is None and time.time() < deadline:
                time.sleep(1)
                entry = self._get(dataset)
            if entry is None:
                if cfg.IS_HF:
                    return {**empty, "ready": False, "feedback": (
                        "Handwriting model is missing on this Space. Upload handwriting_emnist.keras "
                        "and handwriting_emnist.labels.json to the configured Hugging Face dataset repo, "
                        "then set HANDWRITING_DATASET_ID and HF_TOKEN in Space settings."
                    )}
                return {**empty, "ready": False, "feedback": "⏳ Still getting things ready - please try again in a minute."}
        model, chars = entry
        x, layout, heights = self.analyse(image_bytes)
        if x is None:
            return {**empty, "feedback": "The canvas looks empty - write something first."}
        probs = self._predict(model, x)
        characters = []
        for p in probs:
            order = np.argsort(p)[::-1][:top_k]
            alts = [{"char": chars[i], "confidence": round(float(p[i]), 4)} for i in order]
            characters.append({**alts[0], "alternatives": alts})
 
        text_lines = []
        for line in layout:
            words = []
            for word in line:
                fixed = fix_case([characters[i]["char"] for i in word], [heights[i] for i in word])
                for i, ch in zip(word, fixed):
                    characters[i]["char"] = ch
                words.append("".join(fixed))
            text_lines.append(" ".join(words))
        text = "\n".join(text_lines)
        worst = min(c["confidence"] for c in characters)
 
        if worst < cfg.handwriting_confidence_min:
            feedback = (f"My best reading is “{text}”, but I'm unsure about some letters (lowest confidence "
                        f"{worst:.0%}). Try writing larger and thicker, with clear gaps between letters.")
        else:
            feedback = f"I read this as “{text}”."
        expected = (expected or "").strip()
        if expected:
            same = " ".join(text.lower().split()) == " ".join(expected.lower().split())
            feedback += (f" ✅ That matches “{expected}” - nicely written!" if same
                         else f" ❌ That isn't “{expected}” yet - check the shapes and spacing and try again.")
        if dataset == "mnist":
            feedback += " ℹ️ This is the digits-only model, so letters can't be read - choose emnist for letters."
        elif text.isupper() and len(text) > 2:
            feedback += " (Tip: make tall letters like h, l, b clearly taller than a, e, o to get lower-case output.)"
        return {"ready": True, "text": text, "characters": characters,
                "predictions": characters[0]["alternatives"], "feedback": feedback}