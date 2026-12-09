import os
os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE", "0")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
import socket
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
 
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
hf_cache_first = os.getenv("HF_CACHE_FIRST", "1") == "1"
 
def _is_hf_space() -> bool:
    return bool(
        os.environ.get("HF_SPACE")
        or os.environ.get("SPACE_ID")
        or os.environ.get("SPACE_HOST")
    )
 
IS_HF = _is_hf_space()
 
base_dir = Path(__file__).resolve().parent
data_dir = Path(os.getenv("DATA_DIR", base_dir / "data"))
decks_dir = data_dir / "decks"
audio_dir = data_dir / "audio"
chroma_dir = data_dir / "chroma"
models_dir = data_dir / "models"
for _d in (decks_dir, audio_dir, chroma_dir, models_dir):
    _d.mkdir(parents=True, exist_ok=True)
 
def _pick_free_port(preferred: int = 7860) -> int:
    env_port = os.getenv("PORT")
    if env_port:
        return int(env_port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])
 
host = os.getenv("HOST", "0.0.0.0")
port = int(os.getenv("PORT", "7860"))
preload = os.getenv("PRELOAD", "0" if IS_HF else "1") == "1"
 
api_prefix = "/api"
backend_url = os.getenv("BACKEND_URL", f"http://127.0.0.1:{port}").rstrip("/")
 
qwen_model_name = os.getenv("QWEN_MODEL_NAME", "auto")
qwen_gpu_model = "Qwen/Qwen2.5-1.5B-Instruct"
qwen_cpu_model = "Qwen/Qwen2.5-0.5B-Instruct"
whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
whisper_device = os.getenv("WHISPER_DEVICE", "cpu")
whisper_compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
whisper_beam_size = 1
 
gen_max_new_tokens = 80
gen_temperature = 0.7
gen_top_p = 0.9
gen_repetition_penalty = 1.05
history_turns = 6
handwriting_model_path = models_dir / "handwriting.keras"
handwriting_confidence_min = 0.60
handwriting_max_chars = 60
emnist_url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
emnist_mirror_url = os.getenv(
    "EMNIST_MIRROR_URL",
    "https://huggingface.co/datasets/Yassineskiker/EMNIST/resolve/main/gzip.zip",
)
 
translator = os.getenv("TRANSLATOR", "qwen")
net_timeout = 5.0
tts_timeout = 8.0
memory_timeout = 3.0
breaker_seconds = 300
prefer_ipv4 = os.getenv("PREFER_IPV4", "1") == "1"

def _has_spaces_gpu() -> bool:
    if not IS_HF:
        return False
    explicit = os.getenv("USE_SPACES_GPU", "").strip()
    if explicit in ("0", "false", "no"):
        return False
    if explicit in ("1", "true", "yes"):
        return True
    try:
        import spaces
        return True
    except ImportError:
        return False

use_spaces_gpu = _has_spaces_gpu()
 
chroma_collection = "conversation_memory"
memory_recall_k = 3
 
_offline_env = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
if _offline_env in ("1", "true", "yes"):
    os.environ["HF_HUB_OFFLINE"] = "1"
elif _offline_env in ("0", "false", "no"):
    os.environ["HF_HUB_OFFLINE"] = "0"
else:
    os.environ["HF_HUB_OFFLINE"] = "0" if IS_HF else os.environ.get("HF_HUB_OFFLINE", "0")

partner_repo_id = os.getenv("PARTNER_ID", "mohitk24/Partner-Dataset")
hf_token = os.getenv("HF_TOKEN")
 
languages = {
    "english":  {"code": "en", "whisper": "en", "tts": "en",    "tesseract": "eng",     "translate": "en"},
    "spanish":  {"code": "es", "whisper": "es", "tts": "es",    "tesseract": "spa",     "translate": "es"},
    "german":   {"code": "de", "whisper": "de", "tts": "de",    "tesseract": "deu",     "translate": "de"},
    "russian":  {"code": "ru", "whisper": "ru", "tts": "ru",    "tesseract": "rus",     "translate": "ru"},
    "japanese": {"code": "ja", "whisper": "ja", "tts": "ja",    "tesseract": "jpn",     "translate": "ja"},
    "chinese":  {"code": "zh", "whisper": "zh", "tts": "zh-CN", "tesseract": "chi_sim", "translate": "zh-CN"},
    "korean":   {"code": "ko", "whisper": "ko", "tts": "ko",    "tesseract": "kor",     "translate": "ko"},
}
 
language_names = list(languages.keys())
select_language = "Select a Language"
default_target = ""
default_native = ""
no_space_languages = {"chinese", "japanese"}
 
examples = {
    "english":  ("Hola, ¿cómo estás?", "I'm doing great, thanks! How was your day?"),
    "spanish":  ("Hello, how are you?", "¡Muy bien, gracias! ¿Y tú? ¿Qué hiciste hoy?"),
    "german":   ("Hello, how are you?", "Mir geht es gut, danke! Und dir? Was hast du heute gemacht?"),
    "russian":  ("Hello, how are you?", "У меня всё хорошо, спасибо! А у тебя? Что ты делал сегодня?"),
    "japanese": ("Hello, how are you?", "元気です、ありがとう！あなたは？今日は何をしましたか？"),
    "chinese":  ("Hello, how are you?", "我很好，谢谢！你呢？你今天做了什么？"),
    "korean":   ("Hello, how are you?", "저는 잘 지내요, 감사합니다! 당신은요? 오늘 뭐 했어요?"),
}
 
cefr_levels = ["A1", "A2", "B1", "B2", "C1", "C2"]
default_level = "B1"
cefr_prompts = {
    "A1": "Use extremely short, simple sentences (max 8 words) and only the 50 most common words.",
    "A2": "Use simple sentences and common everyday vocabulary.",
    "B1": "Use moderately complex sentences and conversational vocabulary.",
    "B2": "Use natural, fluent sentences with richer vocabulary, but stay conversational and brief.",
    "C1": "Use complex, advanced sentences with nuanced expressions, but stay conversational and brief.",
    "C2": "Use sophisticated, near-native language, but keep replies short like a real friend would.",
}
 
srs_start_ease = 2.5
srs_min_ease = 1.3
srs_ratings = {"Again": 1, "Hard": 3, "Good": 4, "Easy": 5}