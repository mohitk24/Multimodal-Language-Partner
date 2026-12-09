import time
from pathlib import Path
from typing import Dict, List, Optional
import socket
import configuration as cfg
import flashcards as fc
from conversation import LanguageEngine
 
def _prefer_ipv4() -> None:
    if getattr(socket, "_ipv4_first", False):
        return
    real = socket.getaddrinfo
 
    def ipv4_first(*args, **kwargs):
        return sorted(real(*args, **kwargs), key=lambda r: 0 if r[0] == socket.AF_INET else 1)
 
    socket.getaddrinfo = ipv4_first
    socket._ipv4_first = True
 
class LanguagePartnerApp:
    def __init__(self):
        if cfg.prefer_ipv4:
            _prefer_ipv4()
        self.engine = LanguageEngine()
        self._handwriting = None
        self.warm = False
        
    def chat(self, user: str, message: str, history: List[Dict], target: str, native: str,
             level: str = cfg.default_level, topic: str = "", speak: bool = True) -> Dict:
        if not message.strip():
            raise ValueError("Message is empty.")
        return self.engine.chat_turn(user, message.strip(), history, target, native, level, topic, speak)
 
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict:
        return self.engine.transcribe(audio_path, language)
 
    def ocr(self, image_bytes: bytes, language: str, translate_to: Optional[str] = None) -> Dict:
        return self.engine.read_image(image_bytes, language, translate_to)
 
    def audio_file(self, name: str) -> Optional[Path]:
        return self.engine.audio_path(name)
    
    def create_deck(self, user: str, name: str, text: str, language: str, native: str) -> Dict:
        return fc.build_deck(user, name, text, language, native, self.engine.translate_many)
 
    def decks(self, user: str) -> List[Dict]:
        return fc.list_decks(user)
 
    def deck(self, user: str, name: str) -> Dict:
        return fc.load_deck(user, name)
 
    def study(self, user: str, name: str) -> Dict:
        return fc.study_deck(user, name)
 
    def due(self, user: str, name: str, limit: int = 50) -> List[Dict]:
        return fc.due_cards(fc.load_deck(user, name), limit)
 
    def review(self, user: str, deck: str, card_id: str, rating: str) -> Dict:
        if rating not in cfg.srs_ratings:
            raise ValueError(f"rating must be one of {list(cfg.srs_ratings)}")
        return fc.review(user, deck, card_id, cfg.srs_ratings[rating])
 
    def delete_deck(self, user: str, name: str) -> None:
        fc.delete_deck(user, name)
 
    def quiz(self, user: str, deck: str, num_questions: int = 5) -> List[Dict]:
        return fc.make_quiz(user, deck, num_questions)
 
    def grade(self, questions: List[Dict], answers: List[str]) -> Dict:
        return fc.grade_quiz(questions, answers)
 
    def _hw(self):
        if self._handwriting is None:
            from handwriting import HandwritingRecognizer
            self._handwriting = HandwritingRecognizer()
        return self._handwriting
 
    def recognize_handwriting(self, image_bytes: bytes, expected: str = "", dataset: str = "emnist") -> Dict:
        return self._hw().recognize(image_bytes, expected, dataset)
 
    def handwriting_status(self) -> Dict:
        return self._hw().info()
 
    def open_handwriting(self) -> Dict:
        return self._hw().ensure_ready()
 
    def prepare_handwriting(self, dataset: str = "emnist") -> Dict:
        return self._hw().prepare(dataset)
 
    def train_handwriting(self, dataset: str = "mnist", epochs: int = 3) -> Dict:
        return self._hw().train(dataset, epochs)
 
    def warm_up(self) -> None:
        t0 = time.time()
        steps = (
            ("memory", lambda: self.engine.memory.recall("warmup", "hello")),
            ("partner", lambda: self.engine.partner.reply([], "hola", "spanish", "english", "A1", "", None, 8)),
            ("speech-to-text", self.engine.stt._load),
            ("handwriting", lambda: self._hw().autostart()),
        )
        for label, fn in steps:
            try:
                fn()
                print(f"[warm-up] {label} ready")
            except Exception as e:
                print(f"[warm-up] {label} skipped: {e}")
        self.warm = True
        print(f"[warm-up] finished in {time.time() - t0:.0f}s")
 
    def health(self) -> Dict:
        return {"status": "ok", "warm": self.warm, "preload": cfg.preload,
                "device": self.engine.partner.device, "model": self.engine.partner.model_name,
                "handwriting_loaded": self._handwriting is not None, "languages": cfg.language_names}
 
_instance: Optional[LanguagePartnerApp] = None
 
def get_app() -> LanguagePartnerApp:
    global _instance
    if _instance is None:
        _instance = LanguagePartnerApp()
    return _instance