import tempfile
import threading
import traceback
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn
import configuration as cfg
from app import get_app
 
class ChatTurn(BaseModel):
    role: str
    content: str
 
class ChatRequest(BaseModel):
    user: str = "guest"
    message: str
    history: List[ChatTurn] = Field(default_factory=list)
    target_language: str = cfg.default_target
    native_language: str = cfg.default_native
    level: str = cfg.default_level
    topic: str = ""
    speak: bool = True
 
class ChatResponse(BaseModel):
    reply: str
    translation: str = ""
    audio_url: Optional[str] = None
    browser_voice: bool = False
    warnings: List[str] = Field(default_factory=list)
 
class TranscribeResponse(BaseModel):
    text: str
    language: str
    confidence: float
 
class OcrResponse(BaseModel):
    text: str
    translation: str = ""
    warning: str = ""
 
class DeckRequest(BaseModel):
    user: str = "guest"
    name: str
    text: str
    language: str = cfg.default_target
    native_language: str = cfg.default_native
 
class ReviewRequest(BaseModel):
    user: str = "guest"
    deck: str
    card_id: str
    rating: str = Field(description="Again, Hard, Good or Easy")
 
class QuizRequest(BaseModel):
    user: str = "guest"
    deck: str
    num_questions: int = Field(5, ge=1, le=20)
 
class GradeRequest(BaseModel):
    questions: List[Dict]
    answers: List[str]
 
class PrepareRequest(BaseModel):
    dataset: str = "emnist"
 
class TrainRequest(BaseModel):
    dataset: str = "mnist"  # or "emnist"
    epochs: int = Field(3, ge=1, le=30)
 
def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError, FileNotFoundError) as e:
        raise HTTPException(status_code=400 if not isinstance(e, FileNotFoundError) else 404, detail=str(e).strip("'"))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
 
def _save_upload(file: UploadFile) -> str:
    suffix = Path(file.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
        return tmp.name
 
router = APIRouter(prefix=cfg.api_prefix)
brain = get_app()
if cfg.preload:
    threading.Thread(target=brain.warm_up, daemon=True, name="warm-up").start()
 
@router.get("/")
def home():
    return {"message": "Multimodal Language Partner API is running", "docs": "/docs"}
 
@router.get("/health")
def health():
    return brain.health()
 
@router.get("/languages")
def languages():
    return {"languages": cfg.language_names, "levels": cfg.cefr_levels}
 
@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    out = _run(brain.chat, req.user, req.message, [t.model_dump() for t in req.history],
               req.target_language, req.native_language, req.level, req.topic, req.speak)
    url = f"{cfg.api_prefix}/audio/{out['audio']}" if out["audio"] else None
    return ChatResponse(reply=out["reply"], translation=out["translation"], audio_url=url,
                        browser_voice=out.get("browser_voice", False), warnings=out.get("warnings", []))
 
@router.get("/audio/{name}")
def audio(name: str):
    path = brain.audio_file(name)
    if path is None:
        raise HTTPException(404, "Audio not found")
    return FileResponse(path, media_type="audio/mpeg")
 
@router.post("/transcribe", response_model=TranscribeResponse)
def transcribe(file: UploadFile = File(...), language: str = Form("")):
    path = _save_upload(file)
    try:
        return _run(brain.transcribe, path, language or None)
    finally:
        Path(path).unlink(missing_ok=True)
 
@router.post("/ocr", response_model=OcrResponse)
def ocr(file: UploadFile = File(...), language: str = Form(cfg.default_target),
        translate_to: str = Form("")):
    return _run(brain.ocr, file.file.read(), language, translate_to or None)
 
@router.post("/decks")
def create_deck(req: DeckRequest):
    return _run(brain.create_deck, req.user, req.name, req.text, req.language, req.native_language)
 
@router.get("/decks/{user}")
def list_decks(user: str):
    return {"decks": _run(brain.decks, user)}
 
@router.get("/decks/{user}/{name}")
def get_deck(user: str, name: str):
    return _run(brain.deck, user, name)
 
@router.get("/decks/{user}/{name}/study")
def study_deck(user: str, name: str):
    return _run(brain.study, user, name)
 
@router.get("/decks/{user}/{name}/due")
def due_cards(user: str, name: str):
    return {"cards": _run(brain.due, user, name)}
 
@router.post("/decks/review")
def review(req: ReviewRequest):
    return _run(brain.review, req.user, req.deck, req.card_id, req.rating)
 
@router.delete("/decks/{user}/{name}")
def delete_deck(user: str, name: str):
    _run(brain.delete_deck, user, name)
    return {"deleted": name}
 
@router.post("/quiz")
def make_quiz(req: QuizRequest):
    return {"questions": _run(brain.quiz, req.user, req.deck, req.num_questions)}
 
@router.post("/quiz/grade")
def grade_quiz(req: GradeRequest):
    return _run(brain.grade, req.questions, req.answers)
 
@router.post("/handwriting/recognize")
def handwriting_recognize(file: UploadFile = File(...), expected: str = Form(""), dataset: str = Form("emnist")):
    return _run(brain.recognize_handwriting, file.file.read(), expected, dataset)
 
@router.get("/handwriting/status")
def handwriting_status():
    return _run(brain.handwriting_status)
 
@router.post("/handwriting/open")
def handwriting_open():
    return _run(brain.open_handwriting)
 
@router.post("/handwriting/prepare")
def handwriting_prepare(req: PrepareRequest):
    return _run(brain.prepare_handwriting, req.dataset)
 
@router.post("/handwriting/train")
def handwriting_train(req: TrainRequest):
    return _run(brain.train_handwriting, req.dataset, req.epochs)
 
api = FastAPI(title="Multimodal Language Partner API", version="1.0")
api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
api.include_router(router)
 
@api.get("/manifest.json", include_in_schema=False)
def manifest():
    return {"name": "Multimodal Language Partner", "short_name": "LangPartner", "start_url": "/", "display": "standalone",
            "background_color": "#070b14", "theme_color": "#6366f1", "icons": []}
 
if __name__ == "__main__":
    uvicorn.run(
        api,
        host=cfg.host,
        port=int(__import__("os").getenv("PORT", "8000")),
        log_level="info",
    )