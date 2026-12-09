import json
import re
import time
import unicodedata
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional
import configuration as cfg

def _deck_path(user: str, name: str) -> Path:
    safe = re.sub(r"[^\w\-]", "_", name.strip())
    folder = cfg.decks_dir / re.sub(r"[^\w\-]", "_", user.strip())
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{safe}.json"

def _all_deck_paths(user: str) -> List[Path]:
    folder = cfg.decks_dir / re.sub(r"[^\w\-]", "_", user.strip())
    if not folder.exists():
        return []
    return sorted(folder.glob("*.json"))

def _load_raw(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Deck not found: {path.stem}")
    return json.loads(path.read_text(encoding="utf-8"))

def _save_raw(path: Path, data: Dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def _today() -> str:
    return date.today().isoformat()

def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").strip().lower())
    return "".join(c for c in s if not unicodedata.combining(c))

def _sm2(card: Dict, ease: int) -> Dict:
    card = dict(card)
    n = card.get("n", 0)
    ef = card.get("ef", cfg.srs_start_ease)
    interval = card.get("interval", 0)

    if ease < 3:
        n, interval = 0, 1
    else:
        ef = max(cfg.srs_min_ease, ef + 0.1 - (5 - ease) * (0.08 + (5 - ease) * 0.02))
        if n == 0:
            interval = 1
        elif n == 1:
            interval = 6
        else:
            interval = round(interval * ef)
        n += 1

    due = (date.today() + timedelta(days=interval)).isoformat()
    card.update(n=n, ef=round(ef, 4), interval=interval, due=due,
                reviews=card.get("reviews", 0) + 1, last_ease=ease)
    return card

def _tokenise(text: str, language: str) -> List[str]:
    lang = language.lower()
    if lang in cfg.no_space_languages:
        try:
            if lang == "chinese":
                import jieba
                return [w.strip() for w in jieba.cut(text) if w.strip() and not w.isspace()]
        except ImportError:
            pass
        return [c for c in text if not c.isspace()]
    return re.findall(r"[^\W\d_']{2,}", text.lower())

def _extract_words(text: str, language: str, max_words: int = 15) -> List[str]:
    tokens = _tokenise(text, language)
    seen, out = set(), []
    for w in tokens:
        k = _fold(w)
        if k and k not in seen:
            seen.add(k)
            out.append(w)
        if len(out) >= max_words:
            break
    return out

def build_deck(user: str, name: str, text: str, language: str, native: str,
               translate_many: Callable[[List[str], str, str], Dict[str, str]]) -> Dict:
    words = _extract_words(text, language, max_words=15)
    if not words:
        return {"deck": name, "added": 0, "total": 0}

    translations = translate_many(words, language, native)

    path = _deck_path(user, name)
    data = _load_raw(path) if path.exists() else {
        "name": name, "language": language, "native": native,
        "created": _today(), "cards": []
    }

    existing_fronts = {_fold(c["front"]) for c in data["cards"]}
    added = 0
    for w in words:
        back = translations.get(w, "")
        if not back or _fold(w) in existing_fronts:
            continue
        data["cards"].append({
            "id": uuid.uuid4().hex,
            "front": w,
            "back": back,
            "n": 0,
            "ef": cfg.srs_start_ease,
            "interval": 0,
            "due": _today(),
            "reviews": 0,
            "last_ease": None,
            "difficulty": 0.5,
        })
        existing_fronts.add(_fold(w))
        added += 1

    _save_raw(path, data)
    return {"deck": name, "added": added, "total": len(data["cards"])}

def list_decks(user: str) -> List[Dict]:
    out = []
    for p in _all_deck_paths(user):
        try:
            d = _load_raw(p)
            due_count = sum(1 for c in d["cards"] if c.get("due", "9999") <= _today())
            out.append({
                "name": d["name"],
                "language": d.get("language", ""),
                "native": d.get("native", ""),
                "total": len(d["cards"]),
                "due": due_count,
                "created": d.get("created", ""),
            })
        except Exception:
            continue
    return out

def load_deck(user: str, name: str) -> Dict:
    path = _deck_path(user, name)
    data = _load_raw(path)
    return {
        "name": data["name"],
        "language": data.get("language", ""),
        "native": data.get("native", ""),
        "cards": data["cards"],
    }

def study_deck(user: str, name: str) -> Dict:
    return load_deck(user, name)

def due_cards(deck: Dict, limit: int = 50) -> List[Dict]:
    today = _today()
    due = [c for c in deck["cards"] if c.get("due", "9999") <= today]
    return due[:limit]

def review(user: str, deck_name: str, card_id: str, ease: int) -> Dict:
    path = _deck_path(user, deck_name)
    data = _load_raw(path)
    for i, card in enumerate(data["cards"]):
        if card["id"] == card_id:
            data["cards"][i] = _sm2(card, ease)
            _save_raw(path, data)
            return data["cards"][i]
    raise KeyError(f"Card {card_id!r} not found in deck {deck_name!r}")

def delete_deck(user: str, name: str) -> None:
    path = _deck_path(user, name)
    if path.exists():
        path.unlink()

def make_quiz(user: str, deck_name: str, num_questions: int = 5) -> List[Dict]:
    deck = load_deck(user, deck_name)
    cards = deck["cards"]
    if not cards:
        return []

    import random
    sample = random.sample(cards, min(num_questions, len(cards)))
    all_backs = [c["back"] for c in cards]
    questions = []

    for card in sample:
        if len(all_backs) >= 4:
            distractors = random.sample([b for b in all_backs if b != card["back"]], 3)
            choices = distractors + [card["back"]]
            random.shuffle(choices)
            q_type = "mc"
        else:
            choices = []
            q_type = "text"

        questions.append({
            "id": uuid.uuid4().hex,
            "type": q_type,
            "prompt": card["front"],
            "answer": card["back"],
            "choices": choices,
            "difficulty": card.get("difficulty", 0.5),
            "card_id": card["id"],
        })

    return questions

def grade_quiz(questions: List[Dict], answers: List[str]) -> Dict:
    results = []
    score = 0
    for q, ans in zip(questions, answers):
        correct = _fold(q["answer"]) == _fold(ans or "")
        if correct:
            score += 1
        results.append({
            "id": q["id"],
            "correct": correct,
            "given": ans,
            "expected": q["answer"],
        })
    return {"results": results, "score": score, "total": len(questions)}