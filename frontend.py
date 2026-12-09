import os
import html
import json
import re
import tempfile
import warnings
import base64

try:
    import asyncio.base_events as _abe
    _orig_del = _abe.BaseEventLoop.__del__
    def _quiet_del(self):
        try:
            _orig_del(self)
        except Exception:
            pass
    _abe.BaseEventLoop.__del__ = _quiet_del
except Exception:
    pass

import configuration as cfg
if cfg.use_spaces_gpu:
    import spaces
import gradio as gr
import httpx
from backend import api, brain
 
warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*(Gradio 6|gradio 6).*")
 
sel = cfg.select_language
sel_level = "Select Level"
sel_deck = "Select a Deck"
langs = [sel] + [l.title() for l in cfg.language_names]
levels = [sel_level] + cfg.cefr_levels
code_to_name = {v["whisper"]: k.title() for k, v in cfg.languages.items()}
user = "guest"
 
level_start, study_step, quiz_up, quiz_down = 0.5, 0.2, 0.2, 0.12
 
def make(cls, **kw):
    while True:
        try:
            return cls(**kw)
        except TypeError as e:
            m = re.search(r"unexpected keyword argument '(\w+)'", str(e))
            if not m or m.group(1) not in kw:
                raise
            kw.pop(m.group(1))
 
def _file_bytes(files, key="file"):
    item = (files or {}).get(key)
    if item is None:
        raise ValueError("No file was uploaded.")
    if isinstance(item, tuple):
        item = item[-1]
    if isinstance(item, bytes):
        return item
    if hasattr(item, "read"):
        data = item.read()
        try:
            item.seek(0)
        except Exception:
            pass
        return data
    raise ValueError("Unsupported uploaded file type.")

def call(method: str, path: str, **kw):
    method, path = method.upper(), path.strip("/")
    payload, data, files = kw.get("json") or {}, kw.get("data") or {}, kw.get("files") or {}
    try:
        if method == "GET" and path == "decks/guest":
            return {"decks": brain.decks("guest")}
        if method == "GET" and path.startswith("decks/"):
            parts = path.split("/")
            who, deck = parts[1], "/".join(parts[2:])
            if deck.endswith("/study"):
                return brain.study(who, deck[:-6])
            if deck.endswith("/due"):
                return {"cards": brain.due(who, deck[:-4])}
            return brain.deck(who, deck)
        if method == "POST" and path == "chat":
            out = brain.chat(payload.get("user", user), payload["message"], payload.get("history", []),
                             payload.get("target_language", cfg.default_target), payload.get("native_language", cfg.default_native),
                             payload.get("level", cfg.default_level), payload.get("topic", ""), payload.get("speak", True))
            audio_url = f"{cfg.api_prefix}/audio/{out['audio']}" if out.get("audio") else None
            return {"reply": out.get("reply", ""), "translation": out.get("translation", ""),
                    "audio_url": audio_url, "browser_voice": out.get("browser_voice", False), "warnings": out.get("warnings", [])}
        if method == "POST" and path == "transcribe":
            import tempfile
            from pathlib import Path
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(_file_bytes(files)); tmp_path = tmp.name
            try:
                return brain.transcribe(tmp_path, data.get("language") or None)
            finally:
                Path(tmp_path).unlink(missing_ok=True)
        if method == "POST" and path == "ocr":
            return brain.ocr(_file_bytes(files), data.get("language", cfg.default_target), data.get("translate_to") or None)
        if method == "POST" and path == "decks":
            return brain.create_deck(payload.get("user", user), payload["name"], payload["text"],
                                     payload.get("language", cfg.default_target), payload.get("native_language", cfg.default_native))
        if method == "POST" and path == "decks/review":
            return brain.review(payload.get("user", user), payload["deck"], payload["card_id"], payload["rating"])
        if method == "POST" and path == "quiz":
            return {"questions": brain.quiz(payload.get("user", user), payload["deck"], int(payload.get("num_questions", 5)))}
        if method == "POST" and path == "quiz/grade":
            return brain.grade(payload["questions"], payload["answers"])
        if method == "POST" and path == "handwriting/open":
            return brain.open_handwriting()
        if method == "POST" and path == "handwriting/recognize":
            return brain.recognize_handwriting(_file_bytes(files), data.get("expected", ""), data.get("dataset", "emnist"))
        if method == "GET" and path == "handwriting/status":
            return brain.handwriting_status()
        raise ValueError(f"Unsupported internal operation: {method} /{path}")
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc

def fetch_audio(url):
    if not url:
        return None
    name = str(url).rsplit("/", 1)[-1]
    path = brain.audio_file(name)
    return str(path) if path and path.exists() else None

def pick(value, what: str, required: bool = True) -> str:
    v = (value or "").strip()
    if not v or v == sel:
        if required:
            raise gr.Error(f"Please choose {what} first - the dropdown still says '{sel}'.")
        return ""
    return v.lower()
 
def pick_level(value) -> str:
    v = (value or "").strip()
    if not v or v == sel_level:
        raise gr.Error(f"Please choose your level first - the dropdown still says '{sel_level}'.")
    return v
 
def lang_dropdown(label: str, **kw):
    return gr.Dropdown(langs, value=sel, label=label, **kw)
 
def pick_deck(value) -> str:
    v = (value or "").strip()
    if not v or v == sel_deck:
        raise gr.Error(f"Please select a deck first - the dropdown still says '{sel_deck}'.")
    return v
 
def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("value") or "")
    if isinstance(content, (list, tuple)):
        return " ".join(_text(c) for c in content).strip()
    return str(content or "")
 
def _clean_history(history):
    return [{"role": m["role"], "content": _text(m.get("content"))}
            for m in (history or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
 
def _deck_choices():
    return [d["name"] for d in call("GET", f"/decks/{user}")["decks"]]
 
def level_name(x: float) -> str:
    return "Easy" if x < 0.34 else "Medium" if x < 0.67 else "Hard"
 
def pick_closest(items, used, level):
    free = [it for it in items if it["id"] not in used]
    return min(free, key=lambda it: abs(it["difficulty"] - level)) if free else None
 
def on_mic(audio_path):
    if not audio_path:
        return gr.update()
    with open(audio_path, "rb") as f:
        out = call("POST", "/transcribe", files={"file": ("rec.wav", f)}, data={"language": ""})
    if not out["text"]:
        gr.Warning("Couldn't hear anything - try again a bit closer to the mic.")
    else:
        gr.Info(f"Heard {code_to_name.get(out.get('language'), out.get('language', 'speech'))}.")
    return out["text"]
 
no_native_hint = "ℹ️ Pick **My language** to see what each reply means."
 
def _gpu_chat_request(payload: dict) -> dict:
    return call("POST", "/chat", json=payload)

if cfg.use_spaces_gpu:
    @spaces.GPU(duration=60)
    def on_send_gpu(msg, history, target, native, level, topic, speak):
        return on_send(msg, history, target, native, level, topic, speak)

    @spaces.GPU(duration=60)
    def _gpu_create_deck(user_, name, text, language, native_language):
        return brain.create_deck(user_, name, text, language, native_language)

    @spaces.GPU(duration=30)
    def _gpu_run_ocr(file_bytes, language, translate_to):
        return brain.ocr(file_bytes, language, translate_to)

else:
    def on_send_gpu(msg, history, target, native, level, topic, speak):
        return on_send(msg, history, target, native, level, topic, speak)

    def _gpu_create_deck(user_, name, text, language, native_language):
        return brain.create_deck(user_, name, text, language, native_language)

    def _gpu_run_ocr(file_bytes, language, translate_to):
        return brain.ocr(file_bytes, language, translate_to)
 
def on_send(msg, history, target, native, level, topic, speak):
    history = _clean_history(history)
    if not msg or not msg.strip():
        return history, msg, gr.update(), gr.update(), gr.update(), ""
    target_name = pick(target, "the language you're learning ('I'm learning')")
    native_name = pick(native, "", required=False)
    level_name_ = pick_level(level)
    out = _gpu_chat_request({
        "user": user, "message": msg, "history": history, "target_language": target_name,
        "native_language": native_name, "level": level_name_, "topic": topic or "", "speak": speak,
    })
    for w in out.get("warnings", []):
        gr.Warning(w)
    history += [{"role": "user", "content": msg}, {"role": "assistant", "content": out["reply"]}]
    if out["translation"]:
        meaning = f"💡 **Meaning ({native}):** {out['translation']}"
    else:
        meaning = "" if native_name else no_native_hint
    payload = json.dumps([cfg.languages[target_name]["tts"], out["reply"]]) if out.get("browser_voice") else ""
    return history, "", meaning, fetch_audio(out.get("audio_url")), None, payload
 
def save_chat_deck(history, deck_name, target, native):
    history = _clean_history(history)
    text = "\n".join(m["content"] for m in history if m["role"] == "assistant")
    if not text:
        raise gr.Error("Have a short conversation first.")
    try:
        out = _gpu_create_deck(user, deck_name or "conversation", text,
                               pick(target, "the language you're learning"),
                               pick(native, "'My language'"))
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc
    return f"✅ Added {out['added']} new cards to **{out['deck']}** ({out['total']} total)."
 
def run_ocr(image_path, language, translate_to):
    if not image_path:
        raise gr.Error("Upload or drop in a photo first.")
    lang = pick(language, "the language the text is written in ('Text is in')")
    to = pick(translate_to, "", required=False)
    with open(image_path, "rb") as f:
        file_bytes = f.read()
    try:
        out = _gpu_run_ocr(file_bytes, lang, to or None)
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc
    if out.get("warning"):
        gr.Warning(out["warning"])
    elif not to:
        gr.Info("Text read. Pick a 'Translate to' language to get a translation too.")
    return out["text"], out["translation"]
 
def ocr_to_deck(text, deck_name, language, native):
    if not text or not text.strip():
        raise gr.Error("Run the text reader first.")
    try:
        out = _gpu_create_deck(user, deck_name or "ocr", text,
                               pick(language, "the language the text is written in"),
                               pick(native, "a 'Translate to' language"))
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc
    return f"✅ Added {out['added']} new cards to **{out['deck']}** ({out['total']} total)."

def create_deck(name, text, language, native):
    if not name or not name.strip():
        raise gr.Error("Name your deck.")
    if not text or not text.strip():
        raise gr.Error("Paste some text to learn from.")
    try:
        out = _gpu_create_deck(user, name, text,
                               pick(language, "the text's language ('Text language')"),
                               pick(native, "a 'Translate to' language"))
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc
    names = [sel_deck] + _deck_choices()
    return (f"✅ Added {out['added']} new cards to **{out['deck']}** ({out['total']} total). "
            "Choose it in the Deck list and press Start to study it.",
            gr.update(choices=names), gr.update(choices=names))
 
def refresh_decks(cur_fc=None, cur_qz=None):
    try:
        names = _deck_choices()
    except gr.Error as e:
        gr.Warning(f"Couldn't load your decks: {e}")
        names = []
    choices = [sel_deck] + names
    keep = lambda cur: cur if cur in choices else sel_deck
    return gr.update(choices=choices, value=keep(cur_fc)), gr.update(choices=choices, value=keep(cur_qz))
 
def _esc(x) -> str:
    return html.escape(str(x if x is not None else ""))
 
def _card_html(state) -> str:
    if not state:
        return ("<div class='fc-top'><span></span></div><div class='flip-empty'><div class='big'>🗂️</div>"
                "<div>Select a deck above, then press <b>Start</b> to study</div></div>")
    cards = {c["id"]: c for c in state["cards"]}
    n_ok = sum(state["results"].values())
    n_bad = len(state["results"]) - n_ok
    top = (f"<div class='fc-top'><span class='chip lvl-{level_name(state['level']).lower()}'>"
           f"{level_name(state['level'])}</span><span class='muted'>Card {min(state['pos'] + 1, len(state['history']))}"
           f" of {len(state['cards'])}</span><span class='score'><b class='ok'>✔ {n_ok}</b>"
           f"<b class='bad'>✘ {n_bad}</b></span></div>")
    if state["done"]:
        pct = round(100 * n_ok / max(1, len(state["results"])))
        return (top + f"<div class='flip-empty'><div class='big'>🎉</div><div>Round complete: <b>{n_ok}</b> of "
                f"<b>{len(state['results'])}</b> correct ({pct}%)</div><div class='muted'>Press ◀ Previous to review, "
                "or Start to go again.</div></div>")
    card = cards[state["history"][state["pos"]]]
    checked = " checked" if card["id"] in state["results"] else ""
    return (top + f"<label class='flip'><input type='checkbox'{checked}><div class='flip-inner'>"
            f"<div class='face front'><span class='tag'>{_esc(state['lang'])}</span>"
            f"<div class='word'>{_esc(card['front'])}</div><span class='hint'>tap the card to flip</span></div>"
            f"<div class='face back'><span class='tag'>{_esc(state['lang'])}</span>"
            f"<div class='word small'>{_esc(card['front'])}</div><div class='arrow'>↓</div>"
            f"<span class='tag'>{_esc(state['native'])}</span><div class='word'>{_esc(card['back'])}</div></div>"
            "</div></label>")
 
def _study_out(state, msg=""):
    return state, _card_html(state), msg, gr.update(visible=state is not None)
 
def reset_study(_deck=None):
    return _study_out(None, "")
 
def reset_flashcards():
    try:
        names = _deck_choices()
    except gr.Error:
        names = []
    return (gr.update(choices=[sel_deck] + names, value=sel_deck), *reset_study())
 
def start_study(deck):
    if not deck or deck == sel_deck:
        return _study_out(None, "Select a deck to begin.")
    data = call("GET", f"/decks/{user}/{deck}/study")
    if not data["cards"]:
        return _study_out(None, "This deck has no cards yet.")
    first = pick_closest(data["cards"], set(), level_start)
    state = {"deck": deck, "lang": data["language"].title(), "native": data["native"].title(),
             "cards": data["cards"], "history": [first["id"]], "pos": 0, "level": level_start,
             "results": {}, "done": False}
    return _study_out(state, "Tap the card to flip it, mark ✘ Incorrect or ✔ Correct, then press Next.")
 
def _advance(state):
    state = {**state, "history": list(state["history"])}
    if state["pos"] + 1 < len(state["history"]):
        state["pos"] += 1
        return state
    nxt = pick_closest(state["cards"], set(state["history"]), state["level"])
    if nxt is None:
        state["done"] = True
    else:
        state["history"].append(nxt["id"])
        state["pos"] += 1
    return state
 
def _make_answer(correct: bool):
    def answer(state):
        if not state or state["done"]:
            raise gr.Error("Select a deck first (then press Start to begin).")
        card_id = state["history"][state["pos"]]
        if card_id in state["results"]:
            gr.Warning("You already marked this card - press Next ▶.")
            return _study_out(state, "Already marked - press Next ▶.")
        call("POST", "/decks/review", json={"user": user, "deck": state["deck"], "card_id": card_id,
                                            "rating": "Good" if correct else "Again"})
        step = study_step if correct else -study_step
        state = {**state, "results": {**state["results"], card_id: correct},
                 "level": min(1.0, max(0.0, state["level"] + step))}
        return _study_out(state, ("Getting tougher 💪" if correct else "Let's go a little easier 🌱") + " - press Next ▶")
    return answer
 
def study_next(state):
    if not state or state["done"]:
        raise gr.Error("Select a deck first (then press Start to begin).")
    if state["history"][state["pos"]] not in state["results"]:
        gr.Warning("Mark this card ✘ Incorrect or ✔ Correct first.")
        return _study_out(state, "Mark the card ✘ Incorrect or ✔ Correct to unlock Next ▶.")
    return _study_out(_advance(state))
 
def study_prev(state):
    if not state:
        raise gr.Error("Select a deck first.")
    state = dict(state)
    if state["done"]:
        state["done"] = False
    else:
        state["pos"] = max(0, state["pos"] - 1)
    return _study_out(state)
 
def show_cards(deck):
    deck = pick_deck(deck)
    cards = call("GET", f"/decks/{user}/{deck}")["cards"]
    return [[c["front"], c["back"], c["due"], c["interval"], c["reviews"]] for c in cards]
 
n_opt = 4
 
qz_placeholder = ("<div class='qz-final'><div class='big'>🧠</div><div>Select a deck and press "
                  "<b>Start</b></div></div>")
 
def _quiz_view(state, feedback=""):
    hide = gr.update(visible=False)
    if state["done"]:
        n = len(state["asked"])
        pct = round(100 * state["score"] / max(1, n))
        head = (f"<div class='qz-final'><div class='big'>🏁</div><div>Score: <b>{state['score']}</b> / {n} "
                f"({pct}%)</div><div class='muted'>You finished at <b>{level_name(state['level'])}</b> level. "
                "Click <b>Start</b> to try again.</div></div>")
        return (state, head, hide, *[hide] * n_opt, hide, hide, feedback)
    q = state["cur"]
    head = (f"<div class='qz-top'><span class='chip lvl-{level_name(q['difficulty']).lower()}'>"
            f"{level_name(q['difficulty'])}</span><span class='muted'>Question {len(state['asked']) + 1} of "
            f"{state['n']}</span></div><div class='qz-prompt'>{_esc(q['prompt'])}</div>")
    if q["type"] == "mc":
        opts = [gr.update(value=c, visible=True) for c in q["choices"][:n_opt]]
        opts += [hide] * (n_opt - len(opts))
        return (state, head, gr.update(visible=True), *opts, hide, hide, feedback)
    return (state, head, hide, *[hide] * n_opt, gr.update(value="", visible=True), gr.update(visible=True), feedback)
 
def start_quiz(deck, n):
    deck = pick_deck(deck)
    qs = call("POST", "/quiz", json={"user": user, "deck": deck, "num_questions": int(n)})["questions"]
    state = {"pool": qs, "asked": [], "n": min(int(n), len(qs)), "level": level_start, "score": 0, "done": False,
             "cur": pick_closest(qs, set(), level_start)}
    return _quiz_view(state)
 
def _answer(given, state):
    if not state or state["done"]:
        raise gr.Error("Start a quiz first.")
    if not given or not str(given).strip():
        raise gr.Error("Choose or type an answer first.")
    q = state["cur"]
    res = call("POST", "/quiz/grade", json={"questions": [q], "answers": [given]})["results"][0]
    ok = bool(res["correct"])
    state = {**state, "asked": state["asked"] + [q["id"]], "score": state["score"] + int(ok),
             "level": min(1.0, max(0.0, state["level"] + (quiz_up if ok else -quiz_down)))}
    nxt = None if len(state["asked"]) >= state["n"] else pick_closest(state["pool"], set(state["asked"]), state["level"])
    state["cur"], state["done"] = nxt, nxt is None
    return _quiz_view(state, "")
 
def answer_option(option, state):
    return _answer(option, state)
 
def answer_typed(typed, state):
    return _answer(typed, state)
 
def reset_quiz():
    try:
        names = _deck_choices()
    except gr.Error:
        names = []
    hide = gr.update(visible=False)
    return (gr.update(choices=[sel_deck] + names, value=sel_deck), None, qz_placeholder,
            hide, *[hide] * n_opt, gr.update(value="", visible=False), hide, "")
 
def _data_url_to_png(data_url) -> bytes:
    if not data_url or "," not in str(data_url):
        raise gr.Error("Draw something first.")
    return base64.b64decode(str(data_url).split(",", 1)[1])
 
def recognize(img_data, expected, dataset="emnist"):
    out = call("POST", "/handwriting/recognize", files={"file": ("c.png", _data_url_to_png(img_data))},
               data={"expected": expected or "", "dataset": dataset or "emnist"})
    detail = "  ·  ".join(f"**{c['char']}** {c['confidence']:.0%}" for c in out.get("characters", []))
    return out.get("text", ""), out["feedback"], detail
 
def hw_open():
    try:
        call("POST", "/handwriting/open")
    except gr.Error:
        pass
 
tab_height = 820
 
css = f"""
.gradio-container.gradio-container, .dark.dark, body.dark {{
  --body-background-fill: #070b14; --background-fill-primary: #0e1424; --background-fill-secondary: #131a2e;
  --block-background-fill: rgba(19,26,46,.72); --block-border-color: rgba(148,163,184,.14);
  --border-color-primary: rgba(148,163,184,.16); --input-background-fill: #0b1020;
  --input-border-color: rgba(148,163,184,.2); --body-text-color: #e5e9f5; --body-text-color-subdued: #94a3c0;
  --block-label-background-fill: rgba(99,102,241,.16); --block-label-text-color: #c7d2fe;
  --block-title-background-fill: rgba(99,102,241,.16); --block-title-text-color: #c7d2fe;
  --button-secondary-background-fill: #1a2340; --button-secondary-background-fill-hover: #232e55;
  --button-secondary-text-color: #e5e9f5; --button-secondary-border-color: rgba(148,163,184,.2);
  --button-primary-background-fill: linear-gradient(135deg,#6366f1,#8b5cf6 60%,#d946ef);
  --button-primary-background-fill-hover: linear-gradient(135deg,#7476f5,#9a6ff8 60%,#e05cf2);
  --button-primary-text-color: #fff; --color-accent: #818cf8;
}}
html {{overflow-y: scroll;}}
body, .gradio-container {{background: radial-gradient(1200px 600px at 10% -10%, rgba(99,102,241,.18), transparent 60%),
  radial-gradient(900px 500px at 100% 0%, rgba(217,70,239,.12), transparent 55%), #070b14 !important;}}
.gradio-container {{max-width: 1100px !important; width: 100% !important; margin: auto;}}
footer {{display: none !important;}}
.app-header {{padding: 26px 28px; border-radius: 22px; margin: 6px 0 14px;
  background: linear-gradient(135deg, rgba(99,102,241,.35), rgba(139,92,246,.25) 50%, rgba(236,72,153,.28));
  border: 1px solid rgba(165,180,252,.25); box-shadow: 0 18px 50px rgba(79,70,229,.22);}}
.app-header h1 {{margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; color: #fff;}}
.app-header h1 span {{background: linear-gradient(90deg,#a5b4fc,#f0abfc); -webkit-background-clip: text;
  background-clip: text; color: transparent;}}
.app-header p {{margin: 8px 0 14px; color: #c7d2fe; font-size: 1.02rem;}}
.flags {{display: flex; flex-wrap: wrap; gap: 8px;}}
.flags b {{font-weight: 600; font-size: .85rem; padding: 4px 11px; border-radius: 999px; color: #e0e7ff;
  background: rgba(15,23,42,.55); border: 1px solid rgba(165,180,252,.25);}}
button[role="tab"] {{border-radius: 12px !important; padding: 9px 16px !important; font-weight: 600 !important;
  color: #94a3c0 !important; border: 1px solid transparent !important; transition: all .2s;}}
button[role="tab"]:hover {{color: #e5e9f5 !important; background: rgba(99,102,241,.12) !important;}}
button[role="tab"].selected, button[role="tab"][aria-selected="true"] {{color: #fff !important;
  background: linear-gradient(135deg, rgba(99,102,241,.45), rgba(168,85,247,.35)) !important;
  border-color: rgba(165,180,252,.35) !important; box-shadow: 0 6px 18px rgba(99,102,241,.25);}}
.tab-nav, div[role="tablist"] {{border-bottom: 1px solid rgba(148,163,184,.14) !important; gap: 6px; padding-bottom: 8px;}}
.tab-body {{min-height: {tab_height}px; padding-top: 6px;}}
.block, .form {{border-radius: 16px !important;}}
button {{transition: transform .12s, box-shadow .2s, background .2s !important;}}
button:hover {{transform: translateY(-1px);}}
button.primary {{box-shadow: 0 8px 22px rgba(99,102,241,.35);}}
textarea, input[type="text"] {{border-radius: 12px !important;}}
#meaning {{height: 64px; overflow: auto;}}
#reply-audio, #mic {{min-height: 130px;}}
.hidden-box {{display: none !important;}}
.muted {{color: #94a3c0; font-size: .9rem;}}
.big {{font-size: 2.6rem; line-height: 1.1;}}
.chip {{font-size: .78rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; padding: 4px 11px;
  border-radius: 999px; border: 1px solid transparent;}}
.chip.lvl-easy {{color: #86efac; background: rgba(34,197,94,.14); border-color: rgba(34,197,94,.35);}}
.chip.lvl-medium {{color: #fde68a; background: rgba(245,158,11,.14); border-color: rgba(245,158,11,.35);}}
.chip.lvl-hard {{color: #fca5a5; background: rgba(239,68,68,.14); border-color: rgba(239,68,68,.35);}}
.fc-top, .qz-top {{display: flex; align-items: center; justify-content: space-between; gap: 12px; height: 34px;}}
.score b {{margin-left: 12px; font-size: .95rem;}}
.score .ok, .fb.good {{color: #4ade80;}} .score .bad {{color: #f87171;}}
.flip input[type="checkbox"] {{display: none !important;}}
.flip input {{display: none;}}
.flip-inner {{position: relative; width: 100%; height: 100%; transform-style: preserve-3d;
  transition: transform .65s cubic-bezier(.2,.8,.2,1);}}
.flip input:checked + .flip-inner {{transform: rotateY(180deg);}}
.face {{position: absolute; inset: 0; backface-visibility: hidden; -webkit-backface-visibility: hidden; display: flex;
  flex-direction: column; align-items: center; justify-content: center; gap: 8px; padding: 22px; text-align: center;
  border-radius: 24px; border: 1px solid rgba(165,180,252,.28); box-shadow: 0 22px 50px rgba(0,0,0,.45);}}
.face.front {{background: linear-gradient(145deg, #1e1b4b, #312e81 55%, #5b21b6);}}
.face.back {{transform: rotateY(180deg); background: linear-gradient(145deg, #0f172a, #134e4a 55%, #047857);
  border-color: rgba(110,231,183,.3);}}
.face .tag {{font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; color: #c7d2fe; opacity: .85;}}
.face .word {{font-size: 2.7rem; font-weight: 800; color: #fff; line-height: 1.15; word-break: break-word;}}
.face .word.small {{font-size: 1.5rem; font-weight: 600; opacity: .85;}}
.face .arrow {{font-size: 1.3rem; opacity: .6;}}
.face .hint {{font-size: .82rem; color: #a5b4fc; opacity: .7; margin-top: 10px;}}
.flip-empty, .qz-final {{height: 300px; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 10px; text-align: center; border-radius: 24px; border: 1px dashed rgba(165,180,252,.3);
  background: rgba(15,23,42,.5); font-size: 1.15rem; margin-top: 6px;}}
.fc-controls {{flex-wrap: nowrap !important; gap: 10px !important;}}
.fc-controls button {{min-width: 0 !important; font-weight: 700; padding: 12px 6px;}}
button.btn-good {{background: linear-gradient(135deg,#16a34a,#22c55e) !important; color: #fff !important; border: none !important;}}
button.btn-bad {{background: linear-gradient(135deg,#dc2626,#ef4444) !important; color: #fff !important; border: none !important;}}
#fc-status {{height: 28px; overflow: hidden; text-align: center;}}
.qz-top {{margin-top: 4px;}}
.qz-head {{height: auto !important; min-height: 150px;}}
.qz-prompt {{font-size: 1.55rem; font-weight: 700; padding: 18px 4px 6px; line-height: 1.3;}}
.qz-final {{height: 150px; margin-top: 0;}} .qz-final .big {{font-size: 2rem;}}
.qz-box {{height: 330px; overflow: auto; gap: 8px !important;}}
.opt-label {{font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: #a5b4fc; margin: 4px 2px 0;}}
button.opt-btn {{width: 100%; text-align: left !important; justify-content: flex-start !important; font-size: 1.05rem;
  padding: 14px 18px !important; border-radius: 14px !important; background: #131a2e !important;
  border: 1px solid rgba(148,163,184,.22) !important; color: #e5e9f5 !important;}}
button.opt-btn:hover {{border-color: #818cf8 !important; background: #1b2547 !important;}}
.fb {{padding: 12px 16px; border-radius: 14px; font-weight: 600; border: 1px solid rgba(148,163,184,.2);
  background: rgba(15,23,42,.55);}}
.fb.good {{border-color: rgba(34,197,94,.4); background: rgba(34,197,94,.1);}}
.fb.bad {{border-color: rgba(239,68,68,.4); background: rgba(239,68,68,.1); color: #fecaca;}}
#qz-fb {{height: 64px; overflow: auto;}}
#fc-card, #fc-card .html-container, #fc-card .prose {{height: auto !important; max-height: none !important;
  min-height: 350px; overflow: visible !important; scrollbar-width: none;}}
#fc-card ::-webkit-scrollbar {{display: none;}}
#fc-card .flip {{height: 300px !important;}}
#fc-card .flip-inner {{height: 300px !important;}}
#fc-card .face {{position: absolute !important; inset: 0 !important;}}
#fc-card .flip-empty {{height: 300px !important;}}
.qz-head, .qz-head .html-container, .qz-head .prose {{overflow: visible !important; max-height: none !important;}}
.hw-status {{height: 62px; overflow: hidden;}}
.hw-status .bar {{height: 10px; margin-top: 8px; border-radius: 6px; background: #0b1020;
  border: 1px solid rgba(148,163,184,.2); overflow: hidden;}}
.hw-status .bar i {{display: block; height: 100%; background: linear-gradient(90deg,#6366f1,#d946ef); transition: width .6s;}}
#hw-detail {{height: 48px; overflow: auto;}}
#hw-fb {{height: 90px; overflow: auto;}}
"""
 
flags = {"english": "🇬🇧", "spanish": "🇪🇸", "german": "🇩🇪", "russian": "🇷🇺", "japanese": "🇯🇵",
         "chinese": "🇨🇳", "korean": "🇰🇷"}
header = (f"<style>{css}</style><div class='app-header'><h1>🌍 <span>Language Partner</span></h1>"
          "<p>Chat, read, study and write in seven languages - with a partner that adapts to your level.</p>"
          "<div class='flags'>" + "".join(f"<b>{flags[l]} {l.title()}</b>" for l in cfg.language_names) + "</div></div>")
 
speak_js = """(payload) => {
  try {
    if (!payload) return;
    const [lang, text] = JSON.parse(payload);
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang;
    window.speechSynthesis.speak(u);
  } catch (e) { console.log('browser voice failed', e); }
}"""
 
dark_js = "() => { document.body.classList.add('dark'); }"
 
hw_read_js = "(img, expected, data) => [window.hwExport ? window.hwExport() : '', expected, data]"
hw_clear_js = "() => { if (window.hwClear) window.hwClear(); }"
 
hw_js = r"""() => {
  if (window.__hwInstalled) return;
  window.__hwInstalled = true;
  const svg = (p) => '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' + p + '</svg>';
  const ICON = {
    pen: svg('<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>'),
    eraser: svg('<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/>'),
    undo: svg('<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5a5.5 5.5 0 0 1-5.5 5.5H11"/>'),
    redo: svg('<path d="m15 14 5-5-5-5"/><path d="M20 9H9.5A5.5 5.5 0 0 0 4 14.5A5.5 5.5 0 0 0 9.5 20H13"/>'),
    clear: svg('<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>'),
    size: svg('<path d="M4 6h16"/><path d="M4 12h16" stroke-width="4"/><path d="M4 19h16" stroke-width="6"/>')
  };
  const COLORS = [['#000000', 'Black'], ['#e11d1d', 'Red'], ['#1d4ed8', 'Blue'], ['#16a34a', 'Green']];
  const st = document.createElement('style');
  st.textContent = `
    .hwp-bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 12px;margin-bottom:10px;border-radius:14px;background:#131a2e;border:1px solid rgba(148,163,184,.25)}
    .hwp-bar .hwp-btn{display:inline-flex !important;align-items:center;justify-content:center;gap:6px;padding:8px 12px !important;min-width:0 !important;border-radius:10px !important;border:2px solid #94a3b8 !important;background:#e2e8f0 !important;color:#0f172a !important;font-weight:700;font-size:.9rem;cursor:pointer;box-shadow:none !important}
    .hwp-bar .hwp-btn svg{stroke:#0f172a !important;color:#0f172a !important}
    .hwp-bar .hwp-btn span{color:#0f172a !important}
    .hwp-bar .hwp-btn:hover{background:#ffffff !important}
    .hwp-bar .hwp-btn.active{background:#4f46e5 !important;border-color:#a5b4fc !important}
    .hwp-bar .hwp-btn.active svg{stroke:#ffffff !important;color:#ffffff !important}
    .hwp-bar .hwp-btn.active span{color:#ffffff !important}
    .hwp-bar .hwp-btn:disabled{opacity:.4;cursor:not-allowed}
    .hwp-sep{width:1px;height:28px;background:rgba(148,163,184,.35)}
    .hwp-colors{display:flex;gap:8px}
    .hwp-sw{width:30px;height:30px;min-width:0 !important;border-radius:50%;border:3px solid #e2e8f0 !important;cursor:pointer;padding:0 !important}
    .hwp-sw.active{box-shadow:0 0 0 3px #6366f1}
    .hwp-size{display:flex;align-items:center;gap:8px;color:#e5e9f5}
    .hwp-size svg{stroke:#e5e9f5}
    .hwp-size input{width:140px}
    .hwp-size b{min-width:24px;text-align:right}
    .hwp-spacer{flex:1 1 auto}
    .hwp-stage{position:relative;border-radius:14px;overflow:hidden;border:1px solid #94a3b8;background:#fff;line-height:0}
    .hwp-stage canvas{width:100%;height:auto;display:block;touch-action:none;cursor:crosshair}`;
  document.head.appendChild(st);
  function mount() {
    const host = document.getElementById('hw-pad');
    if (!host || host.dataset.ready) return;
    host.dataset.ready = '1';
    host.innerHTML = `
      <div class="hwp-bar">
        <button type="button" class="hwp-btn" id="hwp-undo" title="Undo">${ICON.undo}</button>
        <button type="button" class="hwp-btn" id="hwp-redo" title="Redo">${ICON.redo}</button>
        <span class="hwp-sep"></span>
        <button type="button" class="hwp-btn active" data-tool="pen" title="Marker">${ICON.pen}<span>Marker</span></button>
        <button type="button" class="hwp-btn" data-tool="eraser" title="Eraser">${ICON.eraser}<span>Eraser</span></button>
        <span class="hwp-sep"></span>
        <span class="hwp-colors">${COLORS.map((c, i) => `<button type="button" class="hwp-sw${i === 0 ? ' active' : ''}" data-color="${c[0]}" title="${c[1]}" style="background:${c[0]}"></button>`).join('')}</span>
        <span class="hwp-sep"></span>
        <label class="hwp-size" title="Thickness">${ICON.size}<input type="range" min="2" max="40" value="10"><b>10</b></label>
        <span class="hwp-spacer"></span>
        <button type="button" class="hwp-btn" id="hwp-clear" title="Clear everything">${ICON.clear}</button>
      </div>
      <div class="hwp-stage">
        <canvas id="hw-cv" width="1000" height="360"></canvas>
      </div>`;
    const cv = host.querySelector('#hw-cv');
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    const undoBtn = host.querySelector('#hwp-undo'), redoBtn = host.querySelector('#hwp-redo');
    const sizeIn = host.querySelector('.hwp-size input'), sizeOut = host.querySelector('.hwp-size b');
    let tool = 'pen', color = '#000000', size = 10, drawing = false, last = null;
    const undo = [], redo = [];
    const blank = () => { ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, cv.width, cv.height); };
    const sync = () => { undoBtn.disabled = !undo.length; redoBtn.disabled = !redo.length; };
    const snap = () => { undo.push(ctx.getImageData(0, 0, cv.width, cv.height)); if (undo.length > 40) undo.shift(); };
    const pos = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; };
    const ink = () => (tool === 'eraser' ? '#ffffff' : color);
    const width = () => (tool === 'eraser' ? size * 2 : size);
    blank(); ctx.lineCap = 'round'; ctx.lineJoin = 'round'; sync();
    cv.addEventListener('pointerdown', (e) => {
      e.preventDefault(); cv.setPointerCapture(e.pointerId);
      snap(); redo.length = 0; sync();
      drawing = true; last = pos(e);
      ctx.fillStyle = ink(); ctx.beginPath(); ctx.arc(last[0], last[1], width() / 2, 0, Math.PI * 2); ctx.fill();
    });
    cv.addEventListener('pointermove', (e) => {
      if (!drawing) return;
      const p = pos(e);
      ctx.strokeStyle = ink(); ctx.lineWidth = width();
      ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      last = p;
    });
    const stop = () => { drawing = false; };
    cv.addEventListener('pointerup', stop); cv.addEventListener('pointercancel', stop);
    host.querySelectorAll('[data-tool]').forEach((b) => b.addEventListener('click', () => {
      tool = b.dataset.tool;
      host.querySelectorAll('[data-tool]').forEach((x) => x.classList.toggle('active', x === b));
    }));
    host.querySelectorAll('[data-color]').forEach((b) => b.addEventListener('click', () => {
      color = b.dataset.color; tool = 'pen';
      host.querySelectorAll('[data-color]').forEach((x) => x.classList.toggle('active', x === b));
      host.querySelectorAll('[data-tool]').forEach((x) => x.classList.toggle('active', x.dataset.tool === 'pen'));
    }));
    sizeIn.addEventListener('input', () => { size = +sizeIn.value; sizeOut.textContent = size; });
    undoBtn.addEventListener('click', () => {
      if (!undo.length) return;
      redo.push(ctx.getImageData(0, 0, cv.width, cv.height)); ctx.putImageData(undo.pop(), 0, 0); sync();
    });
    redoBtn.addEventListener('click', () => {
      if (!redo.length) return;
      undo.push(ctx.getImageData(0, 0, cv.width, cv.height)); ctx.putImageData(redo.pop(), 0, 0); sync();
    });
    window.hwClear = () => { snap(); redo.length = 0; blank(); sync(); };
    host.querySelector('#hwp-clear').addEventListener('click', window.hwClear);
    window.hwExport = () => cv.toDataURL('image/png');
  }
  mount();
  new MutationObserver(mount).observe(document.body, { childList: true, subtree: true });
}"""
 
def body():
    return make(gr.Column, elem_classes="tab-body")
 
def build_app() -> gr.Blocks:
    with make(gr.Blocks, title="Multimodal Language Partner") as demo:
        gr.HTML(header)
 
        with gr.Tabs():
            with gr.Tab("💬 Converse"), body():
                with gr.Row():
                    target = lang_dropdown("I'm learning")
                    native = lang_dropdown("My language")
                    level = gr.Dropdown(levels, value=sel_level, label="CEFR Level")
                    topic = gr.Textbox(label="Topic (optional)", placeholder="Add a topic", max_lines=1)
                chat = make(gr.Chatbot, type="messages", allow_tags=False, height=330, label="Chat", show_copy_button=True)
                meaning = gr.Markdown(elem_id="meaning")
                reply_audio = make(gr.Audio, label="🔊 Listen to Response", autoplay=True, interactive=False,
                                   elem_id="reply-audio")
                with gr.Row():
                    mic = make(gr.Audio, sources=["microphone"], type="filepath", label="🎙️ Speak",
                               scale=2, elem_id="mic")
                    with gr.Column(scale=3):
                        msg = gr.Textbox(label="Type message", placeholder="Type or record speech…",
                                         lines=3, max_lines=3)
                        with gr.Row():
                            speak = gr.Checkbox(value=True, label="Voice reply")
                            send = gr.Button("Send ➤", variant="primary")
                            clear = make(gr.Button, value="↻", min_width=50)
                speak_payload = make(gr.Textbox, value="", elem_classes="hidden-box", show_label=False)
                with gr.Accordion("📇 Create flashcards from this conversation", open=False):
                    with gr.Row():
                        chat_deck = gr.Textbox(label="Deck name", value="", max_lines=1)
                        chat_deck_btn = gr.Button("Create Flashcards")
                    chat_deck_msg = gr.Markdown()
 
                mic.stop_recording(on_mic, mic, msg)
                chat_in = [msg, chat, target, native, level, topic, speak]
                chat_out = [chat, msg, meaning, reply_audio, mic, speak_payload]
                for trigger in (send.click, msg.submit):
                    trigger(on_send_gpu, chat_in, chat_out).success(None, speak_payload, None, js=speak_js)
                clear.click(lambda: ([], "", "", None, None, ""), None, chat_out)
                chat_deck_btn.click(save_chat_deck, [chat, chat_deck, target, native], chat_deck_msg)
 
            with gr.Tab("📷 Scan"), body():
                gr.Markdown("Snap or upload a image.")
                with gr.Row():
                    with gr.Column():
                        ocr_img = make(gr.Image, type="filepath", label="Image",
                                       sources=["upload", "webcam"], height=300)
                        with gr.Row():
                            ocr_lang = lang_dropdown("Image Text is in")
                            ocr_to = lang_dropdown("Translate to")
                        with gr.Row():
                            ocr_btn = make(gr.Button, value="🔍 Transcribe and Translate", variant="primary", scale=5)
                            ocr_reset = make(gr.Button, value="↻", scale=1, min_width=50)
                    with gr.Column():
                        ocr_text = make(gr.Textbox, label="Text found", lines=9, max_lines=9, show_copy_button=True)
                        ocr_trans = make(gr.Textbox, label="Translation", lines=9, max_lines=9, show_copy_button=True)
                with gr.Accordion("📇 Create flashcards from this text", open=False):
                    with gr.Row():
                        ocr_deck = gr.Textbox(label="Deck name", value="", max_lines=1)
                        ocr_deck_btn = gr.Button("Create Flashcards")
                    ocr_deck_msg = gr.Markdown()
                ocr_btn.click(run_ocr, [ocr_img, ocr_lang, ocr_to], [ocr_text, ocr_trans])
                ocr_reset.click(lambda: (None, "", "", ""), None, [ocr_img, ocr_text, ocr_trans, ocr_deck_msg])
                ocr_deck_btn.click(ocr_to_deck, [ocr_text, ocr_deck, ocr_lang, ocr_to], ocr_deck_msg)
 
            with gr.Tab("🗂️ Flashcards") as tab_fc, body():
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### ➕ Create Deck")
                        fc_name = gr.Textbox(label="Deck name", placeholder="Add a topic", max_lines=1)
                        fc_text = gr.Textbox(label="Paste your text here", lines=8, max_lines=8)
                        with gr.Row():
                            fc_lang = lang_dropdown("Text language")
                            fc_native = lang_dropdown("Translate to")
                        fc_create = gr.Button("Create or Extend deck", variant="primary")
                        fc_msg = gr.Markdown()
                    with gr.Column(scale=3):
                        gr.Markdown("### 📖 Study")
                        with gr.Row():
                            fc_deck = gr.Dropdown([sel_deck], value=sel_deck, label="Deck", scale=4)
                            fc_refresh = make(gr.Button, value="↻", scale=1, min_width=50)
                            fc_start = make(gr.Button, value="Start", variant="primary", scale=1, min_width=80)
                        card = gr.HTML(_card_html(None), elem_id="fc-card")
 
                        fc_controls = make(gr.Row, elem_classes="fc-controls", visible=False)
                        with fc_controls:
                            fc_prev = make(gr.Button, value="◀ Previous", min_width=0)
                            fc_bad = make(gr.Button, value="✘ Incorrect", elem_classes="btn-bad", min_width=0)
                            fc_good = make(gr.Button, value="✔ Correct", elem_classes="btn-good", min_width=0)
                            fc_next = make(gr.Button, value="Next ▶", min_width=0)
                        fc_status = gr.Markdown(elem_id="fc-status")
                        study = gr.State(None)
                with gr.Accordion("📋 All cards in this deck", open=False):
                    fc_show = gr.Button("Show cards")
                    fc_table = gr.Dataframe(headers=["Front", "Back", "Next review", "Interval (days)", "Reviews"],
                                            interactive=False)
 
            with gr.Tab("🧠 Quiz") as tab_qz, body():
                with gr.Row():
                    qz_deck = gr.Dropdown([sel_deck], value=sel_deck, label="Deck", scale=4)
                    qz_refresh = make(gr.Button, value="↻", scale=1, min_width=50)
                    qz_n = gr.Slider(3, 15, value=5, step=1, label="Questions", scale=3)
                    qz_start = make(gr.Button, value="Start", variant="primary", scale=1, min_width=100)
                quiz = gr.State(None)
                qz_q = gr.HTML(qz_placeholder, elem_classes="qz-head")
                with make(gr.Column, elem_classes="qz-box"):
                    qz_opt_label = gr.HTML("<div class='opt-label'>Options</div>", visible=False)
                    qz_opts = [make(gr.Button, value="", visible=False, elem_classes="opt-btn") for _ in range(n_opt)]
                    qz_typed = gr.Textbox(label="Your answer", visible=False, max_lines=1)
                    qz_submit = make(gr.Button, value="Submit answer", variant="primary", visible=False)
                qz_fb = gr.HTML(elem_id="qz-fb")
 
            with gr.Tab("✍️ Scribble") as tab_hw, body():
                gr.Markdown("Write or draw a letter, a word or a short line of text.")
                hw_data = gr.Radio(["EMNIST", "MNIST"], value="EMNIST", label="Model Dataset",
                                   info="EMNIST = letters + digits, MNIST = digits only")
                gr.HTML("<div id='hw-pad'></div>")
                hw_img = make(gr.Textbox, value="", elem_classes="hidden-box", show_label=False)
                with gr.Row():
                    hw_btn = gr.Button("🔎 Transcribe", variant="primary", scale=5)
                    hw_clear = make(gr.Button, value="↻", scale=1, min_width=50)
                hw_text = make(gr.Textbox, label="📝 Transcribed Text:", lines=2, max_lines=2, show_copy_button=True,
                               interactive=False)
                hw_fb = gr.Markdown(elem_id="hw-fb")
                hw_detail = gr.Markdown(elem_id="hw-detail")
                hw_expected = gr.Textbox(label="What you meant to write (optional - I'll check it)", max_lines=1)
                hw_btn.click(recognize, [hw_img, hw_expected, hw_data], [hw_text, hw_fb, hw_detail], js=hw_read_js)
                hw_clear.click(lambda: ("", "", ""), None, [hw_text, hw_fb, hw_detail], js=hw_clear_js)
 
        demo.load(None, None, None, js=dark_js)
        fc_create.click(create_deck, [fc_name, fc_text, fc_lang, fc_native], [fc_msg, fc_deck, qz_deck])
        deck_in = [fc_deck, qz_deck]
        qz_refresh.click(reset_quiz, None, [qz_deck, quiz, qz_q, qz_opt_label, *qz_opts, qz_typed, qz_submit, qz_fb])
        demo.load(refresh_decks, deck_in, deck_in)
        for tab in (tab_fc, tab_qz):
            tab.select(refresh_decks, deck_in, deck_in)
        demo.load(None, None, None, js=hw_js)
        tab_hw.select(hw_open, None, None)
 
        study_out = [study, card, fc_status, fc_controls]
        fc_refresh.click(reset_flashcards, None, [fc_deck, *study_out])
        fc_start.click(start_study, fc_deck, study_out)
        fc_deck.input(reset_study, fc_deck, study_out)
        fc_good.click(_make_answer(True), study, study_out)
        fc_bad.click(_make_answer(False), study, study_out)
        fc_next.click(study_next, study, study_out)
        fc_prev.click(study_prev, study, study_out)
        fc_show.click(show_cards, fc_deck, fc_table)
 
        quiz_out = [quiz, qz_q, qz_opt_label, *qz_opts, qz_typed, qz_submit, qz_fb]
        qz_start.click(start_quiz, [qz_deck, qz_n], quiz_out)
        for opt in qz_opts:
            opt.click(answer_option, [opt, quiz], quiz_out)
        qz_submit.click(answer_typed, [qz_typed, quiz], quiz_out)
        qz_typed.submit(answer_typed, [qz_typed, quiz], quiz_out)
    return demo
 
def _configure_runtime():
    server_port = int(
        os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860"))
    )
    server_host = os.getenv("GRADIO_SERVER_NAME", os.getenv("HOST", "0.0.0.0"))

    cfg.port = server_port
    cfg.host = server_host

    return server_host, server_port

_configure_runtime()
_theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet")
demo = build_app().queue()

demo.app.include_router(api.router)
app = demo.app

def main():
    server_host, server_port = _configure_runtime()
    demo.launch(server_name=server_host, server_port=server_port, show_error=True, quiet=False,)

if __name__ == "__main__":
    main()