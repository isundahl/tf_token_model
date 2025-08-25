import os, json, importlib, subprocess, sys, time
from pathlib import Path
import streamlit as st
import tensorflow as tf
from tensorflow import keras

st.set_page_config(page_title="Ian · Seq2Seq Console", page_icon="💬", layout="centered")

# =============================
# Helpers
# =============================

def resolve_path(p):
    return Path(p).expanduser().resolve()

def load_vocab(vocab_path):
    p = resolve_path(vocab_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    tokens = data["tokens"]
    stoi = {t:i for i,t in enumerate(tokens)}
    itos = {i:t for i,t in enumerate(tokens)}
    return tokens, stoi, itos

# --- Classic fallback helpers (nearest pair) ---
import re

def _tokenize_simple(s: str):
    return [t for t in re.split(r"[^A-Za-z0-9_']+", s.lower()) if t]

def _load_pairs_generic(path: str):
    P = resolve_path(path)
    if not P.exists():
        return []
    text = P.read_text(encoding="utf-8").strip()
    # Try JSON first
    try:
        raw = json.loads(text)
        pairs = []
        if isinstance(raw, dict):
            # Accept dict mapping question->answer
            for k, v in raw.items():
                pairs.append((str(k), str(v)))
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    # Accept multiple key styles
                    q = item.get("q") or item.get("question") or item.get("prompt") or item.get("Q")
                    a = item.get("a") or item.get("answer") or item.get("response") or item.get("A")
                    if q is not None and a is not None:
                        pairs.append((str(q), str(a)))
                elif isinstance(item, list) and len(item) >= 2:
                    pairs.append((str(item[0]), str(item[1])))
                elif isinstance(item, str) and "|" in item:
                    q, a = item.split("|", 1)
                    pairs.append((q.strip(), a.strip()))
        return pairs
    except Exception:
        # Not JSON → treat as line-delimited:  q | a
        pairs = []
        for line in text.splitlines():
            if "|" in line:
                q, a = line.split("|", 1)
                pairs.append((q.strip(), a.strip()))
        return pairs


def _nearest_example_local(prompt: str, pairs):
    if not pairs:
        return ("", "", 0.0)
    q_tokens = set(_tokenize_simple(prompt))
    best = ("", "", -1.0)
    for q, a in pairs:
        qt = set(_tokenize_simple(q))
        if not qt:
            continue
        inter = len(q_tokens & qt)
        union = len(q_tokens | qt)
        j = (inter / union) if union else 0.0
        if j > best[2]:
            best = (q, a, j)
    return best
@st.cache_resource(show_spinner=False)
def load_train_and_model(model_path: str):
    train = importlib.import_module("train")

    custom_objects = {}
    # known layers
    for name in ("IdToBoolMask", "BoolMaskToFloat"):
        if hasattr(train, name):
            custom_objects[name] = getattr(train, name)
    # possible custom losses (handle multiple keys so old saves load)
    if hasattr(train, "manual_label_smoothing_loss"):
        fn = getattr(train, "manual_label_smoothing_loss")
        custom_objects["manual_label_smoothing_loss"] = fn
        # map legacy serialized names so old checkpoints load
        custom_objects["loss"] = fn
        custom_objects["function"] = fn
    if hasattr(train, "loss") and callable(getattr(train, "loss")):
        fn = getattr(train, "loss")
        # Keras may serialize as 'loss' or as registered 'function'
        custom_objects["loss"] = fn
        custom_objects["function"] = fn

    mp = resolve_path(model_path)
    if not mp.exists():
        raise RuntimeError(f"Model not found at {mp}")

    def _try_load(unsafe: bool):
        if unsafe:
            try:
                keras.config.enable_unsafe_deserialization()
            except Exception:
                pass
        # Avoid deserializing old compiled loss by skipping compile
        try:
            return keras.models.load_model(
                mp,
                custom_objects=custom_objects,
                compile=False,
                safe_mode=not unsafe,
            )
        except TypeError:
            # Some TF-Keras builds don't accept safe_mode
            return keras.models.load_model(
                mp,
                custom_objects=custom_objects,
                compile=False,
            )

    try:
        model = _try_load(False)
    except Exception as e1:
        msg = str(e1).lower()
        if any(k in msg for k in ("lambda", "unsafe", "deserialization", "function", "loss")):
            model = _try_load(True)
        else:
            raise
    return train, model

# =============================
# Sidebar (compact)
# =============================

with st.sidebar:
    st.markdown("## ⚙️ Setup")
    model_path = st.text_input("Model .keras", value="token_model.keras")
    vocab_path = st.text_input("Vocab file", value="vocab.json")

    st.markdown("---")
    st.markdown("### 🎛️ Decode")
    temperature = st.number_input("temperature", value=0.30, min_value=0.0, max_value=2.0, step=0.05)
    top_k       = st.number_input("top_k", value=24, min_value=0, max_value=128, step=1)
    top_p       = st.number_input("top_p", value=0.90, min_value=0.0, max_value=1.0, step=0.01)
    rep_pen     = st.number_input("repetition_penalty", value=1.35, min_value=1.0, max_value=2.0, step=0.01)
    max_new     = st.number_input("max_new", value=60, min_value=8, max_value=256, step=4)
    min_toks    = st.number_input("min_toks", value=2, min_value=0, max_value=32, step=1)
    eos_bias    = st.number_input("eos_bias", value=0.75, min_value=-6.0, max_value=6.0, step=0.5)

    st.markdown("---")
    st.markdown("### 🧪 Utilities")
    gen_choice = st.radio("Generator", ["Seq2Seq", "Simple"], index=0, horizontal=True)

    with st.expander("Training (quick add)"):
        new_pair = st.text_input("question|answer")
        epochs = st.number_input("epochs", value=8, min_value=1, max_value=50)
        if st.button("Add Pair + Retrain", use_container_width=True):
            if "|" not in new_pair:
                st.error("Format must be question|answer")
            else:
                cmd = [sys.executable, "train.py", "add-pair", new_pair, "--epochs", str(epochs)]
                with st.spinner("Retraining model…"):
                    res = subprocess.run(cmd, capture_output=True, text=True)
                st.code(res.stdout or "(no stdout)")
                if res.stderr:
                    st.error(res.stderr)

# =============================
# Main — Clean, impressive UI for Maia ✨
# =============================

st.markdown(
    """
    <style>
  :root{ --card:#121826; --border:rgba(148,163,184,.18); --text:#e5e7eb; --muted:#94a3b8; --accent:#22c55e; --accent-2:#3b82f6; }
  .answer-card{ background:#121826 !important; color:var(--text) !important; border:1px solid var(--border); border-radius:14px; padding:18px 16px; margin-top:12px; }
  .ans-label{ font-weight:600; color:var(--muted); margin-bottom:6px; }
  .ans-pill{ background:rgba(10,15,25,.9); border:1px solid var(--border); border-radius:12px; padding:18px 20px; font-size:1.35rem; line-height:1.9; white-space:pre-wrap; }
  .tiny{opacity:.72; font-size:.80rem; color:var(--muted)}
  .stButton>button{background:linear-gradient(90deg,var(--accent),var(--accent-2)); color:#0b1220; border:0}
</style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div style="display:flex; align-items:center; gap:12px;">
        <div style="font-size:28px">💬</div>
        <div>
          <div style="font-size:22px; font-weight:700;">Ian’s Response Console</div>
          <div class="subtle">Tuned to impress <b>Maia</b> with clean, confident answers.</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []  # (prompt, answer, dt, fallback)

# Prompt
prompt = go = prompt = st.text_input(
    "Ask a question",
    value="what are you coding today",
    placeholder="Type your question…",
    label_visibility="visible",
)
go = st.button("Generate ✨")

answer = None
fallback = None
if go and str(prompt or "").strip():
    start = time.time()
    with st.spinner("Thinking…"):
        tokens, stoi, itos = load_vocab(vocab_path)
        train, model = load_train_and_model(model_path)
        CFG = {
            "seq_len": 64,
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "repetition_penalty": float(rep_pen),
            "max_new": int(max_new),
            "min_toks": int(min_toks),
            "eos_bias": float(eos_bias),
            "pairs_path": "pairs.json",
        }
        # Detect model input count to choose compatible generators
        try:
            n_inputs = len(model.inputs) if hasattr(model, "inputs") else 1
        except Exception:
            n_inputs = 1

        prefer_seq2seq = (gen_choice == "Seq2Seq")
        # Choose compatible generator and a friendly name
        try:
            n_inputs = len(model.inputs) if hasattr(model, "inputs") else 1
        except Exception:
            n_inputs = 1
        seq_fn    = getattr(train, "generate_from_prompt_seq2seq", None)
        simple_fn = getattr(train, "generate_from_prompt", None)
        if n_inputs == 2 and seq_fn is not None:
            gen_fn = seq_fn; primary_name = "Seq2Seq"
        elif n_inputs == 1 and simple_fn is not None:
            gen_fn = simple_fn; primary_name = "Simple"
        else:
            gen_fn = seq_fn or simple_fn; primary_name = "Auto"

        # Run primary
        answer = gen_fn(model, CFG, prompt, stoi, itos) if gen_fn else ""

        # Classic nearest-pair fallback (model-agnostic)
        pairs = _load_pairs_generic(CFG.get("pairs_path", "pairs.json"))
        fb_q, fb_a, fb_score = _nearest_example_local(prompt, pairs)
        fallback = fb_a or ""
        fallback_name = "Classic (nearest pair)" if fallback else ""

    dt = (time.time() - start)
    # store 8-tuple with fallback meta (question + similarity)
    st.session_state.history.insert(0, (prompt, answer, fallback, dt, primary_name, fallback_name, fb_q, float(fb_score)))

# Display latest answer card
if st.session_state.history:
    item = st.session_state.history[0]
    fb_q = None; fb_score = None
    if len(item) >= 8:
        _p, _aP, _aF, _dt, _pname, _fname, fb_q, fb_score = item[:8]
    elif len(item) == 6:
        _p, _aP, _aF, _dt, _pname, _fname = item
    elif len(item) == 4:
        _p, _aP, _dt, _aF = item
        _pname, _fname = "Auto", "Classic (nearest pair)"
    else:
        _p = item[0] if len(item)>0 else ""
        _aP = item[1] if len(item)>1 else ""
        _aF = item[2] if len(item)>2 else ""
        _dt = item[3] if len(item)>3 else 0.0
        _pname, _fname = "Auto", "Classic (nearest pair)"

    st.markdown("#### Answer")
if st.session_state.history:
    item = st.session_state.history[0]
    fb_q = None; fb_score = None
    if len(item) >= 8:
        _p, _aP, _aF, _dt, _pname, _fname, fb_q, fb_score = item[:8]
    elif len(item) == 6:
        _p, _aP, _aF, _dt, _pname, _fname = item
    elif len(item) == 4:
        _p, _aP, _dt, _aF = item
        _pname, _fname = "Auto", "Classic (nearest pair)"
    else:
        _p = item[0] if len(item)>0 else ""
        _aP = item[1] if len(item)>1 else ""
        _aF = item[2] if len(item)>2 else ""
        _dt = item[3] if len(item)>3 else 0.0
        _pname, _fname = "Auto", "Classic (nearest pair)"

    # Primary block (single HTML to avoid stray bars)
    st.markdown(
        f"""
        <div class='answer-card'>
          <div class='ans-label'>Primary – {_pname}</div>
          <div class='ans-pill'>{_aP if str(_aP).strip() else '—'}</div>
          <div class='tiny'>generated in {format(float(_dt), '.2f')}s</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fallback block with similarity
    if str(_aF).strip():
        if fb_q is None:
            pairs = _load_pairs_generic("pairs.json")
            qq, _aa, sc = _nearest_example_local(_p, pairs)
            fb_q, fb_score = qq, float(sc)
        st.markdown(
            f"""
            <div class='answer-card'>
              <div class='ans-label'>Fallback – {_fname}</div>
              <div class='ans-pill'>{_aF}</div>
              {f"<div class='tiny'>from: <i>{fb_q}</i> · similarity: {fb_score:.2f}</div>" if fb_q else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

# (Optional) history list can go here
