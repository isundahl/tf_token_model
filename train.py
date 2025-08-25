#!/usr/bin/env python
# Tiny Paired-Response Char Model (v2) — CLI trainer/inferencer
# Features: train/val split, EarlyStopping, ModelCheckpoint, BiGRU option,
# top-k/top-p sampling, repetition penalty, max length cap, add-pairs live.

import argparse, difflib, json, os, re, sys, unicodedata, pathlib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import Counter, deque

# --- Keras registration shim: works on TF-Keras 2.x and Keras 3 ---
try:
    # TF-Keras path (most likely in your env)
    from tensorflow.keras.utils import register_keras_serializable as _register_ks
except Exception:
    try:
        # Keras 3 path
        from keras.saving import register_keras_serializable as _register_ks
    except Exception:
        # No-op fallback (won’t register, but won’t crash)
        def _register_ks(*args, **kwargs):
            def _decorator(fn): 
                return fn
            return _decorator

# expose the common name some code uses
register_keras_serializable = _register_ks

@_register_ks(package="custom", name="manual_label_smoothing_loss")
def manual_label_smoothing_loss(y_true, y_pred):
    n = tf.shape(y_pred)[-1]
    y_true = tf.one_hot(tf.cast(y_true, tf.int32), n)
    eps = tf.constant(0.05, tf.float32)
    y_true = (1.0 - eps) * y_true + eps / tf.cast(n, tf.float32)
    return keras.losses.categorical_crossentropy(y_true, y_pred)


# -------------------------
# Config (can tweak via CLI)
# -------------------------
CFG = {
    "seq_len": 64,
    "step": 1,                 
    "embed_dim": 160,
    "rnn_units": 768,
    "vocab_size": 600,
    "bidirectional": True,
    "epochs": 400,             
    "batch_size": 64,
    "val_frac": 0.1,
    "model_path": "token_model.keras",
    "vocab_path": "vocab.json",
    "pairs_path": "pairs.json",
    "temperature": 0.30,       
    "top_k": 24,                
    "top_p": 0.90,
    "repetition_penalty": 1.35,
    "max_new": 50,
    "seed": 42,
}

DEFAULT_PAIRS = [
    ("hello", "hi there"),
    ("who are you", "i am a tiny char model"),
    ("what is your name", "mini chatbot"),
    ("how are you", "doing great thanks"),
    ("bye", "see you soon"),
]

np.random.seed(CFG["seed"])
tf.random.set_seed(CFG["seed"])

# Canonical specials (single definition)
SPECIALS = ["<PAD>", "<BOS>", "<Q>", "<A>", "<EOS>", "<UNK>"]

PAD_ID, BOS_ID, Q_ID, A_ID, EOS_ID, UNK_ID = range(len(SPECIALS))

# --- text normalization ---
NORM_MAP = {
    "\u2019": "'",  # ’ → '
    "\u2018": "'",  # ‘ → '
    "\u201C": '"',  # “ → "
    "\u201D": '"',  # ” → "
    "\u2013": "-",  # – → -
    "\u2014": "-",  # — → -
    "\u00A0": " ",  # nbsp → space
    "\u2009": " ",  # thin space
    "\u200A": " ",
    "\u200B": "",   # zero-width space
}

def normalize_text(s: str) -> str:
    import re
    if s is None: return ""
    s = s.translate(str.maketrans(NORM_MAP))
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s
    
_token_re = re.compile(
    r"[a-z]+(?:['’][a-z]+)+"     # contractions like i'm, don’t
    r"|[a-z]+"                   # plain words
    r"|[0-9]+"                   # numbers
    r"|[^\w\s]",                 # punctuation (one char)
    re.UNICODE
)

@register_keras_serializable(package="util")
class IdToBoolMask(keras.layers.Layer):
    def call(self, x):
        # <PAD> is 0
        return tf.not_equal(x, 0)

@register_keras_serializable(package="util")
class BoolMaskToFloat(keras.layers.Layer):
    def call(self, m):
        # (B,T) -> (B,T,1) float
        return tf.cast(tf.expand_dims(m, -1), tf.float32)
        
register_keras_serializable = _register_ks


def tokenize(s: str):
    s = normalize_text(s)
    return _token_re.findall(s)
    
def detok(tokens):
    import re
    # drop specials then join with spaces
    txt = " ".join(t for t in tokens if t not in SPECIALS)

    # remove space before standard punctuation
    txt = re.sub(r"\s+([,.:;!?])", r"\1", txt)

    # join contractions for both ' and ’
    txt = re.sub(r"\b([a-z0-9]+)\s+['’]\s+([a-z0-9]+)\b", r"\1'\2", txt)
    # handle possessives like "ian ’ s" -> "ian's"
    txt = re.sub(r"\b([a-z0-9]+)\s+['’]\s+s\b", r"\1's", txt)

    # collapse leftover spacing
    txt = re.sub(r"\s{2,}", " ", txt)
    return txt.strip()

def render_pair(x, y):
    # full sequence with control tokens
    return ["<BOS>", "<Q>"] + tokenize(x) + ["<A>"] + tokenize(y) + ["<EOS>"]

def build_vocab_from_pairs(pairs, vocab_size=2000):
    from collections import Counter
    cnt = Counter()
    for q, a in pairs:
        cnt.update(render_pair(q, a))

    # specials first, then frequency list
    tokens = SPECIALS + [t for t, _ in cnt.most_common() if t not in SPECIALS]

    # never allow a vocab_size that would chop the specials
    if vocab_size and vocab_size < len(SPECIALS):
        raise ValueError(f"vocab_size ({vocab_size}) < number of SPECIALS ({len(SPECIALS)})")

    if vocab_size:
        tokens = tokens[:vocab_size]

    # build maps
    stoi = {t: i for i, t in enumerate(tokens)}
    itos = {i: t for i, t in enumerate(tokens)}

    # --- sanity checks: specials exist and have expected indices ---
    assert all(t in stoi for t in SPECIALS), "Missing one or more SPECIAL tokens in vocab"
    expected_idx = {"<PAD>": 0, "<BOS>": 1, "<Q>": 2, "<A>": 3, "<EOS>": 4, "<UNK>": 5}
    for tok, idx in expected_idx.items():
        assert stoi[tok] == idx, f"Special token {tok} should be at index {idx}, got {stoi[tok]}"

    # (optional) set global IDs so the rest of the code can use PAD_ID, etc.
    global PAD_ID, BOS_ID, Q_ID, A_ID, EOS_ID, UNK_ID
    PAD_ID, BOS_ID, Q_ID, A_ID, EOS_ID, UNK_ID = [stoi[t] for t in SPECIALS]

    return tokens, stoi, itos


def encode_tokens(tokens, stoi):
    unk = stoi.get("<UNK>", 5)  # safe default
    return [stoi.get(t, unk) for t in tokens]

def decode_tokens(ids, itos):
    return " ".join(itos.get(i, "<UNK>") for i in ids)


APOST = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-"}
def _norm(s: str):
    s = ''.join(APOST.get(c, c) for c in s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s.strip().lower())
    return s

def load_pairs(path="pairs.json"):
    p = pathlib.Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    seen = set()
    for item in data:
        q = _norm(item.get("Q", ""))
        a = _norm(item.get("A", ""))
        if not q or not a:
            continue
        key = (q, a)
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a))  # <-- return tuples, not dicts
    return out

def save_pairs(path: str, pairs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{"Q": q, "A": a} for (q, a) in pairs], f, ensure_ascii=False, indent=2)

# -------------------------
# Dataset
# -------------------------
def build_corpus_ids(pairs, stoi):
    ids = []
    for q, a in pairs:
        seq = render_pair(q, a)
        ids.extend(encode_tokens(seq, stoi))
    return ids

# -------------------------
# Dataset: per-pair next-token (many-to-many)
# -------------------------
def build_dataset(pairs, stoi, seq_len, _step_unused=1, exemplar_p=0.5):
    X, y = [], []
    import random
    for i, (q, a) in enumerate(pairs):
        prefix = []
        if random.random() < exemplar_p and len(pairs) > 1:
            j = random.randrange(len(pairs)-1)
            if j >= i: j += 1
            ex_q, ex_a = pairs[j]
            prefix += ["<BOS>", "<Q>"] + tokenize(ex_q) + ["<A>"] + tokenize(ex_a) + ["<EOS>"]
        toks = prefix + ["<BOS>", "<Q>"] + tokenize(q) + ["<A>"] + tokenize(a) + ["<EOS>"]
        ids  = encode_tokens(toks, stoi)

        a_pos = ids.index(stoi["<A>"]) + 1
        for t in range(a_pos, len(ids)):
            ctx = ids[max(0, t - seq_len): t]
            ctx = [stoi["<PAD>"]] * (seq_len - len(ctx)) + ctx
            X.append(ctx); y.append(ids[t])
    return np.array(X, dtype="int32"), np.array(y, dtype="int32")



def nearest_example(prompt: str, pairs_path: str):
    def norm(s): return re.sub(r"\s+", " ", s.lower()).strip()
    with open(pairs_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    qs = [norm(it["Q"]) for it in items if it.get("Q") and it.get("A")]
    lookup = {norm(it["Q"]): it["A"] for it in items if it.get("Q") and it.get("A")}
    if not qs: return None, None
    best = difflib.get_close_matches(norm(prompt), qs, n=1, cutoff=0.0)
    if not best: return None, None
    q = best[0]; a = lookup[q]
    return q, a

def train_val_split(X, y, val_frac=0.1, seed=42):
    N = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    split = int((1.0 - val_frac) * N)
    tr, va = idx[:split], idx[split:]
    return X[tr], y[tr], X[va], y[va]
    
def split_pairs(pairs, val_frac=0.15, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = max(1, int(len(pairs)*val_frac))
    val_set = set(idx[:n_val])
    train_pairs = [pairs[i] for i in range(len(pairs)) if i not in val_set]
    val_pairs   = [pairs[i] for i in range(len(pairs)) if i in val_set]
    return train_pairs, val_pairs

# -------------------------
# Model
# -------------------------
def make_masked_smoothed_loss(pad_id: int, label_smoothing: float = 0.05):
    ls = tf.constant(label_smoothing, tf.float32)
    def loss(y_true, y_pred):
        vocab = tf.shape(y_pred)[-1]
        y_true = tf.cast(y_true, tf.int32)
        oh = tf.one_hot(y_true, vocab)
        if label_smoothing > 0:  # smooth
            oh = (1.0 - ls) * oh + ls / tf.cast(vocab, tf.float32)
        ce = keras.losses.categorical_crossentropy(oh, y_pred)        # (B,T)
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)      # (B,T)
        ce = ce * mask
        denom = tf.maximum(tf.reduce_sum(mask), 1.0)
        return tf.reduce_sum(ce) / denom
    return loss
    
def build_model(vocab_size, cfg):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(cfg["seq_len"],), dtype="int32")
    x = tf.keras.layers.Embedding(
        vocab_size, cfg.get("embed_dim", 128), mask_zero=True
    )(inputs)

    rnn_units = int(cfg.get("rnn_units", 512))
    if cfg.get("bidirectional", False):
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(rnn_units, dropout=0.20, recurrent_dropout=0.20)
        )(x)
    else:
        x = tf.keras.layers.GRU(rnn_units, dropout=0.20, recurrent_dropout=0.20)(x)

    outputs = tf.keras.layers.Dense(vocab_size, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    pad_id = int(cfg.get("pad_id", 0))
    loss = make_masked_smoothed_loss(pad_id, label_smoothing=0.05)
    # clipped Adam
    opt = keras.optimizers.Adam(learning_rate=cfg.get("lr", 1e-3), clipnorm=1.0)
    model.compile(optimizer=opt, loss=loss)
    return model
    
# =========================
# Seq2Seq model with AdditiveAttention
# =========================
def build_seq2seq_attention(vocab_size, cfg):
    V = vocab_size
    E = int(cfg.get("embed_dim", 160))
    H = int(cfg.get("rnn_units", 768))
    T = int(cfg.get("seq_len", 64))

    enc_in = keras.Input(shape=(T,), dtype="int32", name="enc_in")
    dec_in = keras.Input(shape=(T,), dtype="int32", name="dec_in")

    emb = keras.layers.Embedding(V, E, mask_zero=False, name="shared_embed")

    # --- Encoder ---
    enc_x = emb(enc_in)
    enc_x = keras.layers.SpatialDropout1D(0.15)(enc_x)
    enc_seq, f_h, b_h = keras.layers.Bidirectional(
        keras.layers.GRU(H // 2, return_sequences=True, return_state=True,
                         dropout=0.25, recurrent_dropout=0.20),
        merge_mode="concat",
        name="encoder",
    )(enc_x)
    init_state = keras.layers.Concatenate()([f_h, b_h])

    # Masks (keep your registered layers)
    enc_mask_bool = IdToBoolMask(name="enc_mask")(enc_in)
    enc_mask_f    = BoolMaskToFloat(name="enc_mask_f")(enc_mask_bool)
    enc_seq = keras.layers.Multiply(name="enc_apply_mask")([enc_seq, enc_mask_f])
    enc_seq = keras.layers.LayerNormalization(name="enc_ln")(enc_seq)

    # --- Decoder ---
    dec_x = emb(dec_in)
    dec_x = keras.layers.SpatialDropout1D(0.15)(dec_x)
    dec_h = keras.layers.GRU(H, return_sequences=True,
                             dropout=0.25, recurrent_dropout=0.20,
                             name="decoder")(dec_x, initial_state=init_state)
    dec_h = keras.layers.LayerNormalization(name="dec_ln")(dec_h)

    # --- Attention ---
    attn = keras.layers.AdditiveAttention(name="attn")
    ctx  = attn([dec_h, enc_seq])

    # Head: small MLP + dropout before vocab projection
    mix  = keras.layers.Concatenate(name="concat_ctx")([dec_h, ctx])
    mix  = keras.layers.TimeDistributed(
        keras.layers.Dense(H, activation="tanh"), name="pre_softmax_dense"
    )(mix)
    mix  = keras.layers.Dropout(0.20)(mix)

    out  = keras.layers.TimeDistributed(
        keras.layers.Dense(V, activation="softmax"), name="token_probs"
    )(mix)

    model = keras.Model([enc_in, dec_in], out, name="seq2seq_attn")
    opt   = keras.optimizers.Adam(1e-3, clipnorm=1.0)

    try:
        loss = keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.05)
    except TypeError:
        loss = manual_label_smoothing_loss
    model.compile(optimizer=opt, loss=loss)

    return model

# -------------------------
# Sampling
# -------------------------
def sample_next(probs, temperature, top_k, top_p, prev_ids, rep_penalty):
    import numpy as np
    p = probs.astype(np.float64, copy=True)

    # repetition penalty (last ~10 ids)
    if rep_penalty and rep_penalty > 1.0 and prev_ids:
        for t in set(prev_ids[-10:]):
            p[t] /= rep_penalty

    # temperature on logits (not on probs!)
    if temperature and abs(temperature - 1.0) > 1e-6:
        logits = np.log(np.clip(p, 1e-12, 1.0))
        logits /= max(temperature, 1e-6)
        p = np.exp(logits)

    # top-k
    if top_k and top_k > 0:
        k = min(top_k, p.size)
        idxs = np.argpartition(-p, k-1)[:k]
        mask = np.zeros_like(p); mask[idxs] = p[idxs]; p = mask

    # top-p (nucleus)
    if top_p and top_p < 1.0:
        order = np.argsort(-p)
        cdf = np.cumsum(p[order])
        keep = order[cdf <= top_p]
        if keep.size == 0: keep = order[:1]
        mask = np.zeros_like(p); mask[keep] = p[keep]; p = mask

    s = p.sum()
    if s <= 0:
        p = probs / probs.sum()
    else:
        p /= s
    return int(np.random.choice(len(p), p=p))
    
def generate_from_prompt_seq2seq(model, cfg, prompt, stoi, itos):
    import numpy as np

    T = int(cfg.get("seq_len", 64))
    PAD = stoi["<PAD>"]; BOS = stoi["<BOS>"]; QID = stoi["<Q>"]; AID = stoi["<A>"]; EOS = stoi["<EOS>"]
    UNK = stoi.get("<UNK>", -1)

    # encoder tokens
    enc = encode_tokens(["<BOS>", "<Q>"] + tokenize(prompt) + ["<EOS>"], stoi)
    enc = ([PAD] * max(0, T - len(enc))) + enc
    enc = enc[-T:]

    # decoder seed
    dec_tokens = ["<A>"]
    out_ids, prev_ids = [], []

    rep_pen   = float(cfg.get("repetition_penalty", 1.0))
    top_k     = int(cfg.get("top_k", 16))
    top_p     = float(cfg.get("top_p", 0.92))
    temp      = max(float(cfg.get("temperature", 0.15)), 1e-6)
    min_toks  = int(cfg.get("min_toks", 0))
    eos_bias0 = float(cfg.get("eos_bias", 0.0))

    punct_ids = {stoi[t] for t in [",",".","!","?",";",":","-","—","(",")","'",'"'] if t in stoi}

    # helper: ban tokens that would repeat last trigram continuation
    def forbid_trigram_continuations(hist):
        bans = set()
        if len(hist) < 2:
            return bans
        a, b = hist[-2], hist[-1]
        for i in range(len(hist) - 2):
            if hist[i] == a and hist[i+1] == b:
                bans.add(hist[i+2])
        return bans

    for _ in range(int(cfg.get("max_new", 60))):
        din = encode_tokens(dec_tokens, stoi)
        din = ([PAD] * max(0, T - len(din))) + din
        din = din[-T:]

        probs_seq = model.predict(
            [np.array([enc], dtype="int32"), np.array([din], dtype="int32")],
            verbose=0
        )[0]  # (T, V)

        nonpad = int(np.count_nonzero(np.array(din) != PAD))
        last_pos = max(0, min(nonpad - 1, T - 1))
        p = probs_seq[last_pos].astype(np.float64, copy=True)

        # ---- masks & guards ----
        # block control tokens
        for tid in (PAD, BOS, QID, AID):
            p[tid] = 0.0

        # no punctuation as first token
        if not out_ids:
            for tid in punct_ids:
                p[tid] = 0.0

        # EOS control
        if len(out_ids) < min_toks:
            p[EOS] = 0.0
        else:
            # adaptive EOS boost after some length or when repetition is detected
            eos_bias = eos_bias0
            if len(out_ids) >= 12:
                eos_bias = max(eos_bias, 0.5)
            if len(prev_ids) >= 4 and prev_ids[-4:-2] == prev_ids[-2:]:
                eos_bias = max(eos_bias, 0.9)
            p[EOS] *= np.exp(eos_bias)

        # avoid UNK
        if UNK >= 0:
            p[UNK] *= 0.05

        # repetition penalty on recent history
        if rep_pen > 1.0 and prev_ids:
            for tid in set(prev_ids[-10:]):
                p[tid] /= rep_pen

        # hard no immediate repeat + heavy downweight last two
        if prev_ids:
            p[prev_ids[-1]] *= 0.02
        if len(prev_ids) >= 2:
            p[prev_ids[-2]] *= 0.15

        # trigram blocking: forbid any token that repeats the last (a,b,?)
        for bid in forbid_trigram_continuations(prev_ids):
            p[bid] = 0.0

        # ---- sampling ----
        # temperature on logits
        logits = np.log(np.clip(p, 1e-12, 1.0)) / temp
        p = np.exp(logits)

        # top-k
        if top_k and top_k > 0:
            k = min(top_k, p.size)
            keep = np.argpartition(-p, k - 1)[:k]
            mask = np.zeros_like(p); mask[keep] = p[keep]; p = mask

        # top-p
        if top_p < 1.0:
            order = np.argsort(-p)
            cdf = np.cumsum(p[order])
            keep = order[cdf <= top_p]
            if keep.size == 0:
                keep = order[:1]
            mask = np.zeros_like(p); mask[keep] = p[keep]; p = mask

        s = p.sum()
        if not np.isfinite(s) or s <= 0:
            p = np.ones_like(p) / p.size
        else:
            p /= s

        idx = int(np.random.choice(len(p), p=p))
        if idx == EOS:
            break

        out_ids.append(idx)
        prev_ids.append(idx)
        dec_tokens.append(itos.get(idx, "<UNK>"))

    toks = [itos.get(i, "<UNK>") for i in out_ids]
    return detok(toks).strip()


def generate_from_prompt(model, cfg, prompt, stoi, itos):
    # one-shot exemplar to steer the style
    ex_q, ex_a = nearest_example(prompt, cfg["pairs_path"])
    prefix_tokens = []
    if ex_q and ex_a:
        prefix_tokens += ["<BOS>", "<Q>"] + tokenize(ex_q) + ["<A>"] + tokenize(ex_a) + ["<EOS>"]

    # actual prompt
    prefix_tokens += ["<BOS>", "<Q>"] + tokenize(prompt) + ["<A>"]

    # build fixed-length context
    ctx = encode_tokens(prefix_tokens, stoi)
    ctx = ([PAD_ID] * max(0, cfg["seq_len"] - len(ctx))) + ctx
    ctx = ctx[-cfg["seq_len"]:]  # <-- this slice is enough; no second pad needed

    out_ids, prev_ids = [], []
    for _ in range(cfg["max_new"]):
        x = np.array([ctx], dtype="int32")
        probs = model.predict(x, verbose=0)[0]
        
        # ===== decoding guards =====
        probs = probs.astype(np.float64, copy=True)

        # down-bias <UNK>
        unk_id = stoi.get("<UNK>")
        if unk_id is not None and 0 <= unk_id < probs.shape[0]:
            probs[unk_id] *= 0.05

        # (A) don't sample control tokens
        for tid in (stoi["<PAD>"], stoi["<BOS>"], stoi["<Q>"], stoi["<A>"]):
            probs[tid] = 0.0

        # (B) EOS handling
        eos_id = stoi["<EOS>"]
        eos_bias = float(cfg.get("eos_bias", 0.0))
        if len(out_ids) < int(cfg.get("min_toks", 0)):
            probs[eos_id] = 0.0
        elif eos_bias != 0.0:
            probs[eos_id] *= np.exp(eos_bias)

        # (C) anti-stutter (comma, repeats, punct)
        punct_ids = {stoi[t] for t in [",",".","!","?",";",";",":","-","—","(",")","'",'"'] if t in stoi}
        comma_id = stoi.get(",", -1)
        if len(prev_ids) >= 2 and prev_ids[-1] == comma_id:
            probs[prev_ids[-2]] = 0.0
        if prev_ids and prev_ids[-1] in punct_ids:
            probs[prev_ids[-1]] = 0.0
        if prev_ids:
            probs[prev_ids[-1]] *= 0.2
        if len(prev_ids) >= 2:
            probs[prev_ids[-2]] *= 0.5

        s = probs.sum()
        if s > 0: probs /= s
        # ===== end guards =====

        idx = sample_next(
            probs,
            temperature=cfg["temperature"],
            top_k=cfg["top_k"],
            top_p=cfg["top_p"],
            prev_ids=prev_ids,
            rep_penalty=cfg["repetition_penalty"],
        )

        if idx == EOS_ID:
            break

        out_ids.append(idx)
        prev_ids.append(idx)
        ctx = (ctx + [idx])[-cfg["seq_len"]:]

    tokens_out = [itos.get(i, "<UNK>") for i in out_ids]
    if "<EOS>" in tokens_out:
        tokens_out = tokens_out[:tokens_out.index("<EOS>")]
    if "<A>" in tokens_out:
        tokens_out = tokens_out[tokens_out.index("<A>") + 1:]
    return detok(tokens_out)

# =========================
# Seq2Seq dataset 
# =========================
def build_seq2seq_data(pairs, stoi, max_q=64, max_a=64):

    if pairs and isinstance(pairs[0], dict):
        raise TypeError("Expected list of (q, a) tuples, got dicts. Check load_pairs().")
        
    PAD = stoi["<PAD>"]; BOS = stoi["<BOS>"]; QID = stoi["<Q>"]; AID = stoi["<A>"]; EOS = stoi["<EOS>"]

    ENC_IN, DEC_IN, DEC_OUT = [], [], []
    for q, a in pairs:
        q_ids = encode_tokens(["<BOS>", "<Q>"] + tokenize(q) + ["<EOS>"], stoi)
        a_ids = encode_tokens(tokenize(a) + ["<EOS>"], stoi)

        # decoder in/out (right-shifted)
        dec_in  = [AID] + a_ids[:-1]   # <A>, a0, a1, ..., a{L-1}
        dec_out = a_ids                # a0, a1, ..., a{L-1}, EOS


        # trim
        q_ids   = q_ids[:max_q]
        dec_in  = dec_in[:max_a]
        dec_out = dec_out[:max_a]

        # left-pad to fixed length
        enc_in = [PAD] * (max_q - len(q_ids)) + q_ids
        din    = [PAD] * (max_a - len(dec_in)) + dec_in
        dout   = [PAD] * (max_a - len(dec_out)) + dec_out

        ENC_IN.append(enc_in); DEC_IN.append(din); DEC_OUT.append(dout)

    return (
        np.array(ENC_IN, dtype="int32"),
        np.array(DEC_IN, dtype="int32"),
        np.array(DEC_OUT, dtype="int32"),
    )

# -------------------------
# Train routine
# -------------------------

def train_main(cfg, rebuild_vocab=True):
    import os, sys, json, tensorflow as tf

    pairs = load_pairs(cfg["pairs_path"])
    if not pairs:
        print("pairs.json is empty — add some Q/A pairs first.", file=sys.stderr)
        sys.exit(1)

    # vocab (trimmed)
    if rebuild_vocab or (not os.path.exists(cfg["vocab_path"])):
        tokens, stoi, itos = build_vocab_from_pairs(
            pairs, vocab_size=cfg.get("vocab_size", 650)
        )
        cfg["pad_id"] = int(stoi["<PAD>"])
        with open(cfg["vocab_path"], "w", encoding="utf-8") as f:
            json.dump({"tokens": tokens}, f, ensure_ascii=False, indent=2)
    else:
        data = json.load(open(cfg["vocab_path"], "r", encoding="utf-8"))
        tokens = data["tokens"]; stoi = {t:i for i,t in enumerate(tokens)}; itos = {i:t for i,t in enumerate(tokens)}
        cfg["pad_id"] = int(stoi["<PAD>"])

    # split by pair
    tr_pairs, va_pairs = split_pairs(pairs, cfg.get("val_frac", 0.15), cfg.get("seed", 42))
    if not tr_pairs or not va_pairs:
        print("Not enough pairs to split train/val.", file=sys.stderr)
        sys.exit(1)

    # build seq2seq tensors
    T = int(cfg.get("seq_len", 64))
    enc_tr, dec_tr, y_tr = build_seq2seq_data(tr_pairs, stoi, max_q=T, max_a=T)
    enc_va, dec_va, y_va = build_seq2seq_data(va_pairs, stoi, max_q=T, max_a=T)

    # mask out PAD in loss via sample_weight
    PAD = stoi["<PAD>"]
    sw_tr = (y_tr != PAD).astype("float32")
    sw_va = (y_va != PAD).astype("float32")

    print(f"train: {enc_tr.shape} {dec_tr.shape} -> {y_tr.shape} • val: {enc_va.shape}")

    model = build_seq2seq_attention(len(tokens), cfg)

    # ensure save dir exists
    model_path = cfg["model_path"]
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    ckpt = tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=1)
    es   = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1)
    rlr  = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1)

    hist = model.fit(
        [enc_tr, dec_tr], y_tr,
        sample_weight=sw_tr,
        validation_data=([enc_va, dec_va], y_va, sw_va),
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        callbacks=[ckpt, es, rlr],
        shuffle=True,
        verbose=1,
    )

    best = min(hist.history.get("val_loss", [float("inf")]))
    print(f"Best val_loss: {best:.4f}")
    print("Saved best model ->", model_path)


# -------------------------
# CLI
# -------------------------
def main():
    import argparse, os, sys, json
    import tensorflow as tf  # tf.keras everywhere
    from tensorflow import keras

    p = argparse.ArgumentParser(description="Tiny seq2seq token model")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---------- train ----------
    sp_train = sub.add_parser("train", help="Train model from pairs.json")
    sp_train.add_argument("--epochs", type=int, default=CFG["epochs"])
    sp_train.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    sp_train.add_argument("--seq-len", type=int, default=CFG["seq_len"])
    sp_train.add_argument("--val-frac", type=float, default=CFG["val_frac"])
    sp_train.add_argument("--embed-dim", type=int, default=CFG["embed_dim"])
    sp_train.add_argument("--rnn-units", type=int, default=CFG["rnn_units"])
    sp_train.add_argument("--vocab-size", type=int, default=CFG["vocab_size"])
    sp_train.add_argument("--bidirectional", action="store_true", help="Use BiGRU")
    sp_train.add_argument("--no-bidirectional", dest="bidirectional", action="store_false",
                          help="Disable BiGRU")
    sp_train.set_defaults(bidirectional=CFG["bidirectional"])
    sp_train.add_argument("--model-path", default="token_model.keras",
                          help="Where to save the best model (.keras)")

    # ---------- infer ----------
    sp_infer = sub.add_parser("infer", help="Generate a response")
    sp_infer.add_argument("prompt", type=str, help="Input question/prompt")
    sp_infer.add_argument("--temperature", type=float, default=CFG["temperature"])
    sp_infer.add_argument("--top-k", type=int, default=CFG["top_k"])
    sp_infer.add_argument("--top-p", type=float, default=CFG["top_p"])
    sp_infer.add_argument("--rep-penalty", type=float, default=CFG["repetition_penalty"])
    sp_infer.add_argument("--max-new", type=int, default=CFG["max_new"])
    sp_infer.add_argument("--min-toks", type=int, default=2)
    sp_infer.add_argument("--eos-bias", type=float, default=0.75)
    sp_infer.add_argument("--model-path", default="token_model.keras",
                          help="Which model file to load (.keras)")

    # ---------- add one pair ----------
    sp_add = sub.add_parser("add-pair", help='Add one "Q|A" pair and retrain briefly')
    sp_add.add_argument("pair", type=str, help='Format: "question|answer"')
    sp_add.add_argument("--epochs", type=int, default=12)

    # ---------- add many pairs from file ----------
    sp_addf = sub.add_parser("add-pairs-file", help="Add many pairs from JSON and retrain briefly")
    sp_addf.add_argument("file", type=str, help='JSON: [{"Q":"...","A":"..."}, ...]')
    sp_addf.add_argument("--epochs", type=int, default=12)

    args = p.parse_args()

    # ---------- TRAIN ----------
    if args.cmd == "train":
        cfg = CFG.copy()
        cfg.update({
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "val_frac": args.val_frac,
            "embed_dim": args.embed_dim,
            "rnn_units": args.rnn_units,
            "vocab_size": args.vocab_size,
            "bidirectional": bool(args.bidirectional),
            "model_path": args.model_path,
        })
        train_main(cfg, rebuild_vocab=True)
        return

    # common: load vocab (for infer/add modes)
    if not os.path.exists(CFG["vocab_path"]):
        print("Vocab not found. Run `python train.py train` first.", file=sys.stderr)
        sys.exit(1)
    with open(CFG["vocab_path"], "r", encoding="utf-8") as f:
        tokens = json.load(f)["tokens"]
    stoi = {t: i for i, t in enumerate(tokens)}
    itos = {i: t for i, t in enumerate(tokens)}

    # ---------- INFER ----------
    if args.cmd == "infer":
        model_path = args.model_path
        if not os.path.exists(model_path):
            print(f"Model not found at {model_path}. Train first or pass --model-path.", file=sys.stderr)
            sys.exit(1)
        model = keras.models.load_model(model_path)

        cfg = CFG.copy()
        cfg.update({
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "repetition_penalty": args.rep_penalty,
            "max_new": args.max_new,
            "pairs_path": CFG["pairs_path"],
            "min_toks": args.min_toks,
            "eos_bias": args.eos_bias,
            "model_path": model_path,
        })

        print(generate_from_prompt_seq2seq(model, cfg, args.prompt, stoi, itos))
        return

    # ---------- ADD ONE PAIR ----------
    if args.cmd == "add-pair":
        if "|" not in args.pair:
            print('Expected format: "question|answer"', file=sys.stderr)
            sys.exit(1)
        q, a = args.pair.split("|", 1)
        pairs = load_pairs(CFG["pairs_path"])
        pairs.append((q.strip(), a.strip()))
        save_pairs(CFG["pairs_path"], pairs)
        tmp = CFG.copy()
        tmp["epochs"] = args.epochs
        train_main(tmp, rebuild_vocab=True)
        print("Added pair and retrained.")
        return

    # ---------- ADD MANY FROM FILE ----------
    if args.cmd == "add-pairs-file":
        with open(args.file, "r", encoding="utf-8") as f:
            new = json.load(f)
        pairs = load_pairs(CFG["pairs_path"])
        normed = []
        for pitem in new:
            if "Q" in pitem and "A" in pitem:
                normed.append((pitem["Q"], pitem["A"]))
            elif "in" in pitem and "out" in pitem:
                normed.append((pitem["in"], pitem["out"]))
            else:
                raise ValueError("Expected keys Q/A or in/out")
        pairs.extend(normed)
        save_pairs(CFG["pairs_path"], pairs)
        tmp = CFG.copy()
        tmp["epochs"] = args.epochs
        train_main(tmp, rebuild_vocab=True)
        print(f"Added {len(normed)} pairs and retrained.")

if __name__ == "__main__":
    main()
