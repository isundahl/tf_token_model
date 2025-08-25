# regression.py (enhanced)
import os, json, argparse, importlib, time, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

def load_vocab(vocab_path):
    data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    tokens = data["tokens"]
    stoi = {t:i for i,t in enumerate(tokens)}
    itos = {i:t for i,t in enumerate(tokens)}
    return tokens, stoi, itos

def load_model_any(path, unsafe=False):
    # Import train so custom objects are available (if present)
    try:
        train = importlib.import_module("train")
    except Exception:
        train = None

    custom_objects = {}
    if train is not None:
        # optional custom layers/ops you may have defined
        for name in ("IdToBoolMask", "BoolMaskToFloat"):
            if hasattr(train, name):
                custom_objects[name] = getattr(train, name)

        # map legacy serialized loss names to a concrete function, if available
        for nm in ("manual_label_smoothing_loss", "loss"):
            if hasattr(train, nm) and callable(getattr(train, nm)):
                fn = getattr(train, nm)
                custom_objects.setdefault("manual_label_smoothing_loss", fn)
                custom_objects["loss"] = fn
                custom_objects["function"] = fn  # some old checkpoints serialize as "function"

    if unsafe:
        try:
            keras.config.enable_unsafe_deserialization()
        except Exception:
            pass

    # IMPORTANT: compile=False avoids deserializing the old loss entirely
    try:
        return keras.models.load_model(
            path,
            custom_objects=custom_objects,
            compile=False,
            safe_mode=not unsafe,
        )
    except TypeError:
        # Some TF-Keras builds don't support safe_mode
        return keras.models.load_model(
            path,
            custom_objects=custom_objects,
            compile=False,
        )


def get_generator(train_mod, pref):
    if pref == "seq2seq":
        return getattr(train_mod, "generate_from_prompt_seq2seq", None)
    if pref == "simple":
        return getattr(train_mod, "generate_from_prompt", None)
    # auto
    return getattr(train_mod, "generate_from_prompt_seq2seq", None) or getattr(train_mod, "generate_from_prompt", None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="token_model.keras")
    ap.add_argument("--vocab", default="vocab.json")
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--unsafe-load", action="store_true")

    # decoding
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--min-toks", type=int, default=4)
    ap.add_argument("--eos-bias", type=float, default=-3.0)
    ap.add_argument("--seq-len", type=int, default=64)

    # selection & input
    ap.add_argument("--gen", choices=["auto","seq2seq","simple"], default="auto")
    ap.add_argument("--tests-file", help="JSON list of prompts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # deterministic-ish runs
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    # load train + generator
    try:
        train = importlib.import_module("train")
    except Exception as e:
        print(f"[fatal] could not import train.py: {e}", file=sys.stderr); sys.exit(2)
    gen = get_generator(train, args.gen)
    if gen is None:
        print("[fatal] no generator found in train.py (need generate_from_prompt_seq2seq or generate_from_prompt)", file=sys.stderr)
        sys.exit(2)

    # vocab/model
    if not Path(args.vocab).exists():
        print(f"[fatal] vocab not found at {args.vocab}", file=sys.stderr); sys.exit(2)
    tokens, stoi, itos = load_vocab(args.vocab)

    if not Path(args.model_path).exists():
        print(f"[fatal] model not found at {args.model_path}", file=sys.stderr); sys.exit(2)
    model = load_model_any(args.model_path, unsafe=args.unsafe_load)

    # config
    CFG = {
        "seq_len": args.seq_len,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.rep_penalty,
        "max_new": args.max_new,
        "min_toks": args.min_toks,
        "eos_bias": args.eos_bias,
        "pairs_path": args.pairs,
    }

    # tests
    if args.tests_file:
        prompts = json.loads(Path(args.tests_file).read_text(encoding="utf-8"))
        if not isinstance(prompts, list):
            print("[fatal] tests-file must be a JSON list of strings", file=sys.stderr); sys.exit(2)
    else:
        prompts = [
            "who is maia",
            "what are you coding today",
            "do you drink coffee",
            "what sport do you play",
            "how do you handle feature creep",
            "favorite serving drill",
            "what frustrates you in vr dev",
        ]

    # run
    print(f"# model={args.model_path} gen={args.gen} seq_len={args.seq_len} seed={args.seed}")
    any_empty = False
    t0 = time.time()
    for i, q in enumerate(prompts, 1):
        s = time.time()
        a = gen(model, CFG, q, stoi, itos)
        dt = (time.time() - s)
        if not a or not a.strip():
            any_empty = True
        print(f"[{i:02d}] {q}\n -> {a}\n ({dt:.2f}s)")
    print(f"# total {len(prompts)} prompts in {time.time()-t0:.2f}s")
    sys.exit(1 if any_empty else 0)

if __name__ == "__main__":
    main()
