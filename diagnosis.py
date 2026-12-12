
import argparse, json, pathlib, sys, time, re

def section(title):
    bar = "="*max(8, len(title))
    print(f"\n{title}\n{bar}")

def load_vocab(vocab_path):
    p = pathlib.Path(vocab_path)
    if not p.exists():
        print(f"[ERR] Vocab not found: {p.resolve()}")
        sys.exit(2)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        tokens = data["tokens"]
    except Exception as e:
        print(f"[ERR] Failed reading vocab: {e}")
        sys.exit(2)
    stoi = {t:i for i,t in enumerate(tokens)}
    itos = {i:t for i,t in enumerate(tokens)}
    return tokens, stoi, itos

def check_model_vocab(model_path, vocab_path):
    section("STEP 1: Model vs Vocab size")
    try:
        import tensorflow as tf
    except Exception as e:
        print(f"[ERR] TensorFlow import failed: {e}")
        sys.exit(2)
    mp = pathlib.Path(model_path)
    if not mp.exists():
        print(f"[ERR] Model not found: {mp.resolve()}")
        sys.exit(2)
    import importlib
    importlib.import_module("train")  # registers the custom layers and loss
    model = tf.keras.models.load_model(mp, compile=False)
    tokens, _, _ = load_vocab(vocab_path)
    mv = model.output_shape[-1]
    vv = len(tokens)
    print("model vocab size:", mv)
    print("file  vocab size:", vv)
    print("match:", mv == vv)
    return mv == vv

def check_specials(vocab_path):
    section("STEP 2: Special token indices")
    tokens, stoi, _ = load_vocab(vocab_path)
    must = ["<PAD>", "<BOS>", "<Q>", "<A>", "<EOS>", "<UNK>"]
    got = {k: stoi.get(k, None) for k in must}
    print(got)
    ok = got == {"<PAD>":0,"<BOS>":1,"<Q>":2,"<A>":3,"<EOS>":4,"<UNK>":5}
    print("expected order:", {"<PAD>":0,"<BOS>":1,"<Q>":2,"<A>":3,"<EOS>":4,"<UNK>":5})
    print("match:", ok)
    return ok

def mini_overfit():
    section("STEP 3: One-pair overfit sanity")
    import importlib
    try:
        train = importlib.import_module("train")
        import tensorflow as tf
        import numpy as np
    except Exception as e:
        print(f"[ERR] Imports failed: {e}")
        return False
    pairs=[("do you drink coffee","yes, my bloodstream is basically espresso")]
    tokens, stoi, itos = train.build_vocab_from_pairs(pairs, vocab_size=2000)
    X,y = train.build_dataset(pairs, stoi, 64, 1)
    if X.shape[0] == 0:
        print("[ERR] build_dataset returned no samples")
        return False
    model = train.build_model(len(stoi), {"seq_len":64,"embed_dim":128,"rnn_units":256,"bidirectional":False})
    model.fit(X,y,epochs=40,batch_size=32,verbose=0)
    CFG={"seq_len":64,"temperature":0.0,"top_k":1,"top_p":1.0,"repetition_penalty":1.0,"max_new":20,"pairs_path":"pairs.json","min_toks":3,"eos_bias":-2}
    out = train.generate_from_prompt(model, CFG, "do you drink coffee", stoi, itos)
    print("Output:", out)
    ok = "espresso" in out.lower() or "coffee" in out.lower()
    print("looks ok:", ok)
    return ok

def main():
    ap = argparse.ArgumentParser(description="Ian's Token Model Diagnostics")
    ap.add_argument("--model-path", default="token_model.keras")
    ap.add_argument("--vocab", default="vocab.json")
    args = ap.parse_args()

    ok1 = check_model_vocab(args.model_path, args.vocab)
    ok2 = check_specials(args.vocab)
    ok3 = mini_overfit()

    section("SUMMARY")
    print(f"Model/Vocab size match: {ok1}")
    print(f"Special token order ok: {ok2}")
    print(f"Mini overfit passed   : {ok3}")
    if not (ok1 and ok2 and ok3):
        print("\nAction items:")
        if not ok1:
            print("- Use matching model/vocab. Delete vocab.json and retrain, then keep that pair together.")
        if not ok2:
            print("- Make sure SPECIALS = ['<PAD>','<BOS>','<Q>','<A>','<EOS>','<UNK>'] are prepended in that exact order in build_vocab_from_pairs.")
        if not ok3:
            print("- Investigate generate_from_prompt loop/guards and sample_next temperature handling.")
        sys.exit(1)

if __name__ == "__main__":
    main()
