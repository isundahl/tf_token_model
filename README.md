# Tiny Character-Level Chatbot (Live-Train)          Ian Sundahl                8/24/2025

A minimal character-level language model built with TensorFlow/Keras that learns letter patterns and completes text.  
Add training text, click Run, and watch it adapt in seconds. Perfect for quick demos and interviews.

## Features
- Character-level response model (IN → OUT) with `<eos>` termination
- Validation split, EarlyStopping, and ModelCheckpoint
- Optional Bidirectional GRU
- Top-k / Top-p (nucleus) sampling and repetition penalty
- Max output length cap
- CLI commands: train, infer, add pairs live
- JSON-based training data (`pairs.json`)
- Genearted JSON vocabulary (`vocab.json`)

## Files
app.py                 # Streamlit UI (primary vs fallback + scores)
train.py               # training pipeline + model builder
regression.py          # CLI generator for quick checks
pairs.json             # ["Q","A"] dataset (JSON list of objects)
vocab.json             # saved vocab (auto-created)
token_model*.keras     # saved models


## Quickstart
### 1. (Optionally) Create a virtual environment.
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies. 
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

### 3. Run directly through python or jupyter notebook. 

jupyter notebook tf_character_completion.ipynb

OR

python train.py

### Data format

pairs.json is a JSON array of objects, each with “Q” and “A”:

[
  {"Q": "how are you", "A": "i'm doing well today, thanks for asking."},
  {"Q": "who is maia", "A": "someone i’m trying to impress with a clean demo"}
]


Keep answers short, consistent, and in full sentences when possible. Add many paraphrases of the question, but keep one canonical answer per intent.

Bulk-adding examples

Paste additional blocks (like the ones we generated) directly into pairs.json.
De-duplicate occasionally to keep the dataset tidy.

Training

The trainer builds/loads a vocab, creates teacher-forced sequences, and compiles with a masked + smoothed loss (PAD tokens are ignored).

# Fresh train (recommended after changing data or tokenization)
python train.py train --epochs 80 --batch-size 64 --model-path token_model_v3.keras --bidirectional


Tips:

EarlyStopping and ReduceLROnPlateau are enabled; longer epoch counts are fine.

Use a new model path when experimenting so you can A/B (e.g., _v2, _v3).

Important training details

After vocabulary is (re)built, we store:

cfg["pad_id"] = stoi["<PAD>"]


Loss is masking PAD with light label smoothing to prevent “common-word mush.”

Decoder uses teacher forcing:
dec_in = ["<A>"] + answer_tokens
dec_out = answer_tokens + ["<EOS>"]

# Running the UI
streamlit run app.py


Type your question and click Generate.

You’ll see two cards:

Primary – Seq2Seq (model output + confidence)

Fallback – Classic (nearest Q/A + similarity)

The higher-scoring option is marked recommended (you can tune this).

Tuning the decision

Inside app.py you can adjust:

CFG["sim_weight"]    = 1.0   # similarity weight for fallback
CFG["winner_margin"] = 0.05  # require model_conf ≥ sim * weight + margin

# Regression (CLI) check

Handy for quick sanity tests without the UI:

python regression.py --model-path token_model_v3.keras


It prints the model’s answer for a few prompts and the elapsed time.