# Tiny Token-Level Chatbot (Seq2Seq)          Ian Sundahl                8/24/2025

A small question-and-answer chatbot built with TensorFlow/Keras. It splits text into word and punctuation tokens and trains a sequence-to-sequence model on Q/A pairs, so you can add a pair, retrain, and see the answer change.

## Features
- Word-level seq2seq model: bidirectional GRU encoder, GRU decoder, additive attention, `<EOS>` termination
- Train/validation split by pair, EarlyStopping, ReduceLROnPlateau and ModelCheckpoint
- Top-k / top-p (nucleus) sampling, repetition penalty and trigram blocking
- Max output length cap
- CLI commands: train, infer, add one pair, add pairs from a file
- Streamlit UI that shows the model's answer next to a nearest-pair fallback
- JSON training data (`pairs.json`) and a generated vocabulary (`vocab.json`)

## Files
```
app.py                        # Streamlit UI (model answer vs nearest-pair fallback)
train.py                      # training pipeline, model builder, sampling, CLI
regression.py                 # prints the model's answers for a set of prompts
diagnosis.py                  # sanity checks: model/vocab match, special tokens, one-pair overfit
pairs.json                    # Q/A dataset (JSON list of objects)
vocab.json                    # saved vocab (rebuilt on every train)
token_model.keras             # trained model that matches vocab.json
tf_character_completion.ipynb # earlier character-level version, as a notebook
```

## Quickstart
Tested with Python 3.13, TensorFlow 2.22 and Keras 3.16. TensorFlow 2.16 or newer is needed, because the saved model is a Keras 3 file.

### 1. (Optionally) Create a virtual environment.
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies.
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 3. Try the trained model.
```bash
python train.py infer "do you drink coffee"
streamlit run app.py
```

### 4. Retrain.
```bash
python train.py train
```

## Data format

`pairs.json` is a JSON array of objects, each with "Q" and "A":

```json
[
  {"Q": "how are you", "A": "i'm doing well today, thanks for asking."},
  {"Q": "do you drink coffee", "A": "mostly americano - strong and simple"}
]
```

Keep answers short and consistent. Add many paraphrases of a question, but keep one answer per intent.

To add pairs from the command line:
```bash
python train.py add-pair "what is your favorite color|blue"
python train.py add-pairs-file more_pairs.json
```
Both retrain briefly afterwards. The Streamlit sidebar has the same "Add Pair + Retrain" option.

## Training

The trainer rebuilds the vocab, splits the pairs into train and validation sets, builds teacher-forced decoder sequences, and trains with label smoothing while PAD positions are ignored.

```bash
# Fresh train with a new model path, so you can compare versions
python train.py train --epochs 80 --batch-size 64 --model-path token_model_v3.keras
```

Tips:
- EarlyStopping and ReduceLROnPlateau are on, so longer epoch counts are fine.
- Training rewrites `vocab.json`. Keep each model file together with the vocab it was trained with.
- Pairs in the validation split are never trained on, so the model can't answer those exactly. The UI's nearest-pair fallback covers them.

Decoder inputs use teacher forcing:
```
dec_in  = ["<A>"] + answer_tokens
dec_out = answer_tokens + ["<EOS>"]
```

## Running the UI
```bash
streamlit run app.py
```
Type a question and click Generate. You'll see two cards:
- Primary: the seq2seq model's answer
- Fallback: the closest question in `pairs.json` and its answer, with a similarity score

## Checks
```bash
python diagnosis.py     # model/vocab size, special token order, one-pair overfit test
python regression.py    # answers for a fixed set of prompts, with timings
```
`regression.py --tests-file prompts.json` takes your own list of prompts.
