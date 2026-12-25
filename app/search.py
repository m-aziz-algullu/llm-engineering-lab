"""Yerel arama. Vektörler normalize edildiği için iç çarpım kosinüs benzerliğidir."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tiktoken
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "models" / "tokens"))
MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DOCUMENTS = [
    "Kahverengi kılıf çamaşır makinesinde 30 derecede hassas programda yıkanabilir.",
    "Teslimat süresi 3 iş günüdür.",
    "İade için 14 gün içinde başvuru gerekir.",
    "Kırlent ölçüsü 45 x 45 cm.",
]


def tokens(text):
    encoding = tiktoken.get_encoding("o200k_base")
    ids = encoding.encode_ordinary(text)
    return dict(count=len(ids), ids=ids, parts=[encoding.decode([i]) for i in ids])


@lru_cache(maxsize=2)
def load_model(name):
    folder = ROOT / "models" / "Xenova" / name
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>") or 0)
    session = ort.InferenceSession(
        str(folder / "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def embed(texts, name=MODEL):
    tokenizer, session = load_model(name)
    batch = tokenizer.encode_batch(texts)
    inputs = {
        "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
        "attention_mask": np.array(
            [item.attention_mask for item in batch], dtype=np.int64
        ),
        "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
    }
    hidden = session.run(
        None, {field.name: inputs[field.name] for field in session.get_inputs()}
    )[0]
    # Dolgu tokenlarını ortalamaya katma.
    mask = inputs["attention_mask"][:, :, None]
    pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def search(question):
    vectors = embed([*DOCUMENTS, question])
    query = vectors[-1]
    if os.getenv("DATABASE_URL"):
        from .postgres import rank

        return rank(DOCUMENTS, vectors[:-1], query)
    scores = vectors[:-1] @ query
    return [
        {"body": DOCUMENTS[i], "score": float(scores[i])} for i in np.argsort(-scores)
    ]
