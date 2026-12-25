import json
import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .context import build_context
from .evaluation import benchmark, evaluate
from .provider import FLASH, PRO, ask
from .refunds import review
from .search import MODEL, ROOT, embed, tokens

load_dotenv(ROOT / ".env")
(ROOT / "results").mkdir(exist_ok=True)
app = FastAPI(
    title="LLM Engineering Lab",
    description="Önce yerel deneyleri aç. Try it out → Execute ile örnek girdiyi çalıştır. Canlı deneyler ücretlidir.",
    version="1.0.0",
    swagger_ui_parameters={"defaultModelsExpandDepth": -1, "docExpansion": "list"},
)
LOCAL = "01 · Yerel deneyler"
LIVE = "02 · Ücretli API deneyleri"


class Question(BaseModel):
    text: str = Field(
        default="Kılıfı çamaşır makinesine atabilir miyim?",
        min_length=1,
        max_length=500,
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "app" / "index.html")


@app.post("/tokens", tags=[LOCAL], summary="1 · Metni tokenlara ayır")
def tokenize(question: Question):
    return tokens(question.text)


@app.post("/embedding", tags=[LOCAL], summary="2 · Soruyu 384 sayıya dönüştür")
def embedding(question: Question):
    vector = embed([question.text])[0]
    return dict(dimensions=len(vector), vector=vector.tolist())


@app.post("/search", tags=[LOCAL], summary="3 · Belgeleri sırala ve bağlamı hazırla")
def search(question: Question):
    return build_context(question.text)


@app.post(
    "/benchmark",
    tags=[LOCAL],
    summary="4 · İki embedding modelini 100 soru ile karşılaştır",
)
def compare():
    return [benchmark(name) for name in ("all-MiniLM-L6-v2", MODEL)]


@app.post("/rag", tags=[LIVE], summary="Seçilen belgeyle yanıt üret · 1 çağrı")
def rag(question: Question):
    report = build_context(question.text)
    answer = ask(
        "Sadece source ile son soruyu yanıtla. Kaynak yetmezse bilmiyorum de.",
        json.dumps(report["context"], ensure_ascii=False),
    )
    return dict(**report, response=answer)


@app.post("/refund", tags=[LIVE], summary="İade önerisini düzelt · 1 çağrı")
def refund(force_failure: bool = False):
    return review(force_failure)


@app.post("/cache", tags=[LIVE], summary="Ortak başlangıcın etkisini ölç · 3 çağrı")
def cache():
    prefix = "Yalnız raf kodunu yaz.\n" + "\n".join(
        f"Ürün {i} raf K{300 + i}" for i in range(100)
    )
    first = ask(prefix, "Ürün 17?")
    time.sleep(2.5)
    return [first, ask(prefix, "Ürün 59?"), ask("Yeni liste. " + prefix, "Ürün 59?")]


@app.post(
    "/evaluate", tags=[LIVE], summary="Flash ve Pro niyet sınıflandırması · 16 çağrı"
)
def run_eval(baseline: bool = False):
    return [evaluate(model, baseline) for model in (FLASH, PRO)]


@app.post("/openai-cache", tags=[LIVE], summary="OpenAI önbelleğini ölç · 2 çağrı")
def openai_cache():
    model = os.getenv("OPENAI_MODEL")
    if not model or model in (FLASH, PRO):
        raise HTTPException(400, "OPENAI_MODEL eksik veya geçersiz")
    prefix = "\n".join(f"Ürün {i} raf K{300 + i}" for i in range(250))
    return [ask(prefix, f"Ürün {i} raf kodu nedir?", model) for i in (17, 59)]
