import json
import os
import time

import httpx
from fastapi import HTTPException

from .search import ROOT

FLASH = "deepseek-flash"
PRO = "deepseek-v4-pro"


def ask(system, user, model=FLASH, json_mode=False):
    openai = model not in (FLASH, PRO)
    key = os.getenv("OPENAI_API_KEY" if openai else "DEEPSEEK_API_KEY")
    if os.getenv("ENABLE_PAID_CALLS") != "1" or not key:
        raise HTTPException(
            403, "Canlı çağrılar kapalı veya anahtar eksik. README dosyasına bak."
        )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if openai:
        url = "https://api.openai.com/v1/chat/completions"
        body["max_completion_tokens"] = 120
    else:
        url = "https://api.deepseek.com/chat/completions"
        body.update(thinking={"type": "disabled"}, max_tokens=120)
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    start = time.perf_counter()
    try:
        response = httpx.post(
            url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=30
        )
        response.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(
            502, "Model servisi yanıt vermedi veya isteği reddetti."
        ) from None
    data = response.json()
    usage = data["usage"]
    row = dict(
        model=model,
        answer=data["choices"][0]["message"]["content"],
        ms=round((time.perf_counter() - start) * 1000),
        usage=usage,
    )
    if not openai:
        # Eski deneyle karşılaştırmak için aynı örnek USD tarifesi.
        hit, miss, output = (
            (0.006, 0.30, 1.2) if model == FLASH else (0.044, 1.32, 3.96)
        )
        row["peakUSD"] = (
            usage["prompt_cache_hit_tokens"] * hit
            + usage["prompt_cache_miss_tokens"] * miss
            + usage["completion_tokens"] * output
        ) / 1_000_000
    with (ROOT / "results" / "python.jsonl").open("a", encoding="utf8") as log:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
