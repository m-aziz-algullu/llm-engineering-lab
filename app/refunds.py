"""Yalnızca öneriyi doğrular. Gerçek ödeme yapmaz."""

import json
import sqlite3
from contextlib import closing

from pydantic import BaseModel, ValidationError

from .provider import ask


class Proposal(BaseModel):
    id: str
    amount: int


def sample_order():
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute(
            "CREATE TABLE orders(id TEXT,owner TEXT,paid INTEGER,refunded INTEGER)"
        )
        db.execute("INSERT INTO orders VALUES ('F42','test',800,200)")
        row = db.execute(
            "SELECT *,paid-refunded AS available FROM orders WHERE id=? AND owner=?",
            ("F42", "test"),
        ).fetchone()
        return dict(row)


def validate(candidate, order):
    try:
        proposal = Proposal.model_validate(candidate, strict=True)
    except ValidationError:
        return "Şema hatası"
    if proposal.id != order["id"]:
        return "Sipariş uyuşmuyor"
    if proposal.amount != order["available"]:
        return f"Kalan tutar {order['available']} olmalı"


def review(force_failure=False):
    order = sample_order()
    candidate = {"id": "F42", "amount": 800}
    steps = []
    for attempt in range(2):
        error = validate(candidate, order)
        steps.append(dict(candidate=candidate, error=error))
        if not error:
            return dict(status="valid_proposal", steps=steps)
        if attempt == 1:
            break
        # Yalnızca bir kez düzeltme iste.
        response = ask(
            "Kalan tutar için id ve amount alanlarını JSON döndür.",
            json.dumps(dict(order=order, candidate=candidate, error=error)),
            json_mode=True,
        )
        try:
            candidate = json.loads(response["answer"])
        except (ValueError, TypeError):
            candidate = None
        if force_failure:
            candidate = {"id": "F42", "amount": 999}
    return dict(status="manual_review", steps=steps)
