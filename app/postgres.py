import os

import psycopg
from psycopg.rows import dict_row


def rank(documents, vectors, query):
    # Geçici tablo bağlantı kapanınca silinir.
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("CREATE TEMP TABLE lab_docs(body text, embedding vector(384))")
        for text, vector in zip(documents, vectors):
            db.execute(
                "INSERT INTO lab_docs VALUES (%s,%s::vector)",
                (text, str(vector.tolist())),
            )
        return db.execute(
            "SELECT body,1-(embedding <=> %s::vector) AS score FROM lab_docs ORDER BY score DESC",
            (str(query.tolist()),),
        ).fetchall()
