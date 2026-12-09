"""Postgres storage: one table, two indexes (HNSW for vectors, GIN for full text)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .chunking import Chunk


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def create_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            id        text PRIMARY KEY,
            slug      text NOT NULL,
            section   text NOT NULL,
            ordinal   int  NOT NULL,
            header    text NOT NULL,
            body      text NOT NULL,
            embedding vector({dim}) NOT NULL,       -- header + body
            embedding_body vector({dim}) NOT NULL,  -- body only (ablation)
            -- header terms (drug names, section) weigh more than body terms
            tsv tsvector GENERATED ALWAYS AS (
                setweight(to_tsvector('english', header), 'A') ||
                setweight(to_tsvector('english', body), 'D')
            ) STORED
        )
        """
    )


def create_indexes(conn: psycopg.Connection) -> None:
    for col in ("embedding", "embedding_body"):
        conn.execute(f"CREATE INDEX chunks_{col}_hnsw ON chunks USING hnsw ({col} vector_cosine_ops)")
    conn.execute("CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv)")
    conn.execute("ANALYZE chunks")


def insert_chunks(
    conn: psycopg.Connection,
    chunks: Sequence[Chunk],
    vectors: Sequence[np.ndarray],
    body_vectors: Sequence[np.ndarray],
) -> None:
    with (
        conn.cursor() as cur,
        cur.copy(
            "COPY chunks (id, slug, section, ordinal, header, body, embedding, embedding_body) FROM STDIN (FORMAT BINARY)"
        ) as copy,
    ):
        copy.set_types(["text", "text", "text", "int4", "text", "text", "vector", "vector"])
        for c, v, b in zip(chunks, vectors, body_vectors, strict=True):
            copy.write_row((c.id, c.slug, c.section, c.ordinal, c.header, c.body, v, b))


def count(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    return int(row[0]) if row else 0
