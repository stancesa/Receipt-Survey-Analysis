"""Small, private SQLite knowledge base for local receipt parsing."""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable

DEFAULT_DB_PATH = Path(os.getenv("RECEIPT_KNOWLEDGE_DB", "data/receipt_knowledge.sqlite3"))


def connect(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row
    return conn


def initialize(path: str | Path = DEFAULT_DB_PATH) -> None:
    with closing(connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS merchant_rules (
                id INTEGER PRIMARY KEY, merchant TEXT NOT NULL, ocr_hint TEXT NOT NULL,
                canonical_name TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
                UNIQUE(merchant, ocr_hint)
            );
            CREATE TABLE IF NOT EXISTS survey_facts (
                id INTEGER PRIMARY KEY, merchant TEXT NOT NULL, topic TEXT NOT NULL,
                fact TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'user-confirmed',
                UNIQUE(merchant, topic, fact)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_search USING fts5(
                kind UNINDEXED, merchant, content, source_id UNINDEXED
            );
        """)


def add_merchant_rule(merchant: str, ocr_hint: str, canonical_name: str, note: str = "",
                      path: str | Path = DEFAULT_DB_PATH) -> None:
    initialize(path)
    with closing(connect(path)) as conn, conn:
        conn.execute("""INSERT INTO merchant_rules(merchant, ocr_hint, canonical_name, note)
                        VALUES (?, ?, ?, ?) ON CONFLICT(merchant, ocr_hint) DO UPDATE SET
                        canonical_name=excluded.canonical_name, note=excluded.note""",
                     (merchant.strip(), ocr_hint.strip(), canonical_name.strip(), note.strip()))
        conn.execute("INSERT INTO knowledge_search(kind, merchant, content, source_id) VALUES (?, ?, ?, ?)",
                     ("merchant_rule", merchant, f"{ocr_hint} {canonical_name} {note}", ocr_hint))


def add_survey_fact(merchant: str, topic: str, fact: str, path: str | Path = DEFAULT_DB_PATH) -> None:
    initialize(path)
    with closing(connect(path)) as conn, conn:
        conn.execute("INSERT OR IGNORE INTO survey_facts(merchant, topic, fact) VALUES (?, ?, ?)",
                     (merchant.strip(), topic.strip(), fact.strip()))
        conn.execute("INSERT INTO knowledge_search(kind, merchant, content, source_id) VALUES (?, ?, ?, ?)",
                     ("survey_fact", merchant, f"{topic} {fact}", topic))


def lookup_context(merchant: str | None, queries: Iterable[str], limit: int = 6,
                   path: str | Path = DEFAULT_DB_PATH) -> list[str]:
    """Return compact relevant user-confirmed facts for a local LLM prompt."""
    if not merchant or not Path(path).exists():
        return []
    terms = re.findall(r"[A-Za-z0-9]{3,}", " ".join(queries))[:16]
    if not terms:
        return []
    try:
        with closing(connect(path)) as conn, conn:
            rows = conn.execute("""SELECT kind, content FROM knowledge_search
                WHERE knowledge_search MATCH ? AND merchant = ?
                ORDER BY bm25(knowledge_search) LIMIT ?""", (" OR ".join(terms), merchant, limit)).fetchall()
        return [f"{row['kind']}: {row['content']}" for row in rows]
    except sqlite3.OperationalError:
        return []
