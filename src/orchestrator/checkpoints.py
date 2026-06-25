"""Checkpoint/persistência de estado do orquestrador.

Estratégia (documentada): o pacote ``langgraph-checkpoint-sqlite`` NÃO está
instalado no ambiente e não é permitido alterar o ``pyproject.toml``. Por isso:

- usamos o ``InMemorySaver`` nativo do LangGraph como checkpointer por-passo do
  grafo (mecanismo de checkpoint já previsto pelo projeto);
- e persistimos duravelmente os snapshots de estado em SQLite via
  :class:`SqliteStateStore`, implementada apenas com a stdlib (``sqlite3``),
  atendendo à diretriz "SQLite para checkpoints" sem nova dependência.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver


def build_checkpointer() -> InMemorySaver:
    """Retorna o checkpointer por-passo do grafo (in-memory, nativo)."""
    return InMemorySaver()


class SqliteStateStore:
    """Persistência simples de snapshots de estado em SQLite (stdlib)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS checkpoints ("
                "thread_id TEXT NOT NULL, step INTEGER NOT NULL, "
                "state_json TEXT NOT NULL, PRIMARY KEY (thread_id, step))"
            )

    def save_snapshots(self, thread_id: str, states: list[dict[str, Any]]) -> int:
        """Persiste uma lista ordenada de snapshots de estado para um thread."""
        rows = [
            (thread_id, step, json.dumps(state, ensure_ascii=False))
            for step, state in enumerate(states)
        ]
        with sqlite3.connect(self._db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO checkpoints(thread_id, step, state_json) "
                "VALUES (?, ?, ?)",
                rows,
            )
        return len(rows)

    def load_latest(self, thread_id: str) -> dict[str, Any] | None:
        """Carrega o último snapshot persistido de um thread (ou ``None``)."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE thread_id = ? "
                "ORDER BY step DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def count(self, thread_id: str) -> int:
        """Quantidade de snapshots persistidos para um thread."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return int(row[0])
