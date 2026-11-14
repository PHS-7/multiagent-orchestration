"""Checkpoint/persistência de estado do orquestrador.

Estratégia (documentada): o pacote ``langgraph-checkpoint-sqlite`` NÃO está
instalado no ambiente e não é permitido alterar o ``pyproject.toml``. Por isso:

- usamos o ``InMemorySaver`` nativo do LangGraph como checkpointer por-passo do
  grafo (mecanismo de checkpoint já previsto pelo projeto);
- e persistimos duravelmente os snapshots de estado em SQLite via
  :class:`SqliteStateStore`, implementada apenas com a stdlib (``sqlite3``),
  atendendo à diretriz "SQLite para checkpoints" sem nova dependência;
- para retomada entre processos (pausa HITL real), :class:`SqliteCheckpointSaver`
  estende o ``InMemorySaver`` gravando em SQLite, a cada checkpoint, o conteúdo
  já serializado pelo LangGraph, e recarregando-o na construção. Um processo
  novo que abra o mesmo arquivo enxerga os checkpoints do processo anterior.
"""

import json
import pickle
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver


def build_checkpointer() -> InMemorySaver:
    """Retorna o checkpointer por-passo do grafo (in-memory, nativo)."""
    return InMemorySaver()


class SqliteCheckpointSaver(InMemorySaver):
    """Checkpointer do LangGraph com persistência durável em SQLite (stdlib).

    Escrita direta (*write-through*): após cada ``put``/``put_writes`` o
    conteúdo do checkpointer é regravado no arquivo. Os valores guardados são
    os bytes já serializados pelo ``serde`` do LangGraph; o arquivo é um
    artefato local do próprio experimento (não é lido de fontes externas).
    Adequado ao volume do protótipo (dezenas de checkpoints por execução).
    """

    _TABLE = "langgraph_checkpoints"

    def __init__(self, db_path: str | Path) -> None:
        super().__init__()
        self._db_path = str(db_path)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self._TABLE} ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), payload BLOB NOT NULL)"
            )
            row = conn.execute(f"SELECT payload FROM {self._TABLE} WHERE id = 1").fetchone()
        if row:
            self._restore(pickle.loads(row[0]))

    def _restore(self, payload: dict[str, Any]) -> None:
        for thread_id, namespaces in payload["storage"].items():
            for namespace, checkpoints in namespaces.items():
                self.storage[thread_id][namespace].update(checkpoints)
        for key, value in payload["writes"].items():
            self.writes[key].update(value)
        self.blobs.update(payload["blobs"])

    def _flush(self) -> None:
        payload = {
            "storage": {
                thread_id: {ns: dict(cps) for ns, cps in namespaces.items()}
                for thread_id, namespaces in self.storage.items()
            },
            "writes": {key: dict(value) for key, value in self.writes.items()},
            "blobs": dict(self.blobs),
        }
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO {self._TABLE}(id, payload) VALUES (1, ?)",
                (pickle.dumps(payload),),
            )

    def put(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        result = super().put(config, checkpoint, metadata, new_versions)
        self._flush()
        return result

    def put_writes(
        self,
        config: Any,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        super().put_writes(config, writes, task_id, task_path)
        self._flush()

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._flush()

    def count(self, thread_id: str) -> int:
        """Quantidade de checkpoints persistidos para um thread."""
        return sum(len(cps) for cps in self.storage.get(thread_id, {}).values())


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
