"""Keeps a history of drift reports in a small SQLite file."""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import List, Optional


class ReportStore:
    def __init__(self, path: str = ":memory:"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS reports ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " checked_at TEXT NOT NULL,"
            " source TEXT,"
            " drifted INTEGER NOT NULL,"
            " report TEXT NOT NULL)"
        )
        self._db.commit()

    def add(self, report: dict, source: Optional[str] = None) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO reports (checked_at, source, drifted, report) VALUES (?, ?, ?, ?)",
                (report["checked_at"], source, int(report["drifted"]), json.dumps(report)),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def recent(self, limit: int = 50) -> List[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, source, report FROM reports ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row_id, source, report in reversed(rows):
            item = json.loads(report)
            item["id"], item["source"] = row_id, source
            out.append(item)
        return out

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM reports")
            self._db.commit()
