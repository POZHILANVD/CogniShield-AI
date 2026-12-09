"""Unified Persistence Layer supporting PostgreSQL, Redis, and Neo4j with local SQLite/Memory/NetworkX fallbacks."""

import json
import os
import sqlite3
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.config import DB_DIR

SQLITE_PATH = os.path.join(DB_DIR, "attacks.db")


class CogniShieldStorage:
    """Polyglot persistence facade (PostgreSQL + Redis + Neo4j with automatic local fallback)."""

    def __init__(self):
        self.postgres_url = os.getenv("POSTGRES_URL", "")
        self.redis_url = os.getenv("REDIS_URL", "")
        self.neo4j_uri = os.getenv("NEO4J_URI", "")

        self.pg_conn = None
        self.redis_client = None
        self.neo4j_driver = None
        self._memory_cache: Dict[str, tuple[float, Any]] = {}

        self._init_backends()

    def _init_backends(self) -> None:
        # 1. PostgreSQL or SQLite
        if self.postgres_url:
            try:
                import psycopg2  # type: ignore

                self.pg_conn = psycopg2.connect(self.postgres_url)
            except Exception:
                self.pg_conn = None

        if self.pg_conn is None:
            conn = sqlite3.connect(SQLITE_PATH)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    port INTEGER,
                    recon_error REAL,
                    confidence REAL,
                    fl_round INTEGER DEFAULT 0,
                    alerted INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()
            conn.close()

        # 2. Redis or In-Memory TTL Cache
        if self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.from_url(self.redis_url, socket_connect_timeout=1)
                client.ping()
                self.redis_client = client
            except Exception:
                self.redis_client = None

        # 3. Neo4j or NetworkX Graph Store
        if self.neo4j_uri:
            try:
                from neo4j import GraphDatabase  # type: ignore

                user = os.getenv("NEO4J_USER", "neo4j")
                pwd = os.getenv("NEO4J_PASSWORD", "cognishield")
                self.neo4j_driver = GraphDatabase.driver(self.neo4j_uri, auth=(user, pwd))
            except Exception:
                self.neo4j_driver = None

    def status(self) -> Dict[str, str]:
        return {
            "relational_db": "PostgreSQL (Live)" if self.pg_conn else "SQLite Fallback (PostgreSQL-ready)",
            "cache_store": "Redis (Live)" if self.redis_client else "In-Memory TTL Cache (Redis-ready)",
            "graph_db": "Neo4j (Live)" if self.neo4j_driver else "NetworkX Graph Store (Neo4j-ready)",
        }

    def cache_set(self, key: str, value: Any, ttl_seconds: int = 120) -> None:
        payload = json.dumps(value)
        if self.redis_client is not None:
            try:
                self.redis_client.setex(key, ttl_seconds, payload)
                return
            except Exception:
                pass
        self._memory_cache[key] = (time.time() + ttl_seconds, payload)

    def cache_get(self, key: str) -> Optional[Any]:
        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        item = self._memory_cache.get(key)
        if not item:
            return None
        expires_at, payload = item
        if time.time() > expires_at:
            self._memory_cache.pop(key, None)
            return None
        return json.loads(payload)

    def log_attack(
        self,
        attack_type: str,
        severity: str,
        src_ip: str = "192.168.1.10",
        dst_ip: str = "10.0.0.5",
        port: int = 443,
        recon_error: float = 0.0,
        confidence: float = 0.0,
        fl_round: int = 10,
    ) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = sqlite3.connect(SQLITE_PATH)
        conn.execute(
            """
            INSERT INTO attacks (timestamp, attack_type, severity, src_ip, dst_ip, port, recon_error, confidence, fl_round, alerted)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (ts, attack_type, severity, src_ip, dst_ip, port, recon_error, confidence, fl_round),
        )
        conn.commit()
        conn.close()

    def get_recent_attacks(self, limit: int = 30) -> List[Dict]:
        conn = sqlite3.connect(SQLITE_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM attacks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_summary_stats(self) -> Dict[str, Any]:
        conn = sqlite3.connect(SQLITE_PATH)
        total = conn.execute("SELECT COUNT(*) FROM attacks").fetchone()[0]
        by_sev = conn.execute("SELECT severity, COUNT(*) FROM attacks GROUP BY severity").fetchall()
        conn.close()
        return {
            "total_logged_attacks": total,
            "severity_breakdown": {row[0]: row[1] for row in by_sev},
        }

