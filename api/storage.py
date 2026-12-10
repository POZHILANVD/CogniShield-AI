"""Persistence adapters for attack events, cache entries, and graph records."""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Dict, Iterator, List, Optional

from core.config import DB_DIR

SQLITE_PATH = os.path.join(DB_DIR, "attacks.db")
ATTACKS_TABLE_SQLITE = """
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
ATTACKS_TABLE_POSTGRES = """
CREATE TABLE IF NOT EXISTS attacks (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    attack_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    src_ip TEXT,
    dst_ip TEXT,
    port INTEGER,
    recon_error DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    fl_round INTEGER DEFAULT 0,
    alerted BOOLEAN DEFAULT FALSE
)
"""
ATTACKS_COLUMNS = (
    "timestamp, attack_type, severity, src_ip, dst_ip, port, "
    "recon_error, confidence, fl_round, alerted"
)


class CogniShieldStorage:
    """Use explicitly configured services; otherwise use local SQLite and memory."""

    def __init__(self) -> None:
        self.postgres_url = os.getenv("POSTGRES_URL", "").strip()
        self.redis_url = os.getenv("REDIS_URL", "").strip()
        self.neo4j_uri = os.getenv("NEO4J_URI", "").strip()
        self.neo4j_user = os.getenv("NEO4J_USER", "").strip()
        self.neo4j_password = os.getenv("NEO4J_PASSWORD", "")
        self._pg_pool = None
        self.redis_client = None
        self.neo4j_driver = None
        self._memory_cache: Dict[str, tuple[float, str]] = {}
        self._cache_lock = RLock()

        try:
            self._initialize_relational_backend()
            self._initialize_cache_backend()
            self._initialize_graph_backend()
        except Exception:
            self.close()
            raise

    def _initialize_relational_backend(self) -> None:
        if not self.postgres_url:
            with self._connection() as connection:
                cursor = connection.cursor()
                try:
                    cursor.execute(ATTACKS_TABLE_SQLITE)
                finally:
                    cursor.close()
            return

        try:
            from psycopg2.pool import ThreadedConnectionPool
        except ImportError as exc:
            raise RuntimeError(
                "POSTGRES_URL is configured, but psycopg2-binary is not installed."
            ) from exc

        try:
            self._pg_pool = ThreadedConnectionPool(
                minconn=1,
                maxconn=10,
                dsn=self.postgres_url,
            )
            with self._connection() as connection:
                cursor = connection.cursor()
                try:
                    cursor.execute(ATTACKS_TABLE_POSTGRES)
                finally:
                    cursor.close()
        except Exception as exc:
            if self._pg_pool is not None:
                self._pg_pool.closeall()
                self._pg_pool = None
            raise RuntimeError(
                "PostgreSQL was configured but could not be initialized."
            ) from exc

    def _initialize_cache_backend(self) -> None:
        if not self.redis_url:
            return

        try:
            import redis
        except ImportError as exc:
            raise RuntimeError(
                "REDIS_URL is configured, but the redis package is not installed."
            ) from exc

        try:
            self.redis_client = redis.Redis.from_url(
                self.redis_url,
                socket_connect_timeout=2,
                socket_timeout=2,
                health_check_interval=30,
            )
            self.redis_client.ping()
        except Exception as exc:
            self.redis_client = None
            raise RuntimeError("Redis was configured but is unavailable.") from exc

    def _initialize_graph_backend(self) -> None:
        if not self.neo4j_uri:
            return
        if not self.neo4j_user or not self.neo4j_password:
            raise RuntimeError(
                "NEO4J_URI requires both NEO4J_USER and NEO4J_PASSWORD."
            )

        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError(
                "NEO4J_URI is configured, but the neo4j package is not installed."
            ) from exc

        try:
            self.neo4j_driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=3,
            )
            self.neo4j_driver.verify_connectivity()
        except Exception as exc:
            if self.neo4j_driver is not None:
                self.neo4j_driver.close()
                self.neo4j_driver = None
            raise RuntimeError("Neo4j was configured but is unavailable.") from exc

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._pg_pool is not None:
            connection = self._pg_pool.getconn()
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                self._pg_pool.putconn(connection)
            return

        connection = sqlite3.connect(SQLITE_PATH, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @property
    def _placeholder(self) -> str:
        return "%s" if self._pg_pool is not None else "?"

    def status(self) -> Dict[str, str]:
        return {
            "relational_db": (
                "PostgreSQL (connected)"
                if self._pg_pool is not None
                else "SQLite (local fallback)"
            ),
            "cache_store": (
                "Redis (connected)"
                if self.redis_client is not None
                else "In-memory TTL cache (local fallback)"
            ),
            "graph_db": (
                "Neo4j (connected)"
                if self.neo4j_driver is not None
                else "Not configured (inference graph is in-memory)"
            ),
        }

    def cache_set(self, key: str, value: Any, ttl_seconds: int = 120) -> None:
        if ttl_seconds < 1:
            raise ValueError("Cache TTL must be at least one second.")
        payload = json.dumps(value)
        if self.redis_client is not None:
            if not self.redis_client.setex(key, ttl_seconds, payload):
                raise RuntimeError("Redis did not confirm the cache write.")
            return
        with self._cache_lock:
            self._memory_cache[key] = (time.time() + ttl_seconds, payload)

    def cache_get(self, key: str) -> Optional[Any]:
        if self.redis_client is not None:
            raw = self.redis_client.get(key)
            return json.loads(raw) if raw is not None else None
        with self._cache_lock:
            item = self._memory_cache.get(key)
            if item is None:
                return None
            expires_at, payload = item
            if time.time() >= expires_at:
                self._memory_cache.pop(key, None)
                return None
        return json.loads(payload)

    def log_attack(
        self,
        attack_type: str,
        severity: str,
        src_ip: Optional[str] = None,
        dst_ip: Optional[str] = None,
        port: Optional[int] = None,
        recon_error: float = 0.0,
        confidence: float = 0.0,
        fl_round: int = 0,
    ) -> None:
        timestamp = datetime.now(timezone.utc)
        values = (
            timestamp if self._pg_pool is not None else timestamp.isoformat(),
            attack_type,
            severity,
            src_ip,
            dst_ip,
            port,
            recon_error,
            confidence,
            fl_round,
        )
        placeholders = ", ".join([self._placeholder] * len(values))
        query = (
            f"INSERT INTO attacks ({ATTACKS_COLUMNS}) "
            f"VALUES ({placeholders}, {('FALSE' if self._pg_pool is not None else '0')})"
        )
        with self._connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(query, values)
            finally:
                cursor.close()

        if self.neo4j_driver is not None and src_ip and dst_ip:
            self._write_attack_graph(
                timestamp=timestamp.isoformat(),
                attack_type=attack_type,
                severity=severity,
                src_ip=src_ip,
                dst_ip=dst_ip,
                port=port,
                confidence=confidence,
            )

    def _write_attack_graph(
        self,
        *,
        timestamp: str,
        attack_type: str,
        severity: str,
        src_ip: str,
        dst_ip: str,
        port: int,
        confidence: float,
    ) -> None:
        query = """
        MERGE (source:Endpoint {address: $src_ip})
        MERGE (target:Endpoint {address: $dst_ip})
        CREATE (source)-[:OBSERVED_ATTACK {
            timestamp: $timestamp,
            attack_type: $attack_type,
            severity: $severity,
            port: $port,
            confidence: $confidence
        }]->(target)
        """
        with self.neo4j_driver.session() as session:
            session.execute_write(
                lambda transaction: transaction.run(
                    query,
                    timestamp=timestamp,
                    attack_type=attack_type,
                    severity=severity,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    port=port,
                    confidence=confidence,
                ).consume()
            )

    def get_recent_attacks(self, limit: int = 30) -> List[Dict[str, Any]]:
        if not 1 <= limit <= 1000:
            raise ValueError("Attack query limit must be between 1 and 1000.")
        with self._connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"SELECT * FROM attacks ORDER BY id DESC LIMIT {self._placeholder}",
                    (limit,),
                )
                rows = cursor.fetchall()
                if self._pg_pool is not None:
                    columns = [description[0] for description in cursor.description]
                    return [dict(zip(columns, row)) for row in rows]
                return [dict(row) for row in rows]
            finally:
                cursor.close()

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT COUNT(*) FROM attacks")
                total = cursor.fetchone()[0]
                cursor.execute(
                    "SELECT severity, COUNT(*) FROM attacks GROUP BY severity"
                )
                rows = cursor.fetchall()
            finally:
                cursor.close()
        return {
            "total_logged_attacks": int(total),
            "severity_breakdown": {row[0]: int(row[1]) for row in rows},
        }

    def close(self) -> None:
        if self._pg_pool is not None:
            self._pg_pool.closeall()
            self._pg_pool = None
        if self.redis_client is not None:
            self.redis_client.close()
            self.redis_client = None
        if self.neo4j_driver is not None:
            self.neo4j_driver.close()
            self.neo4j_driver = None
