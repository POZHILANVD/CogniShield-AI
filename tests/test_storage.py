"""Persistence backend tests for local and configured-service behavior."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api.storage import CogniShieldStorage


class TestCogniShieldStorage(unittest.TestCase):
    def test_sqlite_and_memory_cache_fallbacks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "attacks.db"
            env = {
                "POSTGRES_URL": "",
                "REDIS_URL": "",
                "NEO4J_URI": "",
                "NEO4J_USER": "",
                "NEO4J_PASSWORD": "",
            }
            with patch.dict(os.environ, env), patch(
                "api.storage.SQLITE_PATH", str(database_path)
            ):
                storage = CogniShieldStorage()
                storage.log_attack(
                    attack_type="DDoS",
                    severity="CRITICAL",
                    src_ip="192.0.2.10",
                    dst_ip="198.51.100.20",
                    confidence=0.9,
                )
                recent = storage.get_recent_attacks(limit=1)
                self.assertEqual(len(recent), 1)
                self.assertEqual(recent[0]["attack_type"], "DDoS")
                self.assertEqual(recent[0]["src_ip"], "192.0.2.10")
                self.assertEqual(
                    storage.get_summary_stats(),
                    {
                        "total_logged_attacks": 1,
                        "severity_breakdown": {"CRITICAL": 1},
                    },
                )
                self.assertEqual(
                    storage.status()["relational_db"], "SQLite (local fallback)"
                )
                storage.cache_set("test:key", {"healthy": True}, ttl_seconds=1)
                self.assertEqual(storage.cache_get("test:key"), {"healthy": True})
                with self.assertRaises(ValueError):
                    storage.cache_set("invalid:ttl", {}, ttl_seconds=0)

    def test_configured_postgres_failure_does_not_fall_back_to_sqlite(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "should-not-exist.db"
            env = {
                "POSTGRES_URL": "postgresql://unavailable",
                "REDIS_URL": "",
                "NEO4J_URI": "",
            }
            with patch.dict(os.environ, env), patch(
                "api.storage.SQLITE_PATH", str(database_path)
            ), patch(
                "psycopg2.pool.ThreadedConnectionPool",
                side_effect=OSError("database unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "could not be initialized"):
                    CogniShieldStorage()
            self.assertFalse(database_path.exists())

    def test_configured_redis_write_error_is_not_silently_cached(self):
        class FailingRedis:
            def setex(self, key, ttl, payload):
                raise OSError("Redis unavailable")

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(
                os.environ,
                {"POSTGRES_URL": "", "REDIS_URL": "", "NEO4J_URI": ""},
            ), patch("api.storage.SQLITE_PATH", str(Path(temp_dir) / "attacks.db")):
                storage = CogniShieldStorage()
            storage.redis_client = FailingRedis()
            with self.assertRaisesRegex(OSError, "Redis unavailable"):
                storage.cache_set("test:key", {"healthy": True})
            self.assertNotIn("test:key", storage._memory_cache)

    def test_attack_without_endpoints_does_not_invent_ip_addresses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(
                os.environ,
                {"POSTGRES_URL": "", "REDIS_URL": "", "NEO4J_URI": ""},
            ), patch("api.storage.SQLITE_PATH", str(Path(temp_dir) / "attacks.db")):
                storage = CogniShieldStorage()
                storage.log_attack("DDoS", "HIGH")
                row = storage.get_recent_attacks(limit=1)[0]
                self.assertIsNone(row["src_ip"])
                self.assertIsNone(row["dst_ip"])
                self.assertIsNone(row["port"])
                storage.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
