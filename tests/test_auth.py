import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.auth import (
    LoginRateLimiter,
    create_session_token,
    verify_session_token,
)
from api.rest_api import app, login_rate_limiter


AUTH_ENV = {
    "COGNISHIELD_AUTH_USERNAME": "researcher",
    "COGNISHIELD_AUTH_PASSWORD": "safe-test-password-2026",
    "COGNISHIELD_AUTH_SECRET": "a" * 64,
    "COGNISHIELD_SESSION_TTL_SECONDS": "3600",
    "COGNISHIELD_COOKIE_SECURE": "false",
}


class SessionTokenTests(unittest.TestCase):
    def test_signed_token_expires_and_rejects_tampering(self):
        secret = b"s" * 32
        token = create_session_token("researcher", secret, 60, now=1000)

        self.assertEqual(verify_session_token(token, secret, now=1010), "researcher")
        self.assertIsNone(verify_session_token(token, secret, now=1060))
        self.assertIsNone(verify_session_token(token + "x", secret, now=1010))
        self.assertIsNone(verify_session_token("malformed", secret, now=1010))

    def test_login_rate_limit_expires_old_failures(self):
        limiter = LoginRateLimiter(maximum_attempts=2, window_seconds=10)

        limiter.record_failure("127.0.0.1", now=1)
        limiter.record_failure("127.0.0.1", now=2)
        self.assertTrue(limiter.is_limited("127.0.0.1", now=3))
        self.assertFalse(limiter.is_limited("127.0.0.1", now=12))


class ApiAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, AUTH_ENV)
        self.environment.start()
        login_rate_limiter.reset("testclient")
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.environment.stop()

    def test_protected_routes_require_login_and_cookie_is_http_only(self):
        self.assertEqual(self.client.get("/api/overview").status_code, 401)

        login = self.client.post(
            "/api/auth/login",
            json={
                "username": AUTH_ENV["COGNISHIELD_AUTH_USERNAME"],
                "password": AUTH_ENV["COGNISHIELD_AUTH_PASSWORD"],
            },
        )
        self.assertEqual(login.status_code, 200)
        self.assertTrue(login.json()["authenticated"])
        self.assertTrue(login.cookies["cognishield_session"])
        self.assertIn("httponly", login.headers["set-cookie"].lower())
        self.assertIn("samesite=strict", login.headers["set-cookie"].lower())
        self.assertEqual(self.client.get("/api/auth/session").status_code, 200)
        self.assertEqual(self.client.get("/api/overview").status_code, 200)

    def test_bad_credentials_are_rate_limited(self):
        for _ in range(5):
            response = self.client.post(
                "/api/auth/login",
                json={"username": "researcher", "password": "incorrect-password"},
            )
            self.assertEqual(response.status_code, 401)
        limited = self.client.post(
            "/api/auth/login",
            json={"username": "researcher", "password": "incorrect-password"},
        )
        self.assertEqual(limited.status_code, 429)

    def test_logout_clears_session_and_untrusted_origin_is_rejected(self):
        self.client.post(
            "/api/auth/login",
            json={
                "username": AUTH_ENV["COGNISHIELD_AUTH_USERNAME"],
                "password": AUTH_ENV["COGNISHIELD_AUTH_PASSWORD"],
            },
        )
        denied = self.client.get(
            "/api/overview", headers={"Origin": "https://not-allowed.example"}
        )
        self.assertEqual(denied.status_code, 403)

        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/api/auth/session").status_code, 401)

    def test_missing_auth_configuration_fails_closed(self):
        with patch.dict(
            os.environ,
            {
                "COGNISHIELD_AUTH_USERNAME": "",
                "COGNISHIELD_AUTH_PASSWORD": "",
                "COGNISHIELD_AUTH_SECRET": "",
            },
        ):
            response = self.client.get("/api/overview")
        self.assertEqual(response.status_code, 503)

    def test_authorized_telemetry_ingest_validates_and_streams_one_flow(self):
        with patch("api.rest_api.ids_pretrained", True), patch(
            "api.rest_api.preprocessing_ready", True
        ), patch(
            "api.rest_api._scale_dataframe", return_value=[[0.0] * 78]
        ), patch(
            "api.rest_api._evaluate_batch",
            return_value=[
                {
                    "predicted_attack": "DDoS",
                    "severity_tier": "HIGH",
                    "iforest_anomaly_score": 0.75,
                    "confidence": 92.0,
                    "sample_id": 1,
                    "feature_attributions": [],
                }
            ],
        ), patch("api.rest_api.storage.log_attack") as log_attack:
            login = self.client.post(
                "/api/auth/login",
                json={
                    "username": AUTH_ENV["COGNISHIELD_AUTH_USERNAME"],
                    "password": AUTH_ENV["COGNISHIELD_AUTH_PASSWORD"],
                },
            )
            self.assertEqual(login.status_code, 200)

            bad_schema = self.client.post(
                "/api/telemetry/flows",
                json={"sensor_id": "sensor-a", "features": [0.0]},
            )
            self.assertEqual(bad_schema.status_code, 422)

            response = self.client.post(
                "/api/telemetry/flows",
                json={"sensor_id": "sensor-a", "features": [0.0] * 78},
            )
        self.assertEqual(response.status_code, 200)
        event = response.json()["event"]
        self.assertEqual(event["telemetry_mode"], "authorized_flow_ingest")
        self.assertEqual(event["sensor_id"], "sensor-a")
        self.assertEqual(event["predicted_attack"], "DDoS")
        log_attack.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)