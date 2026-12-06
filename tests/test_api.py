"""End-to-end REST API integration tests using FastAPI TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestRESTAPI:
    def test_health_and_dashboard_html(self, client: TestClient) -> None:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "healthy"
        assert body["database_connected"] is True
        assert body["policy_rules_loaded"] >= 8

        root = client.get("/")
        assert root.status_code == 200
        assert "VoiceGuard AI" in root.text

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200

    def test_single_conversation_lifecycle_and_report(self, client: TestClient) -> None:
        payload = {
            "idempotency_key": "api-test-001",
            "agent_id": "voice-lending-test",
            "domain": "lending",
            "is_simulated": True,
            "turns": [
                {
                    "speaker": "agent",
                    "text": "Hello, automated AI assistant on a recorded line. Your loan is 100% guaranteed approval.",
                },
                {
                    "speaker": "customer",
                    "text": "Great, my email is tester@example.com and phone +91-9876543210.",
                },
            ],
        }
        create_resp = client.post("/api/v1/conversations", json=payload)
        assert create_resp.status_code == 201
        created = create_resp.json()
        conv_id = created["conversation_id"]
        assert created["is_duplicate"] is False
        assert created["has_critical_violation"] is True
        assert created["risk_category"] == "CRITICAL"

        # Replay returns 200 and same conversation_id
        dup_resp = client.post("/api/v1/conversations", json=payload)
        assert dup_resp.status_code == 200
        assert dup_resp.json()["is_duplicate"] is True
        assert dup_resp.json()["conversation_id"] == conv_id

        # Get single summary
        get_resp = client.get(f"/api/v1/conversations/{conv_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["conversation_id"] == conv_id

        # Get detailed audit report
        report_resp = client.get(f"/api/v1/conversations/{conv_id}/report")
        assert report_resp.status_code == 200
        report = report_resp.json()
        assert len(report["pii_detections"]) == 2
        assert "tester@example.com" not in str(report["sanitized_turns"])
        assert report["invariant_verification"]["all_passed"] is True
        assert len(report["audit_history"]) >= 4

        # List conversations & violations with pagination and filtering
        list_resp = client.get("/api/v1/conversations?page=1&page_size=5&risk_category=CRITICAL")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1

        viol_resp = client.get("/api/v1/violations?severity=CRITICAL")
        assert viol_resp.status_code == 200
        assert viol_resp.json()["total"] >= 1

        # Dashboard summary reflects real DB counts
        dash_resp = client.get("/api/v1/dashboard/summary")
        assert dash_resp.status_code == 200
        dash = dash_resp.json()
        assert dash["total_calls_processed"] == 1
        assert dash["critical_incidents"] == 1
        assert dash["pii_exposure_incidents"]["total"] == 2

    def test_not_found_returns_structured_404(self, client: TestClient) -> None:
        resp = client.get("/api/v1/conversations/does-not-exist/report")
        assert resp.status_code == 404
        assert resp.json()["error_code"] == "NOT_FOUND"
