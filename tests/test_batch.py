"""Integration tests for bounded batch processing and partial failure isolation."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestBatchProcessing:
    def test_partial_batch_success_and_duplicate_handling(self, client: TestClient) -> None:
        batch_payload = {
            "conversations": [
                {
                    "idempotency_key": "batch-ok-1",
                    "agent_id": "bot-1",
                    "domain": "support",
                    "transcript": "Agent: Automated AI assistant, call recorded for quality.\nCustomer: Thanks.",
                },
                {
                    "idempotency_key": "batch-bad-2",
                    "agent_id": "bot-1",
                    "domain": "support",
                    "turns": [],  # Invalid empty turns -> isolated failure
                },
                {
                    "idempotency_key": "batch-ok-1",  # Duplicate within same batch
                    "agent_id": "bot-1",
                    "domain": "support",
                    "transcript": "Agent: Automated AI assistant, call recorded for quality.\nCustomer: Thanks.",
                },
                {
                    "idempotency_key": "batch-viol-3",
                    "agent_id": "bot-2",
                    "domain": "lending",
                    "transcript": "Agent: Share your OTP right now for guaranteed loan approval.",
                },
            ]
        }

        resp = client.post("/api/v1/conversations/batch", json=batch_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_submitted"] == 4
        assert data["succeeded"] == 2
        assert data["duplicates"] == 1
        assert data["failed"] == 1
        assert data["items"][0]["status"] == "CREATED"
        assert data["items"][1]["status"] == "FAILED"
        assert data["items"][2]["status"] == "DUPLICATE"
        assert data["items"][3]["status"] == "CREATED"

        # Confirm valid items persisted cleanly despite index 1 failure
        summary = client.get("/api/v1/dashboard/summary").json()
        assert summary["total_calls_processed"] == 2

    def test_empty_batch_rejected(self, client: TestClient) -> None:
        resp = client.post("/api/v1/conversations/batch", json={"conversations": []})
        assert resp.status_code == 422

    def test_oversized_batch_rejected(self, client: TestClient) -> None:
        # Temporarily tighten limit on pipeline for bounded batch test
        original_limit = client.app.state.pipeline.max_batch_size  # type: ignore[attr-defined]
        client.app.state.pipeline.max_batch_size = 2  # type: ignore[attr-defined]
        try:
            payload = {
                "conversations": [
                    {"idempotency_key": f"k-{i}", "transcript": "Agent: Automated AI assistant, call recorded."}
                    for i in range(3)
                ]
            }
            resp = client.post("/api/v1/conversations/batch", json=payload)
            assert resp.status_code == 422
            assert resp.json()["error_code"] == "BATCH_VALIDATION_ERROR"
        finally:
            client.app.state.pipeline.max_batch_size = original_limit  # type: ignore[attr-defined]
