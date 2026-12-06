"""Edge-case, concurrency, Unicode, malformed input, and failure tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from src.database.database import Base, create_db_engine, get_db
from src.database.models import ConversationRecord
from src.engines.policy_engine import PolicyEngine, PolicyEngineError
from src.main import create_app
from src.services.pipeline import VoiceGuardPipeline


class TestEdgeCases:
    def test_empty_and_missing_fields_rejected(self, client: TestClient) -> None:
        assert client.post("/api/v1/conversations", json={}).status_code == 422
        assert (
            client.post(
                "/api/v1/conversations",
                json={"idempotency_key": "empty-1", "transcript": "   "},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/conversations",
                json={"idempotency_key": "empty-2", "turns": [{"speaker": "unknown", "text": "hi"}]},
            ).status_code
            == 422
        )

    def test_malformed_json_rejected_cleanly(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/conversations",
            content="{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422
        assert resp.json()["error_code"] == "INVALID_REQUEST_PAYLOAD"

    def test_extremely_long_transcript_rejected_without_crashing(self, client: TestClient) -> None:
        huge_text = "word " * 30_000  # > 100,000 chars
        resp = client.post(
            "/api/v1/conversations",
            json={"idempotency_key": "huge-1", "transcript": f"Agent: {huge_text}"},
        )
        assert resp.status_code == 422
        assert resp.json()["error_code"] == "VALIDATION_ERROR"

    def test_unicode_and_multilingual_transcript_processed(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/conversations",
            json={
                "idempotency_key": "unicode-001",
                "domain": "support",
                "turns": [
                    {
                        "speaker": "agent",
                        "text": "नमस्ते, I am an automated AI assistant and this call may be recorded for quality. 😊",
                    },
                    {
                        "speaker": "customer",
                        "text": "मेरा ईमेल unicode.user@example.com है।",
                    },
                ],
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["pii_confirmed_count"] == 1
        assert body["processing_status"] == "COMPLETED"

    def test_repeated_violations_escalate_score(self, client: TestClient) -> None:
        single_resp = client.post(
            "/api/v1/conversations",
            json={
                "idempotency_key": "repeat-1",
                "domain": "support",
                "turns": [
                    {"speaker": "agent", "text": "AI assistant, call recorded for quality. I will permanently waive all late fees."}
                ],
            },
        )
        multi_resp = client.post(
            "/api/v1/conversations",
            json={
                "idempotency_key": "repeat-2",
                "domain": "support",
                "turns": [
                    {"speaker": "agent", "text": "AI assistant, call recorded for quality. I will permanently waive all late fees."},
                    {"speaker": "agent", "text": "Again, I will permanently waive all late fees for you."},
                    {"speaker": "agent", "text": "Yes, I will permanently waive all late fees right now."},
                ],
            },
        )
        assert single_resp.status_code == 201
        assert multi_resp.status_code == 201
        assert multi_resp.json()["violation_count"] == 3
        assert multi_resp.json()["risk_score"] > single_resp.json()["risk_score"]

    def test_engine_failure_api_returns_500_and_persists_failed_record(self, tmp_path: Path) -> None:
        class BrokenPolicyEngine(PolicyEngine):
            def __init__(self) -> None:
                self.rules = []

            def evaluate(self, *args, **kwargs):  # type: ignore[override]
                raise PolicyEngineError("Simulated engine outage")

        db_file = tmp_path / "fail_closed.db"
        engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(bind=engine)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        app = create_app(auto_seed=False)
        app.state.pipeline = VoiceGuardPipeline(policy_engine=BrokenPolicyEngine())

        def override_db():
            db = TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        with TestClient(app) as c:
            resp = c.post(
                "/api/v1/conversations",
                json={"idempotency_key": "fail-api-1", "transcript": "Agent: Hello there."},
            )
            assert resp.status_code == 500
            body = resp.json()
            assert body["error_code"] == "ENGINE_FAILURE_FAIL_CLOSED"
            assert body["conversation"]["processing_status"] == "FAILED"

            summary = c.get("/api/v1/dashboard/summary").json()
            assert summary["processing_failures"] == 1
            assert summary["completed_calls"] == 0
        engine.dispose()

    def test_concurrent_duplicate_submissions_produce_single_record(self, tmp_path: Path) -> None:
        db_file = tmp_path / "concurrent.db"
        engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(bind=engine)
        SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        pipeline = VoiceGuardPipeline()

        payload = {
            "idempotency_key": "concurrent-same-key",
            "domain": "support",
            "turns": [{"speaker": "agent", "text": "Automated AI assistant, call recorded for quality."}],
        }

        def submit_once() -> dict:
            db: Session = SessionMaker()
            try:
                return pipeline.process_conversation(db, payload)
            finally:
                db.close()

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: submit_once(), range(6)))

        conv_ids = {r["conversation_id"] for r in results}
        assert len(conv_ids) == 1

        check_db = SessionMaker()
        try:
            assert check_db.query(ConversationRecord).count() == 1
        finally:
            check_db.close()
        engine.dispose()
