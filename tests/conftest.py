"""Shared pytest fixtures for VoiceGuard AI unit and integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from src.config import BASE_DIR
from src.database.database import Base, create_db_engine, get_db
from src.main import create_app
from src.services.pipeline import VoiceGuardPipeline


@pytest.fixture()
def test_db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Provide an isolated file-backed SQLite database session per test."""
    db_file = tmp_path / "test_voiceguard.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient backed by an isolated SQLite database."""
    db_file = tmp_path / "api_test_voiceguard.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app(auto_seed=False)
    app.state.pipeline = VoiceGuardPipeline()

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    engine.dispose()


@pytest.fixture()
def rules_path() -> Path:
    return BASE_DIR / "src" / "rules" / "policy_rules.json"
