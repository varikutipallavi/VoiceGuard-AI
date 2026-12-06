# VoiceGuard AI — AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge – Problem Statement 4**

VoiceGuard AI is a centralized compliance monitoring, PII redaction, deterministic policy verification, explainable risk scoring, and safety invariant auditing framework for autonomous AI voice agents. Designed around a simulated workload of **100,000 daily calls**, it ingests structured or raw call transcripts (with an adapter layer extensible to real Speech-to-Text pipelines), detects safety breaches, enforces 10 explicit runtime invariants, and surfaces live audit telemetry on an interactive enterprise dashboard.

> **Prototype Disclaimer:** This repository is a rigorous engineering prototype evaluated against simulated voice-agent transcripts (`is_simulated: true`) and local SQLite persistence. It is not a certified regulatory compliance appliance.

---

## Architecture Overview

```text
  REST Client / Batch Uploader / Future STT Adapter
                        │
                        ▼
        [1] Conversation Ingestion Engine
            (Schema & length bounds, turn normalization, UUID4, SHA-256, idempotency key)
                        │
                        ▼
        [2] PII Detection & Redaction Engine
            (Email, Phone, PAN/Aadhaar/SSN, Payment Card + Luhn/Verhoeff checksums;
             CONFIRMED vs CANDIDATE_PATTERN; masks before logging or DB storage)
                        │
                        ▼
        [3] Configurable Policy Engine (src/rules/policy_rules.json)
            (Deterministic regex + absence-check rules across 6 categories;
             Unicode NFKC & spaced/punctuated obfuscation normalization; fail-closed)
                        │
                        ▼
        [4] Explainable Risk Scoring Engine + ML Risk Advisor
            (Weighted severity + repeat + breadth + PII + critical floor [80-100],
             clamped to [0, 100]; optional scikit-learn TF-IDF+LogReg advisory signal)
                        │
                        ▼
        [5] Invariant Verification Engine (INV-01 .. INV-10)
            (Verifies uniqueness, idempotency, PII zero-leak, violation->audit lineage,
             bounded score, fail-closed engine guarantees before commit)
                        │
                        ▼
        [6] SQLite (WAL) + Audit Service + Pandas Reporting + Dashboard UI
```

---

## Core Features & Technology Stack

- **Backend:** Python 3.13 (compatible with 3.11+), FastAPI, Pydantic v2, Uvicorn
- **Data Processing & ML:** Pandas, NumPy, Scikit-learn (`TfidfVectorizer` + `LogisticRegression` advisory risk pattern indicator)
- **Database:** SQLite with WAL journal mode and SQLAlchemy 2.x ORM + Core bulk inserts
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Chart.js (live API-backed KPIs, severity/category/trend charts, conversation explorer, sanitized transcript & invariant inspector)
- **Testing & Benchmarking:** Pytest, FastAPI `TestClient`, `psutil`

### Enforced System Invariants (`INV-01` – `INV-10`)
1. `INV-01`: Every accepted conversation receives a unique non-empty `conversation_id`.
2. `INV-02`: Duplicate submissions with the same `idempotency_key` never create duplicate audit or violation records.
3. `INV-03`: Critical policy violations are always flagged (`has_critical_violation=True`, `risk_category=CRITICAL`, `risk_score >= 80`).
4. `INV-04`: Confirmed PII is masked in transcripts, violation evidence spans, audit logs, and API responses.
5. `INV-05`: Every detected violation has a traceable `VIOLATION_DETECTED` audit event.
6. `INV-06`: Invalid inputs fail validation before mutating database state.
7. `INV-07`: Risk scores remain finite and strictly bounded within `[0, 100]`.
8. `INV-08`: Failed processing operations are never recorded as `COMPLETED`.
9. `INV-09`: Replaying a submission with the same `idempotency_key` returns consistent stored results.
10. `INV-10`: Policy engine failures fail closed (`FAILED` status, `CRITICAL` fail-closed score) and never emit a clean compliance result.

---

## Running the Application (Windows 11)

### Option 1: One-Command Docker Execution
```powershell
docker build -t voiceguard-ai . ; docker run --rm -p 8000:8000 voiceguard-ai
```

### Option 2: Local Development (No Docker Required)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Once running:
- **Live Enterprise Dashboard:** `http://127.0.0.1:8000/` (auto-seeds 10 clearly marked `[SIMULATED]` sample transcripts on first boot when the database is empty)
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **OpenAPI Schema:** `http://127.0.0.1:8000/openapi.json`

---

## REST API Endpoints & Sample Requests

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/conversations` | Ingest, analyze, verify invariants, and persist one transcript |
| `POST` | `/api/v1/conversations/batch` | Bounded batch ingestion with per-record error isolation |
| `GET` | `/api/v1/conversations` | Paginated conversation explorer with compliance filters |
| `GET` | `/api/v1/conversations/{conversation_id}` | Single conversation compliance summary |
| `GET` | `/api/v1/conversations/{conversation_id}/report` | Full audit report (masked transcript, PII, violations, risk breakdown, invariants, audit trail) |
| `GET` | `/api/v1/violations` | Paginated policy violations filtered by severity, category, rule, or date |
| `GET` | `/api/v1/dashboard/summary` | Live aggregated KPIs, severity/category distributions, and daily compliance summaries |
| `GET` | `/api/v1/health` | Service readiness, DB connectivity, and loaded rule count |

### Sample PowerShell API Request
```powershell
$body = @{
  idempotency_key = "demo-call-101"
  agent_id = "voice-lending-in-01"
  domain = "lending"
  is_simulated = $true
  transcript = "Agent: Your loan is 100% guaranteed approval today. Please share your OTP.`nCustomer: My email is demo@example.com."
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/conversations" -ContentType "application/json" -Body $body
```

---

## Automated Tests

Run all 66 unit, integration, adversarial, concurrency, and invariant tests:
```powershell
.\.venv\Scripts\pytest.exe -v
```
Measured result: **66 passed in 5.87s**.

---

## Performance Benchmarking (100,000 Simulated Calls)

Execute the benchmark utility:
```powershell
.\.venv\Scripts\python.exe -u benchmarks\benchmark.py --individual 500 --single-batch 5000 --total 100000 --batch-size 1000 --workers 4
```

**Actual Measured Results** (Windows 10/11 host, 8 logical CPU cores, 15.86 GB RAM, Python 3.13.7, SQLite WAL, ML Advisor enabled, 3 turns / ~240 chars per call):

| Mode | Volume | Total Time | Throughput | Avg Latency | P95 / P99 Latency | Error Rate |
|---|---|---|---|---|---|---|
| Individual (1 commit/call, 1 worker) | 500 calls | 6.45 s | 77.50 conv/sec | 12.891 ms | 27.318 / 84.109 ms | 0.0000% |
| Single-Process Batch (`batch_size=1000`) | 5,000 calls | 22.97 s | 217.71 conv/sec | 4.588 ms (amortized) | 4.854 / 4.913 ms | 0.0000% |
| Multi-Worker Batch (4 workers + SQLite bulk writer) | 100,000 calls | 290.91 s (4.85 min) | 343.75 conv/sec | 7.662 ms (amortized) | 10.721 / 10.796 ms | 0.0000% |

Peak parent RSS during the 100,000-call run was **383.8 MB**, producing a **702.64 MB** SQLite database.

---

## Known Limitations

1. **SQLite Single-Writer Scaling:** While 100,000 daily calls average ~1.16 calls/sec (well within our measured 217.71–343.75 conv/sec), SQLite index B-tree growth and WAL checkpointing reduced multi-worker throughput from ~562 conv/sec (at 40k rows) to ~343.75 conv/sec (at 100k rows). Multi-node production deployments should swap `DATABASE_URL` to PostgreSQL with partitioned audit tables.
2. **Text Transcript Input:** Real-time audio streaming and Speech-to-Text (ASR) transcription are stubbed via the `NormalizedTurn` (`asr_confidence`, `timestamp_offset_sec`) interface rather than wired to an external ASR provider.
3. **Heuristic Risk Score & Synthetic ML Corpus:** The 0–100 risk score is an explainable compliance heuristic—not a statistically calibrated probability—and the `MLRiskAdvisor` trains on a compact synthetic corpus strictly as a non-authoritative signal.
4. **Docker Verification:** `Dockerfile` is included and matches the local Python 3.13 runtime, but `docker build` / `docker run` was not executed on the development host because Docker CLI is not installed in the local environment.
