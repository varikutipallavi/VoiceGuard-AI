# VoiceGuard AI — Yubi Engineering Campus Challenge Submission

## 1. Problem Number and Title
**Problem Statement 4 – AI Voice Agent Safety & Invariant Verification**

## 2. Candidate Name
`Varikuti Pallavi`

## 3. Institution and Roll Identifier
`VIT-AP University` | Roll: `23BCE20076`

## 4. GitHub Repository Link
`https://github.com/varikutipallavi/VoiceGuard-AI`

## 5. Target Commit Hash
`8d4796bc6657bf1fdd654a1a2f94a8d106b8d8f8`

## 6. Problem Definition
Autonomous AI voice agents handling 100,000 daily calls across lending, collections, insurance, and support risk unauthorized financial promises, credential solicitation (OTP/PIN/CVV), confidential underwriting leaks, coercive legal threats, omitted disclosures, and PII exposure. Auditing at scale requires deterministic safety enforcement, zero raw PII retention, and mathematically enforced invariants rather than opaque post-hoc guesses.

## 7. Solution Approach with Use Case
**VoiceGuard AI** is a centralized compliance verification and invariant auditing platform. In a lending call use case, transcripts arrive via REST API or bounded batch upload, pass through a Speech-to-Text-extensible `NormalizedTurn` adapter, undergo regex/checksum PII masking before logging or storage, evaluate against externalized JSON rules, receive an explainable `0–100` heuristic risk score, pass 10 explicit runtime invariants, and persist immutable audit trails.

## 8. User Interface Design
The live dashboard (`frontend/index.html`, `style.css`, `app.js`, Chart.js) queries backend APIs directly with zero hardcoded statistics. It provides overview KPIs (calls processed/analyzed, violations, critical incidents, compliance rate, `SIMULATED DATA MODE` indicator), severity/category/trend charts, multi-criteria filters (severity, category, risk level, UTC date), paginated Conversation Explorer, a detailed audit inspector (masked transcript, PII findings, risk breakdown, `INV-01..INV-10` status, audit timeline), and a live transcript submission modal.

## 9. System Architecture and Technical Approach
Implemented in Python 3.13, FastAPI, Pydantic v2, SQLAlchemy 2.x (SQLite WAL), Pandas, NumPy, and Scikit-learn across six independent modules:
1. **Ingestion Engine:** Validates payload bounds, assigns UUID4 `conversation_id`, computes SHA-256 digests, and enforces `idempotency_key` deduplication.
2. **PII Detector:** Applies regex plus Luhn (cards) and Verhoeff (Aadhaar) checksums and PAN/context checks to separate `CONFIRMED` PII from `CANDIDATE_PATTERN`, masking all outputs before storage.
3. **Configurable Policy Engine:** Evaluates externalized rules (`src/rules/policy_rules.json`) covering six violation categories, absence-based disclaimer checks, and Unicode NFKC/spacing/punctuation normalization against evasion.
4. **Risk Scoring Engine:** Calculates a bounded `0–100` explainable heuristic score (severity weights, repeat penalty, category breadth, PII weight, `>=80` critical floor) alongside an optional scikit-learn `TfidfVectorizer + LogisticRegression` advisory indicator that never overrides critical rules or lowers scores. Explicitly documented as non-probabilistic.
5. **Invariant Checker:** Enforces `INV-01..INV-10` prior to commit.
6. **Audit & Batch Engines:** Stores masked audit events, computes Pandas compliance summaries, and processes bounded batches with per-record error isolation, set-based idempotency lookups, and Core bulk inserts.

## 10. Invariants, Concurrency and Edge Conditions
Runtime checks verify all 10 invariants: unique IDs (`INV-01`), zero duplicate audit rows (`INV-02`, `INV-09`), critical escalation (`INV-03`), zero unmasked confirmed PII (`INV-04`), 1:1 violation-audit lineage (`INV-05`), invalid-input isolation (`INV-06`), `[0, 100]` score bounds (`INV-07`), and fail-closed engine error handling (`INV-08`, `INV-10`). Concurrency relies on SQLite WAL (`busy_timeout=5000`) plus `idempotency_key` unique constraints; 6-thread concurrent duplicate tests produced one record.

## 11. Empirical Benchmarks and Performance Metrics
Measured on Windows 10/11 (8 logical cores, 15.86 GB RAM, Python 3.13.7, SQLite WAL, ML Advisor enabled, 3 turns / ~240 chars/call):
- **Individual (500 calls, 1 commit/call):** `6.45 s`, **77.50 conv/sec**, avg `12.891 ms`, P50 `9.22 ms`, P95 `27.318 ms`, P99 `84.109 ms`, `0.0000%` error.
- **Single-Process Batch (5,000 calls, `batch_size=1000`):** `22.97 s`, **217.71 conv/sec**, avg `4.588 ms`, P95 `4.854 ms`, P99 `4.913 ms`, `0.0000%` error.
- **Multi-Worker Batch (100,000 calls, 4 workers + SQLite bulk writer):** `290.91 s` (`4.85 min`), **343.75 conv/sec**, avg `7.662 ms`, P95 `10.721 ms`, P99 `10.796 ms`, `0/100,000` errors, `383.8 MB` peak RSS, `702.64 MB` DB size.
All **66 Pytest tests** pass in `5.58 s`.

## 12. Trade-Off Analysis and Scalability Limits
Deterministic regexes ensure explainability and fail-closed critical safety at the cost of semantic paraphrasing recall, mitigated via the advisory ML scorer. While 100k calls/day (~1.16 calls/sec average) fits well below 343.75 conv/sec, SQLite B-tree index growth slowed writes from ~562 conv/sec (40k rows) to 343.75 conv/sec (100k rows); production scale needs PostgreSQL with partitioned tables. Local Docker CLI was absent on the host, leaving container execution unverified locally.

## 13. AI Assistance Audit Log
- **Tool:** Antigravity AI coding assistant (Google DeepMind) during design, implementation, and testing.
- **Flaw 1 (Evasion Normalization):** Generated `_SPACED_LETTERS_RE` with `\s+` to collapse `o t p`. Adversarial pytest (`"s h a r e   y o u r   p i n"`) exposed greedy merging across triple spaces into `"shareyourpin"`. Fixed by restricting to single spaces (`[a-zA-Z] `).
- **Flaw 2 (PII/UUID Collision):** Generated `AuditService._sanitize_details` scanning all strings plus `_AADHAAR_RE` with `(?<!\d)...(?!\d)`. The 2,000-call benchmark triggered `INV-04`/`INV-05` failures when random UUID4 segments (`4903-4682-9761`) matched phone/Aadhaar regexes. Fixed using `(?<![A-Za-z0-9\-])` boundaries and keeping structural UUID keys unmutated.
