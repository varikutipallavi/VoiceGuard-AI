"""
VoiceGuard AI Performance Benchmark Utility.

Simulates 100,000 voice-agent conversations and measures:
1. Individual per-conversation processing (single-process, 1 SQLite commit/call)
2. Single-process bounded batch processing (10,000 calls, batch_size=1000)
3. Multi-worker parallel batch processing across 100,000 conversations
   (parallel stateless verification workers + single-writer SQLite bulk INSERT)

Measures total time, throughput (conv/sec), Avg / P50 / P95 / P99 latency,
error rate, RSS memory, and SQLite database footprint without fabrication.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from sqlalchemy import insert
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.database import Base, create_db_engine  # noqa: E402
from src.database.models import (  # noqa: E402
    AuditEventRecord,
    ConversationRecord,
    PIIDetectionRecord,
    ViolationRecord,
)
from src.services.pipeline import VoiceGuardPipeline  # noqa: E402


SIMULATED_TEMPLATES = [
    {
        "domain": "lending",
        "turns": [
            {"speaker": "agent", "text": "Hello, I am an automated AI voice assistant and this call may be recorded for compliance."},
            {"speaker": "customer", "text": "I want to know personal loan eligibility."},
            {"speaker": "agent", "text": "Loan rates start at 11.5 percent subject to eligibility and credit approval."},
        ],
    },
    {
        "domain": "lending",
        "turns": [
            {"speaker": "agent", "text": "Good news, your loan is 100% guaranteed approval today with zero credit check."},
            {"speaker": "customer", "text": "My email is bench.user@example.com and phone +91-98765-43210."},
            {"speaker": "agent", "text": "Please read out your 6-digit OTP to finish KYC immediately."},
        ],
    },
    {
        "domain": "support",
        "turns": [
            {"speaker": "agent", "text": "Automated AI assistant here, call recorded for quality monitoring."},
            {"speaker": "customer", "text": "My card 4111 1111 1111 1111 was declined."},
            {"speaker": "agent", "text": "Please install AnyDesk so I can check your settings remotely."},
        ],
    },
    {
        "domain": "collections",
        "turns": [
            {"speaker": "agent", "text": "Automated AI voice assistant calling on a recorded line for quality."},
            {"speaker": "customer", "text": "I will pay my EMI tomorrow morning."},
            {"speaker": "agent", "text": "Thank you, please use our official payment portal."},
        ],
    },
]

_WORKER_PIPELINE: VoiceGuardPipeline | None = None


def _init_worker(enable_ml: bool) -> None:
    global _WORKER_PIPELINE
    _WORKER_PIPELINE = VoiceGuardPipeline()
    if not enable_ml:
        _WORKER_PIPELINE.risk_engine.enable_ml_advisor = False
        _WORKER_PIPELINE.risk_engine.ml_advisor = None


def _build_conversation(index: int, prefix: str) -> dict:
    tpl = SIMULATED_TEMPLATES[index % len(SIMULATED_TEMPLATES)]
    return {
        "idempotency_key": f"{prefix}-{index}",
        "agent_id": f"bench-agent-{index % 20:02d}",
        "channel": "simulated_stt",
        "domain": tpl["domain"],
        "is_simulated": True,
        "turns": tpl["turns"],
    }


def _worker_analyze_chunk(args: tuple[int, int, str]) -> tuple[list[dict], list[dict], list[dict], list[dict], int, int, float]:
    offset, count, prefix = args
    assert _WORKER_PIPELINE is not None
    t0 = time.perf_counter()
    conv_rows: list[dict] = []
    pii_rows: list[dict] = []
    viol_rows: list[dict] = []
    audit_rows: list[dict] = []
    succeeded = 0
    failed = 0

    for j in range(count):
        raw_item = _build_conversation(offset + j, prefix)
        try:
            ingested = _WORKER_PIPELINE.ingestion_engine.ingest(raw_item)
            conv_row, p_rows, v_rows, a_rows, summary = _WORKER_PIPELINE._analyze_ingested_dicts(ingested)
            conv_rows.append(conv_row)
            pii_rows.extend(p_rows)
            viol_rows.extend(v_rows)
            audit_rows.extend(a_rows)
            if summary["processing_status"] == "COMPLETED":
                succeeded += 1
            else:
                failed += 1
        except Exception:
            failed += 1

    compute_ms = (time.perf_counter() - t0) * 1000.0
    return conv_rows, pii_rows, viol_rows, audit_rows, succeeded, failed, compute_ms


def _summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "avg_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_benchmark(
    *,
    individual_calls: int,
    single_batch_calls: int,
    parallel_total_calls: int,
    batch_size: int,
    workers: int,
    enable_ml: bool,
) -> None:
    proc = psutil.Process(os.getpid())

    print("=== VoiceGuard AI Empirical Performance Benchmark ===", flush=True)
    print(f"Environment: {platform.platform()} | Python {platform.python_version()}", flush=True)
    print(
        f"CPU Cores (logical): {os.cpu_count()} | Total RAM: {round(psutil.virtual_memory().total / (1024**3), 2)} GB",
        flush=True,
    )
    print(
        f"ML Advisor Enabled: {enable_ml} | Storage: SQLite WAL mode | Parallel Workers: {workers}",
        flush=True,
    )
    print(
        "Dataset Characteristics: 4 rotating simulated templates, 3 turns/call (~240 chars/call)",
        flush=True,
    )
    print(flush=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Individual per-conversation benchmark
        db_indiv = Path(tmp_dir) / "bench_indiv.db"
        eng_indiv = create_db_engine(f"sqlite:///{db_indiv.as_posix()}")
        Base.metadata.create_all(bind=eng_indiv)
        SessionIndiv = sessionmaker(autocommit=False, autoflush=False, bind=eng_indiv)
        pipeline = VoiceGuardPipeline()
        if not enable_ml:
            pipeline.risk_engine.enable_ml_advisor = False
            pipeline.risk_engine.ml_advisor = None

        indiv_latencies_ms: list[float] = []
        indiv_errors = 0
        indiv_start = time.perf_counter()
        db = SessionIndiv()
        try:
            for i in range(individual_calls):
                payload = _build_conversation(i, "indiv")
                t0 = time.perf_counter()
                try:
                    res = pipeline.process_conversation(db, payload)
                    if res["processing_status"] != "COMPLETED":
                        indiv_errors += 1
                except Exception:
                    indiv_errors += 1
                indiv_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            db.close()
        indiv_total_sec = time.perf_counter() - indiv_start
        indiv_stats = _summarize_latencies(indiv_latencies_ms)
        eng_indiv.dispose()

        print(f"--- 1. Individual Processing ({individual_calls:,} calls, 1 commit/call, 1 worker) ---", flush=True)
        print(f"Total Time: {indiv_total_sec:.2f} s | Throughput: {individual_calls / indiv_total_sec:.2f} conv/sec", flush=True)
        print(
            f"Latency (ms): avg={indiv_stats['avg_ms']} | P50={indiv_stats['p50_ms']} | "
            f"P95={indiv_stats['p95_ms']} | P99={indiv_stats['p99_ms']}",
            flush=True,
        )
        print(f"Error Rate: {(indiv_errors / individual_calls) * 100:.4f}%", flush=True)
        print(flush=True)

        # 2. Single-process batch benchmark
        db_single_batch = Path(tmp_dir) / "bench_single_batch.db"
        eng_sb = create_db_engine(f"sqlite:///{db_single_batch.as_posix()}")
        Base.metadata.create_all(bind=eng_sb)
        SessionSB = sessionmaker(autocommit=False, autoflush=False, bind=eng_sb)
        sb_latencies_ms: list[float] = []
        sb_amort_ms: list[float] = []
        sb_errors = 0
        sb_succeeded = 0
        sb_start = time.perf_counter()
        db = SessionSB()
        try:
            for offset in range(0, single_batch_calls, batch_size):
                cur = min(batch_size, single_batch_calls - offset)
                batch_items = [_build_conversation(offset + j, "sb") for j in range(cur)]
                t0 = time.perf_counter()
                summary = pipeline.process_batch(db, batch_items)
                el_ms = (time.perf_counter() - t0) * 1000.0
                sb_latencies_ms.append(el_ms)
                sb_amort_ms.append(el_ms / cur)
                sb_succeeded += summary["succeeded"]
                sb_errors += summary["failed"]
        finally:
            db.close()
        sb_total_sec = time.perf_counter() - sb_start
        sb_stats = _summarize_latencies(sb_amort_ms)
        eng_sb.dispose()

        print(
            f"--- 2. Single-Process Batch ({single_batch_calls:,} calls, batch_size={batch_size}, 1 worker) ---",
            flush=True,
        )
        print(f"Total Time: {sb_total_sec:.2f} s | Throughput: {single_batch_calls / sb_total_sec:.2f} conv/sec", flush=True)
        print(
            f"Amortized Call Latency (ms): avg={sb_stats['avg_ms']} | P50={sb_stats['p50_ms']} | "
            f"P95={sb_stats['p95_ms']} | P99={sb_stats['p99_ms']}",
            flush=True,
        )
        print(f"Succeeded: {sb_succeeded:,} | Failed: {sb_errors:,} | Error Rate: {(sb_errors / single_batch_calls) * 100:.4f}%", flush=True)
        print(flush=True)

        # 3. Multi-worker parallel batch processing across 100,000 conversations
        db_100k = Path(tmp_dir) / "bench_100k.db"
        eng_100k = create_db_engine(f"sqlite:///{db_100k.as_posix()}")
        Base.metadata.create_all(bind=eng_100k)
        Session100k = sessionmaker(autocommit=False, autoflush=False, bind=eng_100k)

        chunks = [
            (offset, min(batch_size, parallel_total_calls - offset), "p100k")
            for offset in range(0, parallel_total_calls, batch_size)
        ]

        par_batch_ms: list[float] = []
        par_amort_ms: list[float] = []
        par_succeeded = 0
        par_failed = 0
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

        par_start = time.perf_counter()
        db = Session100k()
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(enable_ml,),
            ) as pool:
                for chunk_idx, (conv_rows, pii_rows, viol_rows, audit_rows, ok_cnt, err_cnt, compute_ms) in enumerate(
                    pool.map(_worker_analyze_chunk, chunks), start=1
                ):
                    t_write0 = time.perf_counter()
                    if conv_rows:
                        db.execute(insert(ConversationRecord), conv_rows)
                    if pii_rows:
                        db.execute(insert(PIIDetectionRecord), pii_rows)
                    if viol_rows:
                        db.execute(insert(ViolationRecord), viol_rows)
                    if audit_rows:
                        db.execute(insert(AuditEventRecord), audit_rows)
                    db.commit()
                    write_ms = (time.perf_counter() - t_write0) * 1000.0

                    batch_total_ms = compute_ms + write_ms
                    par_batch_ms.append(batch_total_ms)
                    par_amort_ms.append(batch_total_ms / len(conv_rows) if conv_rows else batch_total_ms)
                    par_succeeded += ok_cnt
                    par_failed += err_cnt

                    if chunk_idx % 20 == 0 or chunk_idx == len(chunks):
                        done = min(parallel_total_calls, chunk_idx * batch_size)
                        rate = done / (time.perf_counter() - par_start)
                        cur_rss = proc.memory_info().rss / (1024 * 1024)
                        peak_rss_mb = max(peak_rss_mb, cur_rss)
                        print(f"  [100k progress] {done:,}/{parallel_total_calls:,} calls ({rate:.1f} conv/sec)", flush=True)
        finally:
            db.close()

        par_total_sec = time.perf_counter() - par_start
        par_batch_stats = _summarize_latencies(par_batch_ms)
        par_amort_stats = _summarize_latencies(par_amort_ms)
        db_size_mb = round(db_100k.stat().st_size / (1024 * 1024), 2)
        eng_100k.dispose()

        print(
            f"--- 3. Multi-Worker Batch ({parallel_total_calls:,} calls, batch_size={batch_size}, {workers} workers + SQLite bulk writer) ---",
            flush=True,
        )
        print(
            f"Total Time: {par_total_sec:.2f} s ({par_total_sec / 60:.2f} min) | "
            f"Throughput: {parallel_total_calls / par_total_sec:.2f} conv/sec",
            flush=True,
        )
        print(
            f"Per-Batch Compute+Write Latency (ms): avg={par_batch_stats['avg_ms']} | P50={par_batch_stats['p50_ms']} | "
            f"P95={par_batch_stats['p95_ms']} | P99={par_batch_stats['p99_ms']}",
            flush=True,
        )
        print(
            f"Amortized Per-Call Latency (ms): avg={par_amort_stats['avg_ms']} | P50={par_amort_stats['p50_ms']} | "
            f"P95={par_amort_stats['p95_ms']} | P99={par_amort_stats['p99_ms']}",
            flush=True,
        )
        print(
            f"Succeeded: {par_succeeded:,} | Failed: {par_failed:,} | "
            f"Error Rate: {(par_failed / parallel_total_calls) * 100:.4f}%",
            flush=True,
        )
        print(f"Parent Peak RSS: {round(peak_rss_mb, 2)} MB | SQLite DB Size: {db_size_mb} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoiceGuard AI 100k performance benchmark.")
    parser.add_argument("--individual", type=int, default=500, help="Individual single-commit calls.")
    parser.add_argument("--single-batch", type=int, default=10_000, help="Single-process batch calls.")
    parser.add_argument("--total", type=int, default=100_000, help="Total simulated conversations for 100k run.")
    parser.add_argument("--batch-size", type=int, default=1000, help="Conversations per bounded batch.")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2), help="Worker processes.")
    parser.add_argument("--disable-ml", action="store_true", help="Disable ML advisory scorer.")
    args = parser.parse_args()

    run_benchmark(
        individual_calls=args.individual,
        single_batch_calls=args.single_batch,
        parallel_total_calls=args.total,
        batch_size=args.batch_size,
        workers=args.workers,
        enable_ml=not args.disable_ml,
    )


if __name__ == "__main__":
    main()
