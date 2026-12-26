"""Phase 1c durable jobs, Batch API lifecycle, and verify-hook tests."""

from __future__ import annotations

import base64
import http.server
import json
import threading
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import api, batch, catalog, cli, credentials, jobs, policy, usage
from fari.adapters.http_transport import PersistentHttpsClient
from fari.batch import BatchPollResult, BatchSegmentResult, GeminiBatchAdapter

TEST_DATE = date(2026, 12, 18)


def _paid_gemini_cfg(monkeypatch, *, batch_retention: str = "allow", keep: str = "everything", max_cost: float = 0.5) -> dict[str, Any]:
    monkeypatch.setenv("GEMINI_API_KEY", "batch-paid-key")
    cfg = api.default_config()
    cfg["speech"]["route"] = "gemini:gemini-3.8-flash-lite-tts"
    cfg["speech"]["play"] = False
    cfg["prep"]["chunk_chars"] = 80
    cfg["routing"]["zdr"] = False
    cfg["routing"]["batch_retention"] = batch_retention
    cfg["routing"]["max_cost_usd"] = max_cost
    cfg["library"]["keep"] = keep
    cfg["keys"] = {
        "gemini": {
            "tier": "paid",
            "key_fingerprint": credentials.fingerprint("batch-paid-key"),
        }
    }
    return cfg


class FakeBatchAdapter:
    def __init__(self) -> None:
        self.submitted: list[list[str]] = []
        self.poll_plan: list[BatchPollResult] = []
        self.cancelled: list[str] = []
        self._counter = 0

    def submit(self, job: jobs.JobRecord, segments: list[jobs.JobSegment]) -> str:
        self._counter += 1
        self.submitted.append([s.id for s in segments])
        return f"batches/fake-{self._counter}"

    def poll(self, job: jobs.JobRecord) -> BatchPollResult:
        if not self.poll_plan:
            return BatchPollResult(state="running")
        return self.poll_plan.pop(0)

    def cancel(self, job: jobs.JobRecord) -> None:
        self.cancelled.append(job.provider_batch_id)


def test_batch_refuses_ephemeral_and_missing_batch_consent_and_free_tier(monkeypatch):
    fake = FakeBatchAdapter()

    # 1. keep != everything refused
    cfg_eph = _paid_gemini_cfg(monkeypatch, keep="nothing")
    with pytest.raises(policy.PolicyError, match="library.keep"):
        batch.submit_job("Hello batch.", cfg_eph, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert fake.submitted == []

    # 2. Missing --allow-batch-retention refused
    cfg_no_consent = _paid_gemini_cfg(monkeypatch, batch_retention="forbid")
    with pytest.raises(policy.PolicyError, match="--allow-batch-retention"):
        batch.submit_job("Hello batch.", cfg_no_consent, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert fake.submitted == []

    # 3. Free tier (training allowed) refused even with --allow-batch-retention
    cfg_free = _paid_gemini_cfg(monkeypatch, batch_retention="allow")
    cfg_free["keys"] = {"gemini": {"tier": "free"}}
    with pytest.raises(policy.PolicyError, match="no-training"):
        batch.submit_job("Hello batch.", cfg_free, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert fake.submitted == []


def test_batch_full_lifecycle_partial_fail_resume_verify_and_settlement(monkeypatch):
    cfg = _paid_gemini_cfg(monkeypatch)
    fake = FakeBatchAdapter()
    text = (
        "Paragraph one has plenty of words to satisfy audio length plausibility checks.\n\n"
        "Paragraph two also has plenty of words for the second batch segment."
    )

    # Submit creates durable job.json + index entry and reserves ceiling upfront.
    job = batch.submit_job(text, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert job.status == "submitted"
    assert len(job.segments) == 2
    assert fake.submitted == [["seg-0001", "seg-0002"]]
    assert job.reserved_ceiling_usd > job.estimated_usd > 0
    assert len(jobs.list_indexed_jobs()) == 1

    # Poll 1: still running.
    fake.poll_plan.append(BatchPollResult(state="running"))
    polled = batch.fetch_job(job.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert polled.status == "submitted"

    # Poll 2: seg-0001 succeeds (~4s audio), seg-0002 fails plausibility (0.05s audio).
    good_pcm = b"\x00\x03" * (24000 * 4)
    tiny_pcm = b"\x01\x00" * 1200
    fake.poll_plan.append(
        BatchPollResult(
            state="succeeded",
            results=(
                BatchSegmentResult("seg-0001", job.segments[0].render_key, pcm=good_pcm, actual_usd=0.0011),
                BatchSegmentResult("seg-0002", job.segments[1].render_key, pcm=tiny_pcm, actual_usd=0.0002),
            ),
        )
    )
    partial = batch.fetch_job(job.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert partial.status == "partial"
    assert partial.segments[0].state == "complete"
    assert partial.segments[1].state == "failed"
    assert "suspiciously short" in partial.segments[1].error

    # Resume resubmits ONLY failed seg-0002!
    resumed = batch.resume_job(job.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert resumed.status == "submitted"
    assert fake.submitted == [["seg-0001", "seg-0002"], ["seg-0002"]]
    assert resumed.segments[0].state == "complete"
    assert resumed.segments[1].state == "submitted"

    # Register a custom verify hook to prove the stage runs cleanly.
    hook_calls: list[str] = []
    jobs.register_verify_hook(
        "test-asr",
        lambda j, d: (hook_calls.append(j.job_id), {"hook": "test-asr", "passed": True})[1],
    )
    resumed.verify_hook = "test-asr"
    jobs.save_job(resumed)

    # Fetch 3: seg-0002 now succeeds -> assembles audio.wav, timeline.jsonl, speech.txt, runs verify hook, settles receipt!
    fake.poll_plan.append(
        BatchPollResult(
            state="succeeded",
            results=(
                BatchSegmentResult("seg-0002", job.segments[1].render_key, pcm=good_pcm, actual_usd=0.0013),
            ),
        )
    )
    done = batch.fetch_job(job.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert done.status == "verified"
    assert all(s.state == "verified" for s in done.segments)
    assert hook_calls == [job.job_id]
    run_dir = Path(done.run_path)
    assert (run_dir / "audio.opus").exists() or (run_dir / "audio.wav").exists()
    first, second = [json.loads(row) for row in (run_dir / "timeline.jsonl").read_text().splitlines()]
    assert second["start_sample"] - first["end_sample"] == 14400
    assert second["end_sample"] == 206400
    assert (run_dir / "speech.txt").exists()
    assert done.settled_usd == pytest.approx(0.0024, abs=1e-6)

    receipts = usage.read_all()
    assert len(receipts) == 1
    assert receipts[0]["actual_usd"] == pytest.approx(0.0024, abs=1e-6)
    assert receipts[0]["outcome"] == "complete"


def test_batch_render_key_mismatch_expire_cancel_and_explicit_realtime_fallback(monkeypatch):
    cfg = _paid_gemini_cfg(monkeypatch)
    fake = FakeBatchAdapter()
    text = (
        "First segment for mismatch and realtime fallback testing in batch mode.\n\n"
        "Second segment for mismatch and realtime fallback testing in batch mode."
    )
    job = batch.submit_job(text, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)

    # Expired batch marks pending/submitted segments expired and settles $0 receipt.
    fake.poll_plan.append(BatchPollResult(state="expired", error="TTL exceeded"))
    expired = batch.fetch_job(job.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert expired.status == "expired"
    assert all(s.state == "expired" for s in expired.segments)

    # Explicit --realtime-fallback reroutes expired segments to realtime adapter and assembles.
    class FakeRealtimeAdapter:
        last_cost_usd = 0.002

        @contextmanager
        def frames(self, req, cancel=None):
            yield iter([b"\x01\x00" * (24000 * 4)])

    resumed_rt = batch.resume_job(
        job.job_id,
        cfg,
        realtime_fallback=True,
        today=TEST_DATE,
        realtime_resolver=lambda *a, **k: FakeRealtimeAdapter(),
    )
    assert resumed_rt.status == "verified"
    assert resumed_rt.settled_usd == pytest.approx(0.004, abs=1e-6)

    # Separate job: test render_key mismatch rejection and cancel().
    job2 = batch.submit_job("Render key mismatch verification segment text here.", cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    fake.poll_plan.append(
        BatchPollResult(
            state="succeeded",
            results=(BatchSegmentResult("seg-0001", "wrong-render-key", pcm=b"\x01\x00" * 48000),),
        )
    )
    bad = batch.fetch_job(job2.job_id, cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    assert bad.status == "failed"
    assert "render_key mismatch" in bad.segments[0].error

    job3 = batch.submit_job("Cancel this active batch job cleanly.", cfg, today=TEST_DATE, adapter_factory=lambda *a: fake)
    cancelled = batch.cancel_job(job3.job_id, cfg, adapter_factory=lambda *a: fake)
    assert cancelled.status == "cancelled"
    assert cancelled.provider_batch_id in fake.cancelled


def test_gemini_batch_adapter_http_roundtrip_and_cli_parsing(tmp_path):
    pcm = b"\x02\x00" * 48000
    seen_paths: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            seen_paths.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path.endswith(":batchGenerateContent"):
                reqs = body["batch"]["inputConfig"]["requests"]["requests"]
                self.server.meta = reqs[0]["metadata"]
                payload = json.dumps({"name": "batches/test-99"}).encode("utf-8")
            else:
                payload = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            seen_paths.append(self.path)
            resp = {
                "state": "JOB_STATE_SUCCEEDED",
                "response": {
                    "inlinedResponses": {
                        "inlinedResponses": [
                            {
                                "metadata": self.server.meta,
                                "response": {
                                    "candidates": [
                                        {
                                            "content": {
                                                "parts": [
                                                    {"inlineData": {"mimeType": "audio/L16", "data": base64.b64encode(pcm).decode("ascii")}}
                                                ]
                                            }
                                        }
                                    ],
                                    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 50},
                                },
                            }
                        ]
                    }
                },
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
        local_spec = catalog.RouteSpec(**{**spec.__dict__, "base_url": f"http://127.0.0.1:{server.server_port}"})
        cred = credentials.ResolvedCredential("gemini", "test-key", "env:GEMINI_API_KEY", credentials.fingerprint("test-key"), "paid")
        adapter = GeminiBatchAdapter(local_spec, cred, client=PersistentHttpsClient(local_spec.base_url))
        seg = jobs.JobSegment(id="seg-0001", render_key="rk-1", text="Hello batch HTTP roundtrip.")
        job = jobs.JobRecord(job_id="j1", run_path=str(tmp_path), route=spec.route, model=spec.model, voice="Kore", style="", sample_rate=24000, segments=[seg])
        batch_id = adapter.submit(job, [seg])
        assert batch_id == "batches/test-99"
        job.provider_batch_id = batch_id
        polled = adapter.poll(job)
        assert polled.state == "succeeded"
        assert polled.results[0].pcm == pcm
        assert polled.results[0].render_key == "rk-1"
        adapter.cancel(job)
        assert any(p.endswith(":cancel") for p in seen_paths)
    finally:
        server.shutdown()
        server.server_close()

    # Verify CLI parses all batch subcommands cleanly.
    cfg = api.default_config()
    p = cli.build_parser(tmp_path / "config.toml", cfg)
    assert p.parse_args(["batch", "submit", "--allow-batch-retention", "--route", "gemini:gemini-3.8-flash-lite-tts", "hello"]).batch_action == "submit"
    assert p.parse_args(["batch", "status"]).batch_action == "status"
    assert p.parse_args(["batch", "fetch", "latest"]).batch_action == "fetch"
    assert p.parse_args(["batch", "resume", "--realtime-fallback", "latest"]).realtime_fallback is True
    assert p.parse_args(["batch", "cancel", "latest"]).batch_action == "cancel"
