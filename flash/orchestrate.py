"""Echo at Scale — fan-out orchestrator (Prompt A, Phase 3).

The Runpod showcase: take N clips, dispatch them to the GPU pose endpoint in
parallel with `asyncio.gather` (workers scale 0->N), score each on the CPU, and
return a report ranked worst-first.

`rank()` is transport-agnostic — it fans out over an injected `pose_call`:
  - native_pose_call: the runpod_flash awaitable (for integration / `flash deploy`)
  - http_pose_call_factory: POSTs to a running `flash dev` (used by the verify)

Scoring is local CPU math (flash/scoring.py); the reference metrics are loaded
once here and passed in, so the scorer never needs the reference file on a worker.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import urllib.request

# Make `scoring` importable whether run as a script (cwd=flash/) or imported by
# `flash dev`'s project scan from the repo root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import reference_metrics, score_rep  # noqa: E402

POSE_ROUTE = "/flash/pose_endpoint/runsync"


def _worker_environment() -> dict[str, str]:
    env = {"FLASH_SHARED_SECRET": os.environ.get("FLASH_SHARED_SECRET", "")}
    # Where the deployed /rank sends pose jobs (see pose_url.py). Only forwarded
    # when set in the deploying shell, so an unset name never blanks a worker var.
    for name in ("RUNPOD_POSE_ENDPOINT_URL", "FLASH_BASE", "RUNPOD_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            env[name] = value
    return env


def _post_json(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


async def rank(clips: list[dict], pose_call, reference: dict | None = None) -> dict:
    """N clips -> ranked report {reps:[{rep_id,score,flaw_label}], worst:[rep_id...]}.

    Fan-out is the single `asyncio.gather` below: one in-flight pose job per clip,
    so the GPU endpoint scales 0->N workers. A failed rep scores 0 / "error" so one
    bad clip never sinks the whole batch.

    SHARED CONTRACT — additive VIZ fields (optional; consumers ignore when absent):
      reps[].dimensions : per-axis 0-100 sub-scores {release_angle, arc, knee_bend,
                          follow_through} surfaced from the scorer (100 = matches
                          the reference). Does NOT change `score` or `flaw_label`.
      timeline          : one {rep_id, worker_id, started_at, finished_at} per clip,
                          timestamps in seconds relative to batch start. Intervals
                          overlap (parallel GPU execution); measurement only — the
                          dispatch/parallelism is untouched.
    """
    ref = reference if reference is not None else reference_metrics()

    # Phase 2 (viz): measure the fan-out. Wrap each dispatch to stamp when it
    # starts/finishes relative to batch start — WITHOUT touching the dispatch
    # itself: the single `asyncio.gather` below still schedules every clip
    # concurrently, so the recorded intervals overlap exactly as the real
    # parallel GPU run does. The wrapper re-raises, so failures still surface to
    # gather's return_exceptions path (and the clip still gets a timeline entry).
    batch_t0 = time.time()
    timeline: list = [None] * len(clips)  # filled by index -> stays rep-ordered

    async def _timed(i: int, clip: dict):
        started = time.time() - batch_t0
        out = None
        try:
            out = await pose_call(clip)
            return out
        finally:
            finished = time.time() - batch_t0
            # Prefer a real worker/host id if the endpoint ever returns one;
            # otherwise label the dispatch slot (one worker per clip in the 0->N
            # fan-out, matching the endpoint's workers=(0, N)).
            wid = out.get("worker_id") if isinstance(out, dict) else None
            timeline[i] = {
                "rep_id": clip.get("rep_id"),
                "worker_id": wid or f"w{i + 1}",
                "started_at": round(started, 3),
                "finished_at": round(finished, 3),
            }

    outputs = await asyncio.gather(
        *[_timed(i, c) for i, c in enumerate(clips)], return_exceptions=True
    )

    reps = []
    gpu_ms_total = 0.0          # Phase 5 cost panel: GPU-side compute summed over reps
    cpu_t0 = time.time()        # CPU-side = local scoring time
    for clip, out in zip(clips, outputs):
        if isinstance(out, Exception) or not isinstance(out, dict) or "frames" not in out:
            reps.append({"rep_id": clip.get("rep_id"), "score": 0.0,
                         "flaw_label": "error", "keypoints_uri": clip.get("keypoints_uri")})
            continue
        gpu_ms_total += float(out.get("gpu_ms", 0.0))
        res = score_rep(out, ref)
        rep = {
            "rep_id": clip.get("rep_id"),
            "score": float(res["score"]),
            "flaw_label": res["flaw_label"],
            "keypoints_uri": clip.get("keypoints_uri"),  # optional; B persists/sets it
        }
        if "dimensions" in res:  # additive VIZ field; surfaced for B's radar
            rep["dimensions"] = res["dimensions"]
        reps.append(rep)
    cpu_ms = (time.time() - cpu_t0) * 1000.0

    reps.sort(key=lambda r: r["score"])  # ascending — worst first
    return {
        "reps": reps,
        "worst": [r["rep_id"] for r in reps],
        # Additive VIZ field: measured fan-out timing (seconds from batch start),
        # one entry per clip, in dispatch order. Overlapping intervals = parallel.
        "timeline": timeline,
        # Additive cost panel for B's UI; the {reps, worst} contract is unchanged.
        "cost": {
            "gpu_seconds": round(gpu_ms_total / 1000.0, 2),
            "cpu_seconds": round(cpu_ms / 1000.0, 3),
            "workers": len(clips),
            "reps": len(reps),
        },
    }


# --- Mock RAG (Phase 4): stub B's drill lookup so the pipeline runs alone -----
# B's RAG endpoint consumes flaw_label and returns a cited corrective drill; until
# integration we fake one per flaw so the full pipeline produces coaching offline.
_MOCK_DRILLS = {
    "elbow_flare": "Wall form-shooting for elbow alignment",
    "shallow_dip": "Dip-and-rise for leg-driven power",
    "wrist_snap": "Follow-through hold for wrist snap",
    "guide_hand": "One-hand form shooting (guide hand off)",
    "low_release": "Raise the set point",
}
_DRILL_SOURCE = "https://www.breakthroughbasketball.com/fundamentals/shooting.html"


def mock_drill(flaw_label: str) -> dict | None:
    """Stand-in for B's RAG drill lookup. None when there's nothing to coach."""
    if flaw_label in ("none", "error"):
        return None
    return {
        "flaw_label": flaw_label,
        "title": _MOCK_DRILLS.get(flaw_label, "Form-shooting reset"),
        "source_url": _DRILL_SOURCE,
        "mock": True,  # replaced by B's real RAG endpoint at integration
    }


def attach_drills(report: dict, k: int | None = None) -> dict:
    """Attach a mocked drill to the worst k reps that have a real flaw (k=None: all)."""
    worst_ids = report["worst"][:k] if k else report["worst"]
    by_id = {r["rep_id"]: r for r in report["reps"]}
    for rid in worst_ids:
        rep = by_id.get(rid)
        if rep:
            drill = mock_drill(rep["flaw_label"])
            if drill:
                rep["drill"] = drill
    return report


async def native_pose_call(clip: dict) -> dict:
    """Dispatch one clip to the GPU pose endpoint via runpod_flash (integration path)."""
    from pose_endpoint import pose
    return await pose(clip)


def http_pose_call_factory(base_url: str):
    """Build a pose_call that POSTs to a running `flash dev` server (dev verify)."""
    async def call(clip: dict) -> dict:
        raw = await asyncio.to_thread(
            _post_json, f"{base_url}{POSE_ROUTE}", {"input": {"clip": clip}}
        )
        return raw.get("output", raw)  # unwrap runsync envelope
    return call


async def _verify_timeline() -> None:
    """Offline Phase 2 verify: no GPU, no network. A fake pose_call sleeps, so the
    recorded timeline must show one entry per clip with OVERLAPPING intervals and a
    total wall-time near a single sleep (not the sum) — proving parallel dispatch is
    preserved and the measurement is faithful."""
    sleep_s, n = 0.2, 5

    async def fake_pose(clip: dict) -> dict:
        await asyncio.sleep(sleep_s)          # stand in for one GPU pose job
        return {"frames": [], "rep_id": clip["rep_id"]}

    clips = [{"rep_id": f"r{i + 1}"} for i in range(n)]
    wall_t0 = time.time()
    report = await rank(clips, fake_pose)
    wall = time.time() - wall_t0
    tl = report["timeline"]
    print(json.dumps(tl, indent=2))

    assert len(tl) == n, f"one timeline entry per clip: {len(tl)} != {n}"
    assert all(e is not None for e in tl), "every clip must record a timeline entry"
    starts = [e["started_at"] for e in tl]
    finishes = [e["finished_at"] for e in tl]
    # Latest start precedes earliest finish => all N are in flight simultaneously.
    assert max(starts) < min(finishes), f"intervals must overlap (parallel): {tl}"
    # Wall-time ~ one sleep, not n*sleep => parallelism preserved + matches real run.
    assert wall < sleep_s * 2, f"parallel wall {wall:.3f}s should be ~{sleep_s}s, not {n * sleep_s}s"
    assert max(finishes) <= wall + 0.05, "timeline finish must match real wall-clock"
    assert len({e["worker_id"] for e in tl}) == n, "one worker id per concurrent clip"
    print(f"\nPhase 2 verify: PASS  (wall={wall:.3f}s for {n}×{sleep_s}s clips, "
          f"overlap window={min(finishes) - max(starts):.3f}s)")


# --- Phase 3 CPU @Endpoint: fan-out dispatcher on Flash (EU-RO-1) ------------
try:
    from runpod_flash import CpuInstanceType, DataCenter, Endpoint  # noqa: E402

    orchestrator = Endpoint(
        name="echo-orchestrate",
        cpu=CpuInstanceType.CPU5C_2_4,
        datacenter=DataCenter.EU_RO_1,
        workers=(0, 2),
        max_concurrency=4,
        dependencies=[],
        env=_worker_environment(),
        execution_timeout_ms=600_000,
    )

    @orchestrator.post("/rank")
    async def rank_batch(request: dict) -> dict:
        """Fan-out N clips to the GPU pose endpoint and return the SHARED CONTRACT."""
        import asyncio
        import hmac
        import json
        import os
        import sys
        import time
        import urllib.request

        expected_secret = os.environ.get("FLASH_SHARED_SECRET", "")
        running_on_runpod = bool(
            os.environ.get("RUNPOD_ENDPOINT_ID") or os.environ.get("RUNPOD_POD_ID")
        )
        supplied_secret = str(request.get("auth", ""))
        if (
            (not expected_secret and running_on_runpod)
            or (
                expected_secret
                and not hmac.compare_digest(supplied_secret, expected_secret)
            )
        ):
            return {"error": "UNAUTHORIZED", "status": 401}

        try:
            flash_dir = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            flash_dir = os.getcwd()
        if flash_dir not in sys.path:
            sys.path.insert(0, flash_dir)
        from pose_url import pose_headers, resolve_pose_url  # noqa: WPS433
        from scoring import reference_metrics, score_rep  # noqa: WPS433

        def _post_json(url: str, payload: dict, timeout: int = 600) -> dict:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode(),
                headers=pose_headers(url, os.environ),
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())

        def _http_pose_call_factory(pose_url: str):
            async def call(clip: dict) -> dict:
                raw = await asyncio.to_thread(
                    _post_json, pose_url, {"input": {"clip": clip}}
                )
                return raw.get("output", raw)
            return call

        async def _rank(clips: list[dict], pose_call) -> dict:
            ref = reference_metrics()
            batch_t0 = time.time()
            timeline: list = [None] * len(clips)

            async def _timed(i: int, clip: dict):
                started = time.time() - batch_t0
                out = None
                try:
                    out = await pose_call(clip)
                    return out
                finally:
                    finished = time.time() - batch_t0
                    wid = out.get("worker_id") if isinstance(out, dict) else None
                    timeline[i] = {
                        "rep_id": clip.get("rep_id"),
                        "worker_id": wid or f"w{i + 1}",
                        "started_at": round(started, 3),
                        "finished_at": round(finished, 3),
                    }

            outputs = await asyncio.gather(
                *[_timed(i, c) for i, c in enumerate(clips)], return_exceptions=True
            )

            reps = []
            gpu_ms_total = 0.0
            cpu_t0 = time.time()
            for clip, out in zip(clips, outputs):
                if isinstance(out, Exception) or not isinstance(out, dict) or "frames" not in out:
                    reps.append({
                        "rep_id": clip.get("rep_id"),
                        "score": 0.0,
                        "flaw_label": "error",
                        "keypoints_uri": clip.get("keypoints_uri"),
                    })
                    continue
                gpu_ms_total += float(out.get("gpu_ms", 0.0))
                res = score_rep(out, ref)
                rep = {
                    "rep_id": clip.get("rep_id"),
                    "score": float(res["score"]),
                    "flaw_label": res["flaw_label"],
                    "keypoints_uri": clip.get("keypoints_uri"),
                }
                if "dimensions" in res:
                    rep["dimensions"] = res["dimensions"]
                reps.append(rep)
            cpu_ms = (time.time() - cpu_t0) * 1000.0

            reps.sort(key=lambda r: r["score"])
            return {
                "reps": reps,
                "worst": [r["rep_id"] for r in reps],
                "timeline": timeline,
                "cost": {
                    "gpu_seconds": round(gpu_ms_total / 1000.0, 2),
                    "cpu_seconds": round(cpu_ms / 1000.0, 3),
                    "workers": len(clips),
                    "reps": len(reps),
                },
            }

        clips = request.get("clips") or []
        if not clips:
            raise ValueError("clips array is required")

        pose_url = resolve_pose_url(os.environ)
        if pose_url is None:
            return {"error": "POSE_URL_NOT_CONFIGURED", "status": 500}
        report = await _rank(clips, _http_pose_call_factory(pose_url))

        if request.get("attach_drills", True):
            _MOCK_DRILLS = {
                "elbow_flare": "Wall form-shooting for elbow alignment",
                "shallow_dip": "Dip-and-rise for leg-driven power",
                "wrist_snap": "Follow-through hold for wrist snap",
                "guide_hand": "One-hand form shooting (guide hand off)",
                "low_release": "Raise the set point",
            }
            _DRILL_SOURCE = "https://www.breakthroughbasketball.com/fundamentals/shooting.html"
            by_id = {r["rep_id"]: r for r in report["reps"]}
            for rid in report["worst"]:
                rep = by_id.get(rid)
                if not rep or rep["flaw_label"] in ("none", "error"):
                    continue
                rep["drill"] = {
                    "flaw_label": rep["flaw_label"],
                    "title": _MOCK_DRILLS.get(rep["flaw_label"], "Form-shooting reset"),
                    "source_url": _DRILL_SOURCE,
                    "mock": True,
                }

        return report
except ImportError:
    pass  # local verify without runpod_flash installed


if __name__ == "__main__":
    if os.environ.get("VERIFY_TIMELINE"):
        asyncio.run(_verify_timeline())
        raise SystemExit(0)

    # Dev fan-out: requires a running `flash dev` and a CLIP_URL. Submits N clips
    # in parallel and prints the ranked report.
    base = os.environ.get("FLASH_BASE", "http://localhost:8888")
    clip_url = os.environ["CLIP_URL"]
    n = int(os.environ.get("N", "5"))
    clips = [
        {"clip_url": clip_url, "rep_id": f"r{i + 1}", "stride": 4, "nonce": f"{i}-{os.getpid()}"}
        for i in range(n)
    ]
    report = asyncio.run(rank(clips, http_pose_call_factory(base)))
    attach_drills(report)  # mock B's RAG so the pipeline is coaching-complete alone
    print(json.dumps(report, indent=2))
