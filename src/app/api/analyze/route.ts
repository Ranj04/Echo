import { analyzeShot, coachFlaw } from "@/lib/core";
import {
  applyCaptureScorePolicy,
  type CaptureSource,
} from "@/lib/analysis/scorePolicy";
import {
  analyzeBaseballPitch,
  coachBaseballPitch,
} from "@/lib/analysis/baseball";
import {
  analyzeFootballThrow,
  coachFootballThrow,
} from "@/lib/analysis/football";
import {
  ShotCaptureSchema,
  type AnalysisResult,
  type CoachingResult,
  type Flaw,
  type ShotCapture,
} from "@/lib/contracts";
import { poseClipOnGpu } from "@/lib/flash/client";
import { checkRateLimit } from "@/lib/db/supabase-admin";
import { clientIpFromHeaders } from "@/lib/http/client-ip";
import { parseSport, type SportId } from "@/lib/sports";
import {
  captureError,
  log,
  recordTiming,
  requestIdFrom,
  withRequestContext,
} from "@/lib/obs";

export const runtime = "nodejs";

// Upload limits — reject invalid/oversized clips with a clean 4xx rather than
// silently degrading or forwarding junk to the GPU worker.
const MAX_CLIP_BYTES = 10_000_000; // 10 MB
const CLIP_TYPE_PREFIX = "video/";

function assertNeverSport(sport: never): never {
  throw new Error(`Unsupported sport: ${String(sport)}`);
}

async function analyzeCaptureForSport(
  sport: SportId,
  capture: ShotCapture,
): Promise<AnalysisResult> {
  switch (sport) {
    case "basketball":
      return analyzeShot(capture);
    case "baseball":
      return analyzeBaseballPitch(capture);
    case "football":
      return analyzeFootballThrow(capture);
    default:
      return assertNeverSport(sport);
  }
}

async function coachFlawForSport(
  sport: SportId,
  flaw: Flaw,
): Promise<CoachingResult> {
  switch (sport) {
    case "basketball":
      return coachFlaw(flaw);
    case "baseball":
      return coachBaseballPitch(flaw);
    case "football":
      return coachFootballThrow(flaw);
    default:
      return assertNeverSport(sport);
  }
}

export async function POST(request: Request) {
  // Phase 4 (observability): every response carries x-request-id, and every log
  // line inside handle() carries the same ID — a failed run is traceable from the
  // browser's network tab to the server logs to the Flash worker logs.
  const requestId = requestIdFrom(request);
  const startedAt = Date.now();

  const response = await withRequestContext(requestId, "/api/analyze", () =>
    handle(request, requestId),
  );

  recordTiming("/api/analyze", Date.now() - startedAt, response.ok);
  response.headers.set("x-request-id", requestId);
  return response;
}

async function handle(request: Request, requestId: string): Promise<Response> {
  const startedAt = Date.now();
  const clientIp = clientIpFromHeaders(request.headers);
  // Per-IP first, so a client that is already over its own limit can't keep
  // draining the shared global bucket and lock everyone else out.
  const clientAllowed = await checkRateLimit(`analyze:ip:${clientIp}`, 10, 60);
  const globalAllowed =
    clientAllowed && (await checkRateLimit("analyze:global", 120, 60));
  if (!clientAllowed || !globalAllowed) {
    log("warn", "analyze.rate_limited", {
      clientIp,
      bucket: clientAllowed ? "global" : "client",
    });
    return Response.json(
      { error: "Too many analysis requests. Try again shortly.", requestId },
      { status: 429, headers: { "Retry-After": "60" } },
    );
  }

  let parsedRequest: {
    fallbackCapture: ShotCapture;
    clip: FormDataEntryValue | null;
    sport: SportId;
    source: CaptureSource;
  };
  try {
    const form = await request.formData();
    const fallbackCapture = ShotCaptureSchema.parse(
      JSON.parse(String(form.get("capture") ?? "")),
    );
    const clip = form.get("clip");
    const sport = parseSport(String(form.get("sport") ?? ""));
    // Treat an omitted/unknown source conservatively. The current browser always
    // sends this field, while older camera captures should never bypass the cap.
    const source: CaptureSource =
      form.get("source") === "upload" ? "upload" : "camera";

    parsedRequest = { fallbackCapture, clip, sport, source };
  } catch (caught) {
    captureError("analyze.invalid_request", caught, {
      durationMs: Date.now() - startedAt,
    });
    return Response.json(
      { error: "Invalid analysis request.", requestId },
      { status: 400 },
    );
  }

  const { fallbackCapture, clip, sport, source } = parsedRequest;
  try {
    if (clip instanceof Blob && clip.size > 0) {
      if (clip.size > MAX_CLIP_BYTES) {
        log("warn", "analyze.rejected", { reason: "clip_too_large", bytes: clip.size });
        return Response.json(
          { error: "Clip exceeds the 10 MB limit.", requestId },
          { status: 413 },
        );
      }
      if (clip.type && !clip.type.startsWith(CLIP_TYPE_PREFIX)) {
        log("warn", "analyze.rejected", { reason: "bad_clip_type", clipType: clip.type });
        return Response.json(
          { error: "Unsupported clip type.", requestId },
          { status: 415 },
        );
      }
    }

    let capture = fallbackCapture;
    let compute: "flash-gpu" | "browser-fallback" = "browser-fallback";
    let gpuMs: number | undefined;
    let modelLoadMs: number | undefined;
    let warning: string | undefined;

    if (clip instanceof Blob && clip.size > 0) {
      try {
        const gpu = await poseClipOnGpu(clip, fallbackCapture);
        capture = gpu.capture;
        gpuMs = gpu.gpuMs;
        modelLoadMs = gpu.modelLoadMs;
        compute = "flash-gpu";
      } catch (caught) {
        warning = "GPU pose unavailable; browser capture used.";
        // Degraded, not failed — the browser keypoints still produce a result,
        // but the GPU miss must be visible, not silent.
        captureError("analyze.gpu_pose_failed", caught, { clipBytes: clip.size });
      }
    } else {
      warning = "No recorded clip was available for GPU pose";
    }

    const rawAnalysis = await analyzeCaptureForSport(sport, capture);
    const analysis =
      sport === "basketball"
        ? applyCaptureScorePolicy(rawAnalysis, source)
        : rawAnalysis;
    const coaching = await coachFlawForSport(sport, analysis.topFlaw);

    log("info", "analyze.done", {
      durationMs: Date.now() - startedAt,
      compute,
      gpuMs,
      modelLoadMs,
      source,
      topFlaw: analysis.topFlaw?.id,
      sport,
      degraded: Boolean(warning),
    });

    return Response.json({
      analysis,
      coaching,
      compute,
      gpuMs,
      modelLoadMs,
      warning,
      requestId,
    });
  } catch (caught) {
    captureError("analyze.failed", caught, { durationMs: Date.now() - startedAt });
    return Response.json(
      { error: "Could not analyze clip.", requestId },
      { status: 500 },
    );
  }
}
