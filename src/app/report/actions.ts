"use server";

// Enriches a fan-out report with cited coaching drills. Runs server-side because
// coachFlaw reads API keys and calls the Flash RAG endpoint (server-only), with a
// curated fallback so drills + sources render even before the endpoint is live.
import { coachFlaw } from "@/lib/core";
import type { Flaw } from "@/lib/contracts";
import { CoachingResultSchema } from "@/lib/contracts";
import { curatedFor } from "@/lib/coach/curated";
import { templateSummary } from "@/lib/coach/nebius";
import { hasFlashRank, rankClipsOnFlash } from "@/lib/flash/client";
import { checkRateLimit } from "@/lib/db/supabase-admin";
import { captureError, log, withRequestContext } from "@/lib/obs";
import { randomUUID } from "node:crypto";
import { headers } from "next/headers";
import type { CoachedRep, CoachedReport, RankReport } from "@/lib/sample-report";
import { clientIpFromHeaders } from "@/lib/http/client-ip";
import {
  BuildReportOptionsSchema,
  RankReportSchema,
} from "@/lib/report/rank-report";

const FLAW_LABELS: Record<string, string> = {
  elbow_flare: "Elbow flaring out at release",
  shallow_dip: "Shallow leg dip — not enough bend",
  wrist_snap: "Wrist snap timing off",
  guide_hand: "Guide hand interfering at release",
  low_release: "Release point too low",
};

function flawFromLabel(flawLabel: string): Flaw {
  return {
    id: flawLabel,
    label: FLAW_LABELS[flawLabel] ?? flawLabel.replace(/_/g, " "),
    severity: "high",
    metric: flawLabel,
    observed: 0,
    reference: 0,
    direction: "too_high",
  };
}

function curatedCoaching(flawLabel: string): CoachedRep["coaching"] {
  const flaw = flawFromLabel(flawLabel);
  const curated = curatedFor(flaw);
  return CoachingResultSchema.parse({
    flawId: flaw.id,
    summary: templateSummary(flaw, curated.drill),
    drill: curated.drill,
    references: curated.references,
  });
}

async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return Promise.race([
    promise,
    new Promise<T>((_, reject) =>
      setTimeout(() => reject(new Error("COACHING_TIMEOUT")), ms),
    ),
  ]);
}

/** Per rep with a real flaw, fetch its cited drill (worst reps drive the report). */
export async function buildReport(
  report: RankReport,
  options?: { liveCoaching?: boolean },
): Promise<CoachedReport> {
  // Reject reports over 10 reps instead of silently producing a partial report.
  const validatedReport = RankReportSchema.parse(report);
  const { liveCoaching } = BuildReportOptionsSchema.parse(options ?? {});
  let useLiveCoaching = liveCoaching;

  if (liveCoaching) {
    const clientIp = clientIpFromHeaders(await headers());
    useLiveCoaching = await checkRateLimit(
      `report:live-coaching:${clientIp}`,
      5,
      60,
    );
    if (!useLiveCoaching) {
      log("warn", "report.coaching_rate_limited", { clientIp });
    }
  }

  const reps: CoachedRep[] = await Promise.all(
    validatedReport.reps.map(async (rep): Promise<CoachedRep> => {
      if (rep.flaw_label === "none" || rep.flaw_label === "error") {
        return { ...rep };
      }

      if (!useLiveCoaching) {
        try {
          return { ...rep, coaching: curatedCoaching(rep.flaw_label) };
        } catch {
          return { ...rep };
        }
      }

      try {
        const coaching = await withTimeout(
          coachFlaw(flawFromLabel(rep.flaw_label)),
          12_000,
        );
        return { ...rep, coaching };
      } catch (caught) {
        // Curated fallback keeps the report rendering; the miss stays visible.
        log("warn", "report.coaching_fallback", {
          repId: rep.rep_id,
          flawLabel: rep.flaw_label,
          reason: caught instanceof Error ? caught.message : String(caught),
        });
        return { ...rep, coaching: curatedCoaching(rep.flaw_label) };
      }
    }),
  );
  // Pass `timeline` through unchanged so B's fan-out replay (Phase 4) has the
  // real per-clip timing; coaching enrichment only touches `reps`.
  return {
    reps,
    worst: validatedReport.worst,
    cost: validatedReport.cost,
    timeline: validatedReport.timeline,
  };
}

/**
 * Live fan-out from A's Flash orchestrator. Honest by construction: one rep per
 * DISTINCT clip. `BATCH_CLIP_URLS` is a comma-separated list of different shots;
 * `BATCH_CLIP_URL`/`CLIP_URL` is a single clip (a batch of one). We no longer
 * fabricate N reps by scoring the same clip N times — a real ranking needs real,
 * different clips.
 */
export async function fetchFanoutReportAction(): Promise<RankReport | null> {
  // Server actions have no route handler to mint the ID — do it here so the
  // fan-out's Flash calls and failures all share one traceable request ID.
  return withRequestContext(randomUUID(), "action:fetchFanoutReport", async () => {
    if (!hasFlashRank()) return null;

    const urls = (
      process.env.BATCH_CLIP_URLS ??
      process.env.BATCH_CLIP_URL ??
      process.env.CLIP_URL ??
      ""
    )
      .split(",")
      .map((u) => u.trim())
      .filter(Boolean)
      .slice(0, 10);
    if (urls.length === 0) return null;

    // Coarse safety cap on the expensive Flash fan-out — this action fires on every
    // /report load, so a reload loop could hammer the GPU endpoint. Fail graceful
    // (fall back to the sample report) rather than throw when the cap trips.
    if (!(await checkRateLimit("fanout:global", 60, 60))) {
      log("warn", "report.fanout_rate_limited", { clips: urls.length });
      return null;
    }

    const clips = urls.map((clip_url, i) => ({
      clip_url,
      rep_id: `r${i + 1}`,
      stride: 4,
      nonce: `batch-${i}-${Date.now()}`,
    }));

    try {
      return await rankClipsOnFlash(clips);
    } catch (caught) {
      // Null falls back to the sample report; the real failure stays traceable.
      captureError("report.fanout_failed", caught, { clips: clips.length });
      return null;
    }
  });
}
