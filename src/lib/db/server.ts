"use server";

import { z } from "zod";

import {
  AnalysisResultSchema,
  CoachingResultSchema,
  type AnalysisResult,
  type CoachingResult,
} from "@/lib/contracts";
import type { CoachedReport } from "@/lib/sample-report";
import { getServerSupabase, isSupabaseConfigured } from "@/lib/supabase/server";

import {
  checkRateLimit,
  signedUrlForKey,
  uploadArtifact,
} from "./supabase-admin";

import {
  EchoSessionSchema,
  RunArtifactsSchema,
  type EchoSession,
  type PersistenceMode,
  type RunArtifacts,
} from "./types";

// Server Actions accept at most 8 MB (next.config.ts bodySizeLimit), and the
// form also carries the analysis JSON, so keep the clip comfortably below that.
const MAX_SAVED_CLIP_BYTES = 7_000_000;

const ComputeMetaSchema = z
  .object({
    provider: z.enum(["flash-gpu", "browser-fallback"]),
    gpuMs: z.number().finite().nonnegative().optional(),
    modelLoadMs: z.number().finite().nonnegative().optional(),
  })
  .strict();
type ComputeMeta = z.infer<typeof ComputeMetaSchema>;

/** Uploads clip/keypoints/report to Supabase Storage (service-role). */
async function uploadRunArtifactsServer(
  userId: string,
  analysis: AnalysisResult,
  coaching: CoachingResult,
  clip: Blob | null,
  compute: ComputeMeta,
): Promise<RunArtifacts> {
  const runId = analysis.capture.id.replace(/[^a-zA-Z0-9_-]/g, "-");
  const prefix = `${userId}/${runId}`;
  const report = {
    version: 1,
    compute,
    reps: [
      {
        rep_id: analysis.capture.id,
        score: analysis.score,
        flaw_label: analysis.topFlaw.id,
        keypoints_uri: `${prefix}/keypoints.json`,
      },
    ],
    worst: [analysis.capture.id],
    analysis,
    coaching,
  };

  const upload = (key: string, body: Blob) => uploadArtifact(key, body);

  const keypoints = await upload(
    `${prefix}/keypoints.json`,
    new Blob([JSON.stringify(analysis.capture)], {
      type: "application/json",
    }),
  );
  const reportFile = await upload(
    `${prefix}/report.json`,
    new Blob([JSON.stringify(report)], { type: "application/json" }),
  );

  let clipFile: { url: string; key: string } | undefined;
  if (clip) {
    const extension = clip.type.includes("mp4") ? "mp4" : "webm";
    clipFile = await upload(`${prefix}/clip.${extension}`, clip);
  }

  return {
    report,
    clip_url: clipFile?.url ?? null,
    clip_key: clipFile?.key ?? null,
    keypoints_url: keypoints.url,
    keypoints_key: keypoints.key,
    report_url: reportFile.url,
    report_key: reportFile.key,
  };
}

/**
 * Persists a completed analysis for the signed-in user. Accepts FormData so
 * clip bytes and auth both flow through the server session.
 */
export async function saveCompleteSessionAction(
  formData: FormData,
): Promise<EchoSession> {
  if (!isSupabaseConfigured()) {
    throw new Error("AUTH_REQUIRED");
  }

  const analysis = AnalysisResultSchema.parse(
    JSON.parse(String(formData.get("analysis") ?? "{}")),
  );
  const coaching = CoachingResultSchema.parse(
    JSON.parse(String(formData.get("coaching") ?? "{}")),
  );
  const compute = ComputeMetaSchema.parse(
    JSON.parse(String(formData.get("compute") ?? "{}")),
  );
  const clipEntry = formData.get("clip");
  const clip =
    clipEntry instanceof Blob && clipEntry.size > 0 ? clipEntry : null;
  if (clip && !clip.type.startsWith("video/")) {
    throw new Error("INVALID_CLIP_TYPE");
  }
  if (clip && clip.size > MAX_SAVED_CLIP_BYTES) {
    throw new Error("CLIP_TOO_LARGE");
  }

  const supabase = await getServerSupabase();
  const { data: authData, error: authError } =
    await supabase.auth.getUser();
  if (!authData.user) {
    throw new Error("AUTH_REQUIRED");
  }
  if (authError) {
    throw new Error(authError.message);
  }
  // Check before any storage upload so rejected saves cannot consume storage.
  if (!(await checkRateLimit(`save:${authData.user.id}`, 30, 60))) {
    throw new Error("RATE_LIMITED");
  }

  let artifacts: RunArtifacts | undefined;
  try {
    artifacts = await uploadRunArtifactsServer(
      authData.user.id,
      analysis,
      coaching,
      clip,
      compute,
    );
  } catch {
    // Progress still saves if storage is misconfigured; clip/keypoints are optional.
    artifacts = undefined;
  }

  return insertSession(
    supabase,
    authData.user.id,
    analysis,
    coaching,
    artifacts,
  );
}

/** Artifact keys are `${userId}/${runId}/...`; only sign keys under the
 *  session owner's prefix, so a row can't point the service role at another
 *  user's private objects. */
function ownsArtifactKey(key: string, userId: string): boolean {
  return key.startsWith(`${userId}/`) && !key.split("/").includes("..");
}

async function freshSignedUrl(key: string | null | undefined, userId: string) {
  if (!key || !ownsArtifactKey(key, userId)) return null;
  try {
    return await signedUrlForKey(key);
  } catch {
    return null;
  }
}

async function refreshArtifactUrls(session: EchoSession): Promise<EchoSession> {
  const [clipUrl, keypointsUrl, reportUrl] = await Promise.all([
    session.clip_key
      ? freshSignedUrl(session.clip_key, session.user_id)
      : Promise.resolve(session.clip_url ?? null),
    session.keypoints_key
      ? freshSignedUrl(session.keypoints_key, session.user_id)
      : Promise.resolve(session.keypoints_url ?? null),
    session.report_key
      ? freshSignedUrl(session.report_key, session.user_id)
      : Promise.resolve(session.report_url ?? null),
  ]);

  return EchoSessionSchema.parse({
    ...session,
    clip_url: clipUrl,
    keypoints_url: keypointsUrl,
    report_url: reportUrl,
  });
}

/**
 * Loads the signed-in user's sessions on the server, where the Supabase
 * session cookie is available (refreshed by the middleware).
 */
export async function loadSessionsAction(): Promise<{
  sessions: EchoSession[];
  mode: PersistenceMode;
  userEmail?: string;
}> {
  if (!isSupabaseConfigured()) {
    return { sessions: [], mode: "local-demo" };
  }

  try {
    const supabase = await getServerSupabase();

    // A signed-out visitor: Supabase returns an "Auth session missing" authError
    // here — that's the empty state, not a failure. Treat any missing user as
    // signed-out so the dashboard shows its sign-in prompt, never a red error.
    const { data: authData } = await supabase.auth.getUser();
    if (!authData.user) {
      return { sessions: [], mode: "supabase" };
    }

    const { data, error } = await supabase
      .from("echo_sessions")
      .select("*")
      .eq("user_id", authData.user.id)
      .order("created_at", { ascending: false })
      .limit(50);

    if (error) {
      // Query failure -> no rows rather than crashing the whole page.
      return { sessions: [], mode: "supabase", userEmail: authData.user.email };
    }

    const sessions = EchoSessionSchema.array().parse(data ?? []);
    return {
      sessions: await Promise.all(sessions.map(refreshArtifactUrls)),
      mode: "supabase",
      userEmail: authData.user.email,
    };
  } catch {
    // Any Supabase/client failure degrades to the signed-out empty state.
    return { sessions: [], mode: "supabase" };
  }
}

/**
 * Persists a completed analysis for the signed-in user (server-side, so the
 * access-token cookie authenticates the insert under RLS). Throws
 * `AUTH_REQUIRED` when no session is present so the UI can redirect to sign-in.
 */
export async function saveSessionAction(
  analysis: AnalysisResult,
  coaching: CoachingResult,
  artifactInput?: RunArtifacts,
): Promise<EchoSession> {
  if (!isSupabaseConfigured()) {
    throw new Error("AUTH_REQUIRED");
  }

  const supabase = await getServerSupabase();

  const { data: authData, error: authError } =
    await supabase.auth.getUser();
  if (!authData.user) {
    throw new Error("AUTH_REQUIRED");
  }
  if (authError) {
    throw new Error(authError.message);
  }
  // Per-user rate limit on the write path (30 saves / minute).
  if (!(await checkRateLimit(`save:${authData.user.id}`, 30, 60))) {
    throw new Error("RATE_LIMITED");
  }
  const artifacts = artifactInput
    ? RunArtifactsSchema.parse(artifactInput)
    : undefined;

  return insertSession(
    supabase,
    authData.user.id,
    analysis,
    coaching,
    artifacts,
  );
}

async function insertSession(
  supabase: Awaited<ReturnType<typeof getServerSupabase>>,
  userId: string,
  analysis: AnalysisResult,
  coaching: CoachingResult,
  artifacts?: RunArtifacts,
): Promise<EchoSession> {
  const session = EchoSessionSchema.parse({
    id: crypto.randomUUID(),
    user_id: userId,
    score: analysis.score,
    top_flaw_id: analysis.topFlaw.id,
    top_flaw_label: analysis.topFlaw.label,
    top_flaw_severity: analysis.topFlaw.severity,
    metrics: analysis.metrics,
    coaching,
    created_at: new Date().toISOString(),
    ...artifacts,
  });

  const { data, error } = await supabase
    .from("echo_sessions")
    .insert([session])
    .select()
    .single();

  if (error) {
    throw new Error(error.message);
  }

  return EchoSessionSchema.parse(data);
}

const NULL_METRICS = {
  releaseElbowAngle: null,
  releaseFrameIndex: null,
  kneeFlexionAtDip: null,
  wristSnapTiming: null,
  guideHandPresence: null,
  releaseHeight: null,
};

const FALLBACK_COACHING: CoachingResult = {
  flawId: "none",
  summary: "Clean rep — nothing to fix.",
  drill: { title: "Maintain form", steps: ["Keep grooving the motion."], sourceUrl: "", sourceTitle: "" },
  references: [],
};

/**
 * Persists a fan-out report for the signed-in user (RLS). The full SHARED
 * CONTRACT goes in `report`; the summary columns come from the worst rep, so the
 * run also shows up in history.
 */
export async function saveReportAction(report: CoachedReport): Promise<EchoSession> {
  if (!isSupabaseConfigured()) {
    throw new Error("AUTH_REQUIRED");
  }
  const supabase = await getServerSupabase();
  const { data: authData, error: authError } = await supabase.auth.getUser();
  if (authError) {
    throw new Error(authError.message);
  }
  if (!authData.user) {
    throw new Error("AUTH_REQUIRED");
  }
  // Per-user rate limit on the write path (30 saves / minute).
  if (!(await checkRateLimit(`save:${authData.user.id}`, 30, 60))) {
    throw new Error("RATE_LIMITED");
  }

  const worst = report.reps.find((r) => r.rep_id === report.worst[0]) ?? report.reps[0];
  const coaching = worst?.coaching ?? FALLBACK_COACHING;

  const session = EchoSessionSchema.parse({
    id: crypto.randomUUID(),
    user_id: authData.user.id,
    score: worst?.score ?? 0,
    top_flaw_id: worst?.flaw_label ?? "none",
    top_flaw_label: worst?.flaw_label ?? "none",
    top_flaw_severity: "high",
    metrics: NULL_METRICS,
    coaching,
    created_at: new Date().toISOString(),
    report,
  });

  const { data, error } = await supabase
    .from("echo_sessions")
    .insert([session])
    .select()
    .single();
  if (error) {
    throw new Error(error.message);
  }
  return EchoSessionSchema.parse(data);
}

/** Loads the signed-in user's most recent persisted report (for reload). */
export async function loadLatestReportAction(): Promise<CoachedReport | null> {
  if (!isSupabaseConfigured()) {
    return null;
  }
  try {
    const supabase = await getServerSupabase();
    const { data: authData, error: authError } = await supabase.auth.getUser();
    if (authError || !authData.user) {
      return null;
    }

    const { data, error } = await supabase
      .from("echo_sessions")
      .select("report, created_at")
      .eq("user_id", authData.user.id)
      .order("created_at", { ascending: false })
      .limit(10);
    if (error) {
      return null;
    }

    const row = (data ?? []).find((r: { report?: unknown }) => r.report);
    return (row?.report as CoachedReport | undefined) ?? null;
  } catch {
    return null;
  }
}
