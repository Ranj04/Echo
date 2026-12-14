import { z } from "zod";

const RepDimensionsSchema = z
  .object({
    release_angle: z.number().finite().min(0).max(100),
    arc: z.number().finite().min(0).max(100),
    knee_bend: z.number().finite().min(0).max(100),
    follow_through: z.number().finite().min(0).max(100),
  })
  .strict();

const RankRepSchema = z
  .object({
    rep_id: z.string().trim().min(1).max(128),
    score: z.number().finite(),
    flaw_label: z.string().trim().min(1).max(64),
    keypoints_uri: z.string().max(2_048).nullable().optional(),
    dimensions: RepDimensionsSchema.optional(),
  })
  .strict();

const TimelineEntrySchema = z
  .object({
    rep_id: z.string().trim().min(1).max(128),
    worker_id: z.string().trim().min(1).max(128),
    started_at: z.number().finite().nonnegative(),
    finished_at: z.number().finite().nonnegative(),
  })
  .strict();

const RankCostSchema = z
  .object({
    gpu_seconds: z.number().finite().nonnegative().optional(),
    cpu_seconds: z.number().finite().nonnegative().optional(),
    workers: z.number().int().nonnegative().optional(),
    reps: z.number().int().nonnegative().optional(),
    brightdata_requests: z.number().int().nonnegative().optional(),
    supabase_rows: z.number().int().nonnegative().optional(),
  })
  .strict();

/** Runtime contract for client-provided reports. Batches above 10 reps are rejected. */
export const RankReportSchema = z
  .object({
    reps: z.array(RankRepSchema).max(10),
    worst: z.array(z.string().trim().min(1).max(128)).max(10),
    cost: RankCostSchema.optional(),
    timeline: z.array(TimelineEntrySchema).max(10).optional(),
  })
  .strict();

export const BuildReportOptionsSchema = z
  .object({ liveCoaching: z.boolean().optional().default(false) })
  .strict();
