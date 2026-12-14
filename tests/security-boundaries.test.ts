import assert from "node:assert/strict";
import test from "node:test";

import { clientIpFromHeaders } from "@/lib/http/client-ip";
import { safeNextPath } from "@/lib/http/safe-next-path";
import {
  BuildReportOptionsSchema,
  RankReportSchema,
} from "@/lib/report/rank-report";

test("client IP uses the first forwarded address", () => {
  const headers = new Headers({
    "x-forwarded-for": " 203.0.113.7, 10.0.0.4 ",
    "x-real-ip": "198.51.100.8",
  });

  assert.equal(clientIpFromHeaders(headers), "203.0.113.7");
});

test("client IP falls back to real IP and then unknown", () => {
  assert.equal(
    clientIpFromHeaders(new Headers({ "x-real-ip": "198.51.100.8" })),
    "198.51.100.8",
  );
  assert.equal(clientIpFromHeaders(new Headers()), "unknown");
});

test("post-auth redirects accept only safe local paths", () => {
  assert.equal(safeNextPath("/history"), "/history");
  assert.equal(safeNextPath("//evil.com"), "/capture");
  assert.equal(safeNextPath("/\\evil.com"), "/capture");
  assert.equal(safeNextPath("https://evil.com"), "/capture");
  assert.equal(safeNextPath(""), "/capture");
});

const validReport = {
  reps: [
    {
      rep_id: "r1",
      score: 72,
      flaw_label: "elbow_flare",
      keypoints_uri: "echo-runs/r1/keypoints.json",
      dimensions: {
        release_angle: 70,
        arc: 80,
        knee_bend: 60,
        follow_through: 75,
      },
    },
  ],
  worst: ["r1"],
  cost: { gpu_seconds: 1.2, workers: 1, reps: 1 },
  timeline: [
    { rep_id: "r1", worker_id: "w1", started_at: 0, finished_at: 1.2 },
  ],
};

test("rank report schema accepts the shared contract", () => {
  assert.deepEqual(RankReportSchema.parse(validReport), validReport);
  assert.deepEqual(BuildReportOptionsSchema.parse({}), {
    liveCoaching: false,
  });
});

test("rank report schema rejects batches over ten reps", () => {
  const reps = Array.from({ length: 11 }, (_, index) => ({
    rep_id: `r${index}`,
    score: 50,
    flaw_label: "none",
  }));

  assert.equal(
    RankReportSchema.safeParse({ reps, worst: reps.map((rep) => rep.rep_id) })
      .success,
    false,
  );
});

test("rank report schema caps flaw labels and validates live coaching", () => {
  assert.equal(
    RankReportSchema.safeParse({
      reps: [{ rep_id: "r1", score: 50, flaw_label: "x".repeat(65) }],
      worst: ["r1"],
    }).success,
    false,
  );
  assert.equal(
    BuildReportOptionsSchema.safeParse({ liveCoaching: "yes" }).success,
    false,
  );
});
