import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

// The browser pose fallback loads MediaPipe's WASM from a CDN URL pinned to a
// version. It must match the installed JS bundle, or the landmarker fails at
// runtime even though the build passes.
test("MediaPipe WASM CDN version matches the installed package", () => {
  // Read the file directly: the package's "exports" map hides package.json.
  const installed = (
    JSON.parse(
      readFileSync(
        new URL("../node_modules/@mediapipe/tasks-vision/package.json", import.meta.url),
        "utf8",
      ),
    ) as { version: string }
  ).version;
  const source = readFileSync(
    new URL("../src/lib/vision/poseLandmarker.ts", import.meta.url),
    "utf8",
  );
  const pinned = source.match(/@mediapipe\/tasks-vision@([^/]+)\/wasm/)?.[1];

  assert.equal(pinned, installed);
});
