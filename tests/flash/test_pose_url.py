"""Pose URL resolution for the orchestrator's /rank route (stdlib unittest).

Run: python3 -m unittest discover -s tests/flash
"""
import os
import sys
import unittest
from unittest import mock

FLASH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "flash")
sys.path.insert(0, os.path.abspath(FLASH_DIR))

import orchestrate  # noqa: E402
from pose_url import pose_headers, resolve_pose_url  # noqa: E402

DEV_URL = "http://127.0.0.1:8888/flash/pose_endpoint/runsync"


class ResolvePoseUrlTest(unittest.TestCase):
    def test_local_dev_keeps_flash_dev_default(self):
        self.assertEqual(resolve_pose_url({}), DEV_URL)

    def test_on_runpod_without_config_returns_none(self):
        self.assertIsNone(resolve_pose_url({"RUNPOD_ENDPOINT_ID": "abc"}))
        self.assertIsNone(resolve_pose_url({"RUNPOD_POD_ID": "abc"}))

    def test_flash_base_gets_pose_route(self):
        self.assertEqual(
            resolve_pose_url({"FLASH_BASE": "https://flash.example.com/", "RUNPOD_ENDPOINT_ID": "x"}),
            "https://flash.example.com/flash/pose_endpoint/runsync",
        )

    def test_direct_url_wins_over_flash_base(self):
        env = {
            "RUNPOD_POSE_ENDPOINT_URL": "https://pose.example.com/flash/pose_endpoint/runsync",
            "FLASH_BASE": "https://other.example.com",
        }
        self.assertEqual(resolve_pose_url(env), env["RUNPOD_POSE_ENDPOINT_URL"])

    def test_bare_serverless_url_gets_runsync(self):
        self.assertEqual(
            resolve_pose_url({"RUNPOD_POSE_ENDPOINT_URL": "https://api.runpod.ai/v2/abc123/"}),
            "https://api.runpod.ai/v2/abc123/runsync",
        )

    def test_bare_flash_host_gets_pose_route(self):
        self.assertEqual(
            resolve_pose_url({"RUNPOD_POSE_ENDPOINT_URL": "https://abc123.api.runpod.ai"}),
            "https://abc123.api.runpod.ai/flash/pose_endpoint/runsync",
        )


class PoseHeadersTest(unittest.TestCase):
    def test_api_key_sent_to_remote_endpoint(self):
        headers = pose_headers("https://api.runpod.ai/v2/abc/runsync", {"RUNPOD_API_KEY": "k"})
        self.assertEqual(headers["Authorization"], "Bearer k")

    def test_api_key_not_sent_to_loopback(self):
        for url in (DEV_URL, "http://localhost:8888/x"):
            self.assertNotIn("Authorization", pose_headers(url, {"RUNPOD_API_KEY": "k"}))

    def test_no_api_key_no_auth_header(self):
        self.assertNotIn("Authorization", pose_headers("https://api.runpod.ai/v2/abc/runsync", {}))


class WorkerEnvironmentTest(unittest.TestCase):
    def test_forwards_pose_config_when_set(self):
        env = {
            "FLASH_SHARED_SECRET": "s",
            "RUNPOD_POSE_ENDPOINT_URL": "https://api.runpod.ai/v2/abc",
            "RUNPOD_API_KEY": "k",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(orchestrate._worker_environment(), env)

    def test_unset_pose_config_is_not_forwarded_blank(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(orchestrate._worker_environment(), {"FLASH_SHARED_SECRET": ""})


if __name__ == "__main__":
    unittest.main()
