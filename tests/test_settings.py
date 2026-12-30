import json
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from ai_settings import (
    LMFPD_DATA_SCHEMA,
    LMFPD_DETECTOR_FILE,
    LMFPD_DETECTOR_SCHEMA,
    NO_KEY,
    _ensure_lmfpd_cache,
    format_route_result,
    normalize_base,
    read_config,
    route_detect_request,
    save_chat,
    selected_chat_config,
)


class SettingsTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "settings.json"

    def write_config(self, config):
        self.path.write_text(
            json.dumps(config, ensure_ascii=False),
            encoding="utf-8",
        )


class ReadConfigTests(SettingsTestCase):
    def test_missing_file_returns_empty_dict(self):
        self.assertEqual(read_config(self.path), {})

    def test_reads_json_object(self):
        config = {"theme": "dark", "chat": {"model": "example"}}
        self.write_config(config)

        self.assertEqual(read_config(self.path), config)

    def test_invalid_json_raises_value_error(self):
        self.path.write_text("{", encoding="utf-8")

        with self.assertRaises(ValueError):
            read_config(self.path)


class SaveChatTests(SettingsTestCase):
    def test_preserves_other_top_level_fields(self):
        self.write_config(
            {
                "theme": "dark",
                "chat": {"model": "old"},
                "window": {"width": 800},
            }
        )
        new_chat = {"model": "new", "messages": [{"role": "user"}]}

        save_chat(self.path, {"model": "old"}, new_chat)

        self.assertEqual(
            read_config(self.path),
            {
                "theme": "dark",
                "chat": new_chat,
                "window": {"width": 800},
            },
        )

    def test_rejects_chat_that_changed_on_disk(self):
        original_chat = {"model": "old"}
        self.write_config({"chat": {"model": "changed-elsewhere"}})

        with self.assertRaises(ValueError):
            save_chat(self.path, original_chat, {"model": "new"})

        self.assertEqual(
            read_config(self.path),
            {"chat": {"model": "changed-elsewhere"}},
        )

    def test_missing_file_uses_empty_chat(self):
        save_chat(self.path, {}, {"model": "new"})

        self.assertEqual(read_config(self.path), {"chat": {"model": "new"}})

    def test_missing_file_rejects_nonempty_original_chat(self):
        with self.assertRaises(ValueError):
            save_chat(self.path, {"model": "old"}, {"model": "new"})

        self.assertFalse(self.path.exists())


class NormalizeBaseTests(unittest.TestCase):
    def test_strips_trailing_slashes_and_endpoint_suffix(self):
        cases = [
            (
                "https://api.example.com/v1/chat/completions/",
                "openai",
                "https://api.example.com/v1",
            ),
            (
                "https://api.example.com/v1/messages///",
                "anthropic",
                "https://api.example.com/v1",
            ),
            (
                "https://api.example.com/v1/responses/",
                "responses",
                "https://api.example.com/v1",
            ),
        ]

        for url, fmt, expected in cases:
            with self.subTest(fmt=fmt):
                self.assertEqual(normalize_base(url, fmt), expected)

    def test_rejects_invalid_urls(self):
        invalid_urls = [
            "api.example.com/v1",
            "https://user@example.com/v1",
            "https://user:password@example.com/v1",
            "https://api.example.com/v1?region=cn",
        ]

        for url in invalid_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    normalize_base(url, "openai")


class SelectedChatConfigTests(unittest.TestCase):
    def test_merges_selected_profile_without_mutating_chat(self):
        chat = {
            "enabled": True,
            "timeout": 90,
            "profiles": [
                {"name": "first", "model": "alpha"},
                {"name": "second", "model": "beta", "timeout": 30},
            ],
        }
        original = json.loads(json.dumps(chat))

        config = selected_chat_config(chat, 1)

        self.assertEqual(config["enabled"], True)
        self.assertEqual(config["name"], "second")
        self.assertEqual(config["model"], "beta")
        self.assertEqual(config["timeout"], 30)
        self.assertNotIn("profiles", config)
        self.assertEqual(chat, original)

    def test_without_profiles_returns_chat_copy(self):
        chat = {"enabled": False, "model": "claude"}

        config = selected_chat_config(chat)

        self.assertEqual(config, chat)
        self.assertIsNot(config, chat)


class RouteDetectRequestTests(unittest.TestCase):
    def test_openai_request_uses_resolved_key_headers_and_clean_model(self):
        request = route_detect_request(
            {
                "backend": "api",
                "model": "fallback",
                "timeout": 45,
                "api": {
                    "format": "openai",
                    "base_url": "http://127.0.0.1:11434/v1/",
                    "model": "gemini-helium[1m]",
                    "key_env": "LOCAL_TEST_KEY",
                    "headers": {"X-Proxy": "yes"},
                },
            },
            {"LOCAL_TEST_KEY": "secret-value"},
        )

        self.assertEqual(request["mode"], "detect")
        self.assertEqual(request["baseUrl"], "http://127.0.0.1:11434/v1")
        self.assertEqual(request["apiKey"], "secret-value")
        self.assertTrue(request["hasKey"])
        self.assertEqual(request["model"], "gemini-helium")
        self.assertEqual(request["api"], "chat_completions")
        self.assertEqual(request["headers"], {"X-Proxy": "yes"})
        self.assertEqual(request["timeout"], 45.0)

    def test_anthropic_request_uses_environment_defaults_and_custom_headers(self):
        request = route_detect_request(
            {
                "backend": "api",
                "api": {"format": "anthropic", "model": "claude-sonnet-5"},
            },
            {
                "ANTHROPIC_BASE_URL": "https://example.test",
                "ANTHROPIC_API_KEY": "anth-key",
                "ANTHROPIC_CUSTOM_HEADERS": "Token: proxy-token\nX-Auth: detail",
            },
        )

        self.assertEqual(request["baseUrl"], "https://example.test")
        self.assertEqual(request["api"], "messages")
        self.assertEqual(request["apiKey"], "anth-key")
        self.assertEqual(request["headers"], {"Token": "proxy-token", "X-Auth": "detail"})

    def test_no_key_mode_sends_no_real_key(self):
        request = route_detect_request(
            {
                "backend": "api",
                "api": {
                    "format": "openai",
                    "base_url": "http://127.0.0.1:11434/v1",
                    "model": "local-model",
                    "key_env": NO_KEY,
                    "headers": {},
                },
            },
            {"OPENAI_API_KEY": "must-not-leak"},
        )

        self.assertFalse(request["hasKey"])
        self.assertEqual(request["apiKey"], NO_KEY)
        self.assertNotEqual(request["apiKey"], "must-not-leak")

    def test_use_env_key_false_does_not_read_default_environment_key(self):
        request = route_detect_request(
            {
                "backend": "api",
                "api": {
                    "format": "responses",
                    "base_url": "http://127.0.0.1:18765/v1",
                    "model": "gemini-helium",
                    "use_env_key": False,
                },
            },
            {"OPENAI_API_KEY": "must-not-leak"},
        )

        self.assertFalse(request["hasKey"])
        self.assertEqual(request["apiKey"], NO_KEY)

    def test_claude_code_backend_does_not_build_http_request(self):
        with self.assertRaises(ValueError):
            route_detect_request({"backend": "claude", "model": "sonnet"})


class FormatRouteResultTests(unittest.TestCase):
    def test_scored_result_lists_probability_and_runner_up(self):
        text = format_route_result({
            "analysis": {
                "decision": "scored",
                "prediction": "gemini-helium",
                "prediction_name": "Gemini Helium",
                "probability": 0.876,
                "used_outputs": 3,
                "results": [
                    {"model": "gemini-helium", "display_name": "Gemini Helium", "probability": 0.876},
                    {"model": "gemini-4-hydrogen", "display_name": "Gemini 4 Hydrogen", "probability": 0.061},
                    {"model": "gemini-4-neon", "display_name": "Gemini 4 Neon", "probability": 0.021},
                ],
            },
        })

        self.assertEqual(
            text,
            "模型路由：Gemini Helium（88% 置信度）\n次选：Gemini 4 Hydrogen 6%、Gemini 4 Neon 2%",
        )

    def test_low_confidence_and_partial_results_are_marked(self):
        self.assertIn(
            "偏低",
            format_route_result({
                "analysis": {
                    "decision": "scored",
                    "prediction": "alpha",
                    "prediction_name": "Alpha",
                    "probability": 0.52,
                    "used_outputs": 3,
                    "results": [],
                },
            }),
        )
        self.assertEqual(
            format_route_result({
                "analysis": {
                    "decision": "partial",
                    "prediction": "alpha",
                    "prediction_name": "Alpha",
                    "probability": None,
                    "used_outputs": 2,
                    "results": [],
                },
            }),
            "模型路由：Alpha（2/3 条有效，无置信度）",
        )

    def test_not_model_and_error_results_are_readable(self):
        self.assertEqual(
            format_route_result({"analysis": {"decision": "not_model"}}),
            "模型路由：回答数字分布不像语言模型，未给出排名。",
        )
        self.assertEqual(
            format_route_result({"error": "HTTP 401"}),
            "模型路由检测失败：HTTP 401",
        )


@unittest.skipUnless(shutil.which("node"), "Node.js is required for the bundled lmfpd SDK")
class RunnerTests(unittest.TestCase):
    def test_runner_generates_three_challenges_without_reference_data(self):
        runner = Path(__file__).resolve().parents[1] / "lmfpd_runner.mjs"
        completed = subprocess.run(
            ["node", str(runner)],
            input=json.dumps({"mode": "challenges", "count": 3}).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        payload = json.loads(completed.stdout.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["challenges"]), 3)
        self.assertEqual(len({item["id"] for item in payload["challenges"]}), 3)
        self.assertTrue(all(292 <= item["expected_count"] <= 332 for item in payload["challenges"]))
        self.assertTrue(all(item["prompt"] for item in payload["challenges"]))


class CacheDownloadTests(unittest.TestCase):
    def test_ensure_lmfpd_cache_downloads_and_writes_cache_via_proxy(self):
        from compression import zstd

        detector_bytes = b"fake-detector-payload"
        compressed = zstd.compress(detector_bytes)
        bundle = {
            "schema": LMFPD_DATA_SCHEMA,
            "detector_schema": LMFPD_DETECTOR_SCHEMA,
            "files": {
                LMFPD_DETECTOR_FILE: {
                    "parts": ["part0.zst", "part1.zst"],
                    "sha256": hashlib.sha256(detector_bytes).hexdigest(),
                },
            },
        }
        bundle_bytes = json.dumps(bundle).encode("utf-8")
        split = len(compressed) // 2
        seen = []

        def fake_get_bytes(url, proxy="", headers=None, timeout=10, retry=True):
            seen.append((url, proxy))
            if url.endswith("bundle.json"):
                return bundle_bytes
            if url.endswith("chunks/part0.zst"):
                return compressed[:split]
            if url.endswith("chunks/part1.zst"):
                return compressed[split:]
            raise OSError("unexpected url: " + url)

        fake_net = types.SimpleNamespace(get_bytes=fake_get_bytes)
        fake_pkg = types.ModuleType("deskpet")
        fake_pkg.net = fake_net

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "lmfpd" / "data.bin"
            env = {"LMFPD_CACHE": str(cache_path)}
            with mock.patch.dict(sys.modules, {"deskpet": fake_pkg, "deskpet.net": fake_net}):
                self.assertTrue(_ensure_lmfpd_cache(env=env, proxy="socks5://127.0.0.1:10800"))
                self.assertFalse(_ensure_lmfpd_cache(env=env, proxy="socks5://127.0.0.1:10800"))

            raw = cache_path.read_bytes()
            length = struct.unpack("<I", raw[:4])[0]
            self.assertEqual(raw[4:4 + length], bundle_bytes)
            self.assertEqual(raw[4 + length:], detector_bytes)
            self.assertEqual(len(seen), 3)
            self.assertTrue(all(proxy == "socks5://127.0.0.1:10800" for _, proxy in seen))

    def test_ensure_lmfpd_cache_skips_when_data_dir_is_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "LMFPD_DATA_DIR": tmp,
                "LMFPD_CACHE": str(Path(tmp) / "data.bin"),
            }
            self.assertFalse(_ensure_lmfpd_cache(env=env, proxy="socks5://127.0.0.1:10800"))


if __name__ == "__main__":
    unittest.main()
