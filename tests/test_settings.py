import json
import tempfile
import unittest
from pathlib import Path

from ai_settings import normalize_base, read_config, save_chat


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


if __name__ == "__main__":
    unittest.main()
