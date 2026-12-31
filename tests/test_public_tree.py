"""Keep local work records out of public Git content, including forced additions."""

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_public_tree", Path(__file__).parents[1] / "scripts/check_public_tree.py"
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class PublicTreeTests(unittest.TestCase):
    def test_local_documents_are_rejected_even_when_empty(self):
        for name in (
            "AGENTS.md", "HANDOFF.md", "nested/AGENTS.md",
            *checker.LOCAL_DOCUMENTS, ".agents/settings.json", ".codex/config.toml",
        ):
            with self.subTest(name=name):
                self.assertTrue(checker.scan_data(name, b""))

    def test_korean_markdown_is_rejected(self):
        self.assertTrue(checker.scan_data("docs/notes.md", "\ud55c\uad6d\uc5b4".encode()))

    def test_english_public_document_is_allowed(self):
        self.assertEqual(checker.scan_data("README.md", b"# Model usage\n"), [])

    def test_private_paths_are_rejected(self):
        path = "/" + "Users" + "/example/private-models"
        self.assertTrue(checker.scan_data("config.json", path.encode()))

    def test_only_noreply_email_is_allowed(self):
        self.assertEqual(
            checker.scan_data("NOTICE", b"maintainer@users.noreply.github.com"), []
        )
        private_email = b"maintainer" + b"@" + b"example.com"
        self.assertTrue(checker.scan_data("NOTICE", private_email))


if __name__ == "__main__":
    unittest.main()
