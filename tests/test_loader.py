"""Release loading boundaries, offline routing, and immutable Hub revisions (no GPU)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlx_ports.loader import MANIFEST, load, read_manifest


def fixture(root):
    names = [
        "sana/config.json",
        "sana/transformer.safetensors",
        "sana/decoder.safetensors",
        "text_encoder/config.json",
        "text_encoder/gemma.json",
        "text_encoder/model.safetensors",
        "text_encoder/tokenizer/tokenizer.json",
        "text_encoder/tokenizer/tokenizer_config.json",
    ]
    payload = {
        "format_version": 1,
        "model_type": "sana_sprint",
        "components": {"renderer": "sana", "text_encoder": "text_encoder"},
        "files": {},
    }
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
        payload["files"][name] = hashlib.sha256(b"test").hexdigest()
    (root / MANIFEST).write_text(json.dumps(payload))
    return payload


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "snapshots" / ("a" * 40)
        self.root.mkdir(parents=True)
        self.payload = fixture(self.root)

    @patch("mlx_ports.loader._construct_pipeline", return_value="pipeline")
    @patch("huggingface_hub.hf_hub_download")
    def test_local_is_offline_and_checks_integrity(self, download, construct):
        self.assertEqual(load(self.root, verify_checksums=True), "pipeline")
        download.assert_not_called()
        (self.root / "sana/decoder.safetensors").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            load(self.root, verify_checksums=True)
        self.assertEqual(construct.call_count, 1)

    @patch("mlx_ports.loader._construct_pipeline", return_value="pipeline")
    @patch("huggingface_hub.snapshot_download")
    @patch("huggingface_hub.hf_hub_download")
    def test_hub_pins_resolved_commit_and_downloads_only_manifest_files(
        self, metadata, snapshot, construct
    ):
        metadata.return_value = str(self.root / MANIFEST)
        snapshot.return_value = str(self.root)
        self.assertEqual(
            load(
                "example/test",
                revision="release",
                cache_dir="/selected/cache",
                local_files_only=True,
            ),
            "pipeline",
        )
        self.assertEqual(snapshot.call_args.kwargs["revision"], "a" * 40)
        self.assertEqual(
            set(snapshot.call_args.kwargs["allow_patterns"]),
            {MANIFEST, *self.payload["files"]},
        )
        self.assertTrue(snapshot.call_args.kwargs["local_files_only"])
        self.assertEqual(snapshot.call_args.kwargs["cache_dir"], "/selected/cache")

    def test_traversal_and_unknown_type_rejected(self):
        for change in (
            {"model_type": "arbitrary.remote.module"},
            {"files": {**self.payload["files"], "../secret": "0" * 64}},
        ):
            payload = {**self.payload, **change}
            (self.root / MANIFEST).write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                read_manifest(self.root / MANIFEST)

    @patch("huggingface_hub.hf_hub_download")
    def test_missing_local_path_never_falls_back_to_hub(self, download):
        with self.assertRaises(FileNotFoundError):
            load(self.root / "missing")
        download.assert_not_called()

    @patch("mlx_ports.loader._construct_pipeline")
    def test_missing_weight_rejected_before_runtime_import(self, construct):
        (self.root / "text_encoder/model.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            load(self.root)
        construct.assert_not_called()


if __name__ == "__main__":
    unittest.main()
