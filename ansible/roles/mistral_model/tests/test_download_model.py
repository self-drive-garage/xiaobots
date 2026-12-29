"""Offline checks using tiny substitute payloads and no network or GPUs."""

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).parents[1] / "files" / "download_model.py"
SPEC = importlib.util.spec_from_file_location("download_model", SCRIPT)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def response(content, status=200, content_range=None):
    body = io.BytesIO(content)
    body.status = status
    body.headers = {"Content-Range": content_range}
    return body


class FlashDownload(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        opener = patch.object(download.urllib.request, "build_opener")
        self.open_url = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.production = json.loads(download.MANIFEST.read_text())
        self.manifest = copy.deepcopy(self.production)
        self.data = {name: name.encode() for name in download.ASSETS}
        self.data[download.INDEX] = json.dumps({
            "weight_map": dict(enumerate(sorted(download.SHARDS))),
            "metadata": {"total_size": 13}
        }).encode()
        for item in self.manifest["files"]:
            blob = self.data[item["path"]]
            item["size"] = len(blob)
            item["digest"] = (hashlib.sha256(blob) if item["algorithm"] == "sha256" else
                              hashlib.sha1(f"blob {len(blob)}\0".encode() + blob)).hexdigest()
        self.open_url.side_effect = lambda req, **kw: response(self.data[req.full_url.rsplit("/", 1)[1]])

    def test_production_manifest(self):
        files = self.production["files"]
        self.assertEqual(self.production["repository"], "mistralai/NemoChonk-Flash-422B-A24B-Preview")
        self.assertEqual(self.production["revision"], "5941d164b2d55751022d52304750b9878eafac29")
        self.assertEqual({item["path"] for item in files}, download.ASSETS)
        self.assertEqual(sum(item["size"] for item in files), self.production["total_bytes"])
        self.assertEqual(sum(item["size"] for item in files if item["path"] in download.SHARDS),
                         self.production["weight_file_bytes"])
        for item in files:
            if item["path"] in download.SHARDS | {"tekken.json"}:
                self.assertEqual(item["algorithm"], "sha256")
                self.assertRegex(item["digest"], "^[0-9a-f]{64}$")

    def test_resume_and_ignored_range(self):
        item = self.manifest["files"][0]
        content = self.data[item["path"]]
        part = self.directory / "part"
        for reply in (response(content[3:], 206, f"bytes 3-{len(content)-1}/{len(content)}"), response(content)):
            part.write_bytes(content[:3])
            self.open_url.side_effect = [reply]
            download.resume(part, item, "https://huggingface.co/file")
            self.assertEqual(self.open_url.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(part.read_bytes(), content)

    def test_bad_checksum_rejects_partial(self):
        part = self.directory / "part"
        item = self.manifest["files"][0]
        part.write_bytes(b"x" * item["size"])
        with self.assertRaisesRegex(OSError, "checksum"):
            download.resume(part, item, "https://huggingface.co/file")
        self.assertFalse(part.exists())
        self.open_url.assert_not_called()

    def test_check_only_and_idempotency(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            download.stage(self.directory, self.manifest, check_only=True)
        self.assertFalse(list(self.directory.iterdir()))
        self.open_url.assert_not_called()
        self.assertTrue(download.stage(self.directory, self.manifest, reserve=0))
        self.assertEqual(self.open_url.call_count, len(download.ASSETS))
        self.open_url.reset_mock()
        self.assertFalse(download.stage(self.directory, self.manifest))
        self.assertFalse(download.stage(self.directory, self.manifest, check_only=True))
        path = self.directory / "tekken.json"
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "changed"):
            download.stage(self.directory, self.manifest, check_only=True)
        with self.assertRaisesRegex(ValueError, "failed verification"):
            download.stage(self.directory, self.manifest)
        self.open_url.assert_not_called()

    def test_refuse_extras_symlinks_and_low_disk(self):
        extra = self.directory / "leftover.safetensors"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            download.stage(self.directory, self.manifest)
        extra.unlink()
        (self.directory / "tekken.json").symlink_to(extra)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            download.stage(self.directory, self.manifest)
        (self.directory / "tekken.json").unlink()
        with self.assertRaisesRegex(ValueError, "free bytes"):
            download.stage(self.directory, self.manifest, reserve=2**60)
        self.open_url.assert_not_called()


if __name__ == "__main__":
    unittest.main()
