"""Integrity, resume, disk accounting and receipt tests; never fetch model weights."""

import argparse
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
REVISION = "a" * 40


def item_for(name, content, lfs=True):
    digest = (hashlib.sha256(content).hexdigest() if lfs else
              hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest())
    return {"path": name, "size": len(content), "algorithm": "sha256" if lfs else "git-blob-sha1",
            "digest": digest}


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}

    def getcode(self):
        return self.status


class DownloaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_git_hash_is_blob_hash_not_plain_sha1(self):
        content = b"public model config\n"
        item = item_for("config.json", content, lfs=False)
        path = self.directory / item["path"]
        path.write_bytes(content)
        self.assertEqual(download.hash_file(path, item), item["digest"])
        self.assertNotEqual(item["digest"], hashlib.sha1(content).hexdigest())

    def test_resume_verifies_prefix_and_remainder(self):
        content = b"abcdefghij"
        item = item_for("model.safetensors", content)
        partial = download.partial_path(self.directory, REVISION, item["path"])
        partial.parent.mkdir(parents=True)
        partial.write_bytes(content[:4])
        response = Response(content[4:], 206, {"Content-Range": "bytes 4-9/10"})
        with patch.object(download, "open_public", return_value=response) as opener:
            record = download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertEqual(opener.call_args.kwargs["headers"]["Range"], "bytes=4-")
        self.assertEqual((self.directory / item["path"]).read_bytes(), content)
        self.assertFalse(partial.exists())
        self.assertEqual(record["digest"], item["digest"])

    def test_ignored_range_restarts_instead_of_appending(self):
        content = b"abcdefghij"
        item = item_for("model.safetensors", content)
        partial = download.partial_path(self.directory, REVISION, item["path"])
        partial.parent.mkdir(parents=True)
        partial.write_bytes(content[:4])
        with patch.object(download, "open_public", return_value=Response(content)):
            download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertEqual((self.directory / item["path"]).read_bytes(), content)

    def test_bad_resume_range_never_publishes(self):
        item = item_for("model.safetensors", b"abcdef")
        response = Response(b"abcdef", 206, {"Content-Range": "bytes 1-6/7"})
        with patch.object(download, "open_public", return_value=response):
            with self.assertRaisesRegex(ValueError, "resume range"):
                download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertFalse((self.directory / item["path"]).exists())

    def test_bad_hash_discards_only_private_partial(self):
        item = item_for("model.safetensors", b"expected")
        with patch.object(download, "open_public", return_value=Response(b"tampered")):
            with self.assertRaises(RuntimeError):
                download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertFalse((self.directory / item["path"]).exists())
        self.assertFalse(download.partial_path(self.directory, REVISION, item["path"]).exists())

    def test_incomplete_body_remains_resumable(self):
        item = item_for("model.safetensors", b"abcdef")
        with patch.object(download, "open_public", return_value=Response(b"abc")):
            with self.assertRaises(RuntimeError):
                download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertEqual(download.partial_path(self.directory, REVISION, item["path"]).read_bytes(), b"abc")

    def test_complete_partial_does_not_make_network_request(self):
        content = b"complete"
        item = item_for("model.safetensors", content)
        partial = download.partial_path(self.directory, REVISION, item["path"])
        partial.parent.mkdir(parents=True)
        partial.write_bytes(content)
        with patch.object(download, "open_public") as opener:
            download.download_file(self.directory, REVISION, item, attempts=1)
        opener.assert_not_called()

    def test_existing_corrupt_final_is_preserved(self):
        item = item_for("model.safetensors", b"expected")
        final = self.directory / item["path"]
        final.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            download.download_file(self.directory, REVISION, item, attempts=1)
        self.assertEqual(final.read_bytes(), b"tampered")

    def test_rejects_arbitrary_redirect_and_embedded_credentials(self):
        for url in ("http://huggingface.co/x", "https://huggingface.co.evil.test/x",
                    "https://cdn.evil.test/x", "https://token@huggingface.co/x",
                    "https://huggingface.co:444/x"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                download.checked_url(url)
        self.assertEqual(download.checked_url("https://cas-bridge.xethub.hf.co/object"),
                         "https://cas-bridge.xethub.hf.co/object")

    def test_rejects_mutable_revision(self):
        with self.assertRaisesRegex(ValueError, "immutable"):
            download.get_metadata("main")

    def test_rejects_symlink_destination(self):
        (self.directory / "config.json").symlink_to(self.directory / "elsewhere")
        with self.assertRaisesRegex(ValueError, "symlink"):
            download.model_path(self.directory, "config.json")

    def test_manifest_requires_all_serving_assets_and_lfs_hashes(self):
        siblings = []
        for name in download.REQUIRED_FILES | {f"model-{i}.safetensors" for i in range(48)}:
            siblings.append({"rfilename": name, "size": 1, "blobId": "b" * 40})
        metadata = {"sha": REVISION, "siblings": siblings}
        manifest = download.make_manifest(metadata, REVISION)
        self.assertEqual(len(manifest["files"]), len(siblings))
        with self.assertRaisesRegex(ValueError, "missing required"):
            download.make_manifest({"sha": REVISION,
                                    "siblings": [item for item in siblings if item["rfilename"] != "config.json"]},
                                   REVISION)
        bad = {"rfilename": "extra.safetensors", "size": 1,
               "lfs": {"size": 2, "sha256": "c" * 64}}
        with self.assertRaisesRegex(ValueError, "LFS identity"):
            download.make_manifest({"sha": REVISION, "siblings": siblings + [bad]}, REVISION)

    def test_disk_preflight_counts_resume_bytes_and_reserve(self):
        item = item_for("model.safetensors", b"1234567890")
        manifest = {"repository": download.REPOSITORY, "revision": REVISION, "files": [item]}
        partial = download.partial_path(self.directory, REVISION, item["path"])
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"1234")
        usage = argparse.Namespace(free=9)
        with patch.object(download.shutil, "disk_usage", return_value=usage):
            result = download.preflight(self.directory, manifest, 3)
            self.assertEqual(result["remaining_download_bytes"], 6)
            with self.assertRaisesRegex(ValueError, "Insufficient disk"):
                download.preflight(self.directory, manifest, 4)

    def test_receipt_cache_detects_same_length_local_changes_and_revision(self):
        item = item_for("config.json", b"original")
        path = self.directory / item["path"]
        path.write_bytes(b"original")
        manifest = {"repository": download.REPOSITORY, "revision": REVISION, "files": [item]}
        receipt = {"complete": True, "revision": REVISION,
                   "manifest_sha256": download.manifest_digest(manifest),
                   "files": [download.file_record(path, item)]}
        download.atomic_json(self.directory / download.RECEIPT, receipt)
        self.assertEqual(len(download.unchanged_verified_files(self.directory, manifest)), 1)
        path.write_bytes(b"modified")
        self.assertEqual(download.unchanged_verified_files(self.directory, manifest), {})
        manifest["revision"] = "b" * 40
        self.assertEqual(download.unchanged_verified_files(self.directory, manifest), {})

    def test_index_rejects_missing_or_extra_shards(self):
        index = {"weight_map": {"tensor": "model-1.safetensors"}, "metadata": {"total_size": 1}}
        (self.directory / "model.safetensors.index.json").write_text(json.dumps(index))
        manifest = {"files": [{"path": "model-2.safetensors"}], "weight_file_bytes": 10}
        with self.assertRaisesRegex(ValueError, "complete downloaded shard set"):
            download.validate_index(self.directory, manifest)
        manifest["files"] = [{"path": "model-1.safetensors"}]
        download.validate_index(self.directory, manifest)

    def test_original_checkpoint_integral_float_byte_count(self):
        index = {"weight_map": {"tensor": "model-1.safetensors"},
                 "metadata": {"total_size": 359999963128.0}}
        path = self.directory / "model.safetensors.index.json"
        manifest = {"files": [{"path": "model-1.safetensors"}],
                    "weight_file_bytes": 360000192888}
        path.write_text(json.dumps(index))
        download.validate_index(self.directory, manifest)
        for invalid in [1.5, float("inf"), float("nan"), True, -1.0, 0, 360000192889.0, "1"]:
            with self.subTest(total_size=invalid):
                index["metadata"]["total_size"] = invalid
                path.write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "Invalid safetensors total tensor size"):
                    download.validate_index(self.directory, manifest)

    def test_production_manifest_is_pinned_and_complete(self):
        data = download.load_manifest()
        self.assertEqual(data["revision"], download.DEFAULT_REVISION)
        self.assertEqual(data["repository"], download.REPOSITORY)
        self.assertEqual(data["total_bytes"], sum(f["size"] for f in data["files"]))
        names = {download.safe_name(f["path"]) for f in data["files"]}
        self.assertTrue(download.REQUIRED_FILES <= names)
        self.assertEqual({name for name in names if name.endswith(".safetensors")},
                         {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)})

    def test_another_model_is_pinned_by_its_own_manifest(self):
        role = SCRIPT.parents[2] / "sft"
        path = role / "files/qwen_manifest.json"
        data = download.load_manifest(path)
        self.assertEqual(data["total_bytes"], sum(f["size"] for f in data["files"]))
        self.assertTrue({"config.json", "model.safetensors.index.json", "tokenizer_config.json", "tiktoken.model",
                         "tokenization_qwen4.py", "encoding_qwen4.py"} <= {download.safe_name(f["path"]) for f in data["files"]})
        defaults = (role / "defaults/main.yml").read_text().splitlines()
        self.assertIn(f"sft_qwen_repository: {data['repository']}", defaults)
        self.assertIn(f"sft_qwen_revision: {data['revision']}", defaults)
        args = argparse.Namespace(model_dir=str(self.directory / "qwen"), manifest=path, repository=data["repository"],
                                  revision=data["revision"], reserve_gib=0, metadata_only=True)
        with patch.object(download.shutil, "disk_usage", return_value=argparse.Namespace(free=2**40)):
            self.assertEqual(download.run(args)["remaining_download_bytes"], data["total_bytes"])
            args.manifest = None
            with self.assertRaisesRegex(ValueError, "does not match"):
                download.run(args)

    def test_service_preflight_never_downloads_missing_files(self):
        args = argparse.Namespace(model_dir=str(self.directory), revision=download.DEFAULT_REVISION,
                                  reserve_gib=0, metadata_only=False, check_only=True)
        usage = argparse.Namespace(free=2**40)
        with patch.object(download.shutil, "disk_usage", return_value=usage), patch.object(download, "open_public") as opener:
            with self.assertRaisesRegex(ValueError, "Missing or modified"):
                download.run(args)
            opener.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_no_completion_receipt_after_download_failure(self):
        item = item_for("model.safetensors", b"weights")
        manifest = {"repository": download.REPOSITORY, "revision": REVISION, "files": [item], "total_bytes": 7,
                    "weight_file_bytes": 7}
        args = argparse.Namespace(model_dir=str(self.directory), revision=REVISION,
                                  reserve_gib=0, metadata_only=False, verify_all=False, workers=1)
        with patch.object(download, "get_metadata", return_value={}), \
                patch.object(download, "load_manifest", return_value=manifest), \
                patch.object(download, "download_file", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                download.run(args)
        receipt = json.loads((self.directory / download.RECEIPT).read_text())
        self.assertIs(receipt["complete"], False)

    def test_complete_snapshot_receipt_skips_rehash_until_verify_all(self):
        payloads = {"model.safetensors": b"weights",
                    "model.safetensors.index.json": json.dumps({
                        "weight_map": {"tensor": "model.safetensors"},
                        "metadata": {"total_size": 7}}).encode()}
        files = [item_for(name, content) for name, content in payloads.items()]
        manifest = {"repository": download.REPOSITORY, "revision": REVISION, "files": files,
                    "total_bytes": sum(item["size"] for item in files), "weight_file_bytes": 7}
        args = argparse.Namespace(model_dir=str(self.directory), revision=REVISION,
                                  reserve_gib=0, metadata_only=False, verify_all=False, workers=2)

        def open_response(url, **kwargs):
            return Response(payloads[url.rsplit("/", 1)[1]])

        with patch.object(download, "get_metadata", return_value={}), \
                patch.object(download, "load_manifest", return_value=manifest), \
                patch.object(download, "open_public", side_effect=open_response), \
                patch("builtins.print"):
            result = download.run(args)
            self.assertTrue(result["complete"])
            self.assertEqual(result["cached_files"], 0)
            with patch.object(download, "hash_file", wraps=download.hash_file) as hasher:
                self.assertEqual(download.run(args)["cached_files"], 2)
                hasher.assert_not_called()
                args.verify_all = True
                self.assertEqual(download.run(args)["cached_files"], 0)
                self.assertEqual(hasher.call_count, 2)


if __name__ == "__main__":
    unittest.main()
