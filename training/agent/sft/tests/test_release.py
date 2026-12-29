"""Exercise the release boundary using only synthetic examples."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
import release


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        for split in data.SPLITS:
            example = {
                "concept": "Angles", "task_type": "concept", "split_group": f"group-{split}",
                "sources": [{"source": "Synthetic", "locator": "Section 1"}],
                "notes": "Local review only",
                "messages": [{"role": "user", "content": f"Question {split}"},
                             {"role": "assistant", "content": f"Answer {split} 90°"}],
            }
            (self.folder / f"{split}.jsonl").write_text(json.dumps(example) + "\n", encoding="utf-8")
        pin = patch.object(release, "DIGEST", data.digest(self.folder))
        pin.start()
        self.addCleanup(pin.stop)

    def test_all_splits_are_checked_but_only_training_and_validation_messages_are_exported(self):
        splits = release.load_verified(self.folder)
        self.assertEqual(splits, data.load(self.folder))
        summary, files = release.export(self.folder)
        self.assertEqual(set(files), {"train", "validation"})
        self.assertEqual(summary, {
            "sha256": release.DIGEST,
            "rows": {s: 1 for s in data.SPLITS},
            "groups": {s: 1 for s in data.SPLITS},
            "staged_sha256": {s: hashlib.sha256(raw.encode()).hexdigest() for s, raw in files.items()},
        })
        for split, text in files.items():
            self.assertEqual(json.loads(text), {"messages": splits[split][0]["messages"]})
            self.assertTrue(text.endswith("\n"))

    def test_unapproved_platform_data_cannot_be_staged_even_if_repinned(self):
        path = self.folder / "train.jsonl"
        row = json.loads(path.read_text())
        for source in ["xiaobots/platform/local/design.md", "xiaobots/platform/powerray/file.cpp"]:
            with self.subTest(source=source):
                row["sources"][0]["source"] = source
                path.write_text(json.dumps(row) + "\n")
                with patch.object(release, "DIGEST", data.digest(self.folder)):
                    with self.assertRaisesRegex(data.DataError, "Unapproved platform"):
                        release.export(self.folder)

    def test_platform_aliases_are_rejected_even_with_reviewed_locator(self):
        ref = {"locator": release.PLATFORM_REVISION + ", line 1"}
        release.check_source(dict(ref, source="xiaobots/platform/powerray/control/gear_shift.cpp"))
        for name in ("./xiaobots/platform", "XiaoBots/Platform", "xiaobots//platform",
                     r"xiaobots\platform", "mirror/xiaobots/platform", "xiaobots/x/../platform",
                     "xiaobots/platform/powerray/.."):
            with self.subTest(name=name), self.assertRaisesRegex(data.DataError, "Unapproved platform"):
                release.check_source(dict(ref, source=name + "/private/file"))

    def test_symlinked_export_refused(self):
        link = self.folder / "linked"
        link.symlink_to(self.folder, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked export"):
            release.write_export(link, {})

    def test_existing_file_is_preserved_and_partial_export_is_removed(self):
        dest = self.folder / "staging"
        dest.mkdir()
        existing = dest / "validation.jsonl"
        existing.write_text("already here")
        _, files = release.export(self.folder)
        with self.assertRaises(FileExistsError):
            release.write_export(dest, files)
        self.assertEqual(existing.read_text(), "already here")
        self.assertEqual(list(dest.iterdir()), [existing])

    def test_tampering_with_held_out_bytes_is_rejected_before_parsing(self):
        with (self.folder / "test.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(data.DataError, "differs from the pinned"):
            release.export(self.folder)

    def test_changed_release_during_validation_is_rejected(self):
        load = data.load

        def change_after_read(folder):
            rows = load(folder)
            (folder / "train.jsonl").write_text("changed\n")
            return rows

        with patch.object(data, "load", side_effect=change_after_read):
            with self.assertRaisesRegex(data.DataError, "changed during validation"):
                release.load_verified(self.folder)

    def test_matching_digest_cannot_bypass_group_checks(self):
        path = self.folder / "validation.jsonl"
        path.write_text(path.read_text().replace("group-validation", "group-train"))
        with patch.object(release, "DIGEST", data.digest(self.folder)):
            with self.assertRaisesRegex(data.DataError, "same split group"):
                release.load_verified(self.folder)

    def test_legacy_examples_are_valid_for_loader_but_incompatible_with_plain_chat_export(self):
        folder = Path(__file__).resolve().parents[1] / "examples"
        with patch.object(release, "DIGEST", data.digest(folder)):
            with self.assertRaisesRegex(data.DataError, "plain question"):
                release.export(folder)


if __name__ == "__main__":
    unittest.main()
