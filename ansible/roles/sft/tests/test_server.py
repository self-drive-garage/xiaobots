import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROLE / "files"), str(ROLE / "tests")]
import server
import small
import train


class ServerTest(unittest.TestCase):
    """The live comparison, with an endpoint that answers from the same miniature model."""

    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.base, cls.run_folder = small.write_deepseek(folder / "base"), folder / "run"
        shutil.copytree(ROLE / "examples", cls.run_folder / "data")
        (cls.run_folder / "settings.json").write_text(json.dumps({"model": "deepseek", "model_path": str(cls.base), "max_tokens": 16384, "reserve_gib": 0}))
        with redirect_stdout(StringIO()):
            train.prepare(cls.run_folder)
        Model, Chat = train.parts_of("deepseek")
        cls.chat = Chat(cls.base)
        cls.model = Model(cls.base, cls.chat.tokenizer, ["cpu"])
        (folder / "key").write_text("secret\n")

    def answer(self, path, body):
        """What SGLang returns for the two requests."""
        if path == "/v1/tokenize":
            return {"tokens": self.chat.ids(body["messages"], body.get("tools"), body["chat_template_kwargs"]["thinking"])}
        ids, start = body["input_ids"], body["logprob_start_len"]
        with torch.no_grad():
            losses = self.model.losses(torch.tensor([ids]), torch.tensor([ids])).tolist()
        scored = [[None, ids[0], None]] + [[-loss, token, None] for loss, token in zip(losses, ids[1:])]
        return {"meta_info": {"input_token_logprobs": scored[start:]}}

    def compare(self, answer=None, served=None):
        container = json.dumps([{"Mounts": [{"Source": "/x", "Destination": "/cache"}, {"Source": served or str(self.base), "Destination": "/model"}]}])
        (self.run_folder / "reference.json").unlink(missing_ok=True)
        output = StringIO()
        with mock.patch.object(server, "connect", lambda address, key: answer or self.answer), redirect_stdout(output), \
                mock.patch.object(server.subprocess, "run", return_value=SimpleNamespace(stdout=container)):
            server.main(self.run_folder, "http://127.0.0.1:8000", self.run_folder.with_name("key"))
        return output.getvalue()

    def test_the_reference_is_what_training_computes(self):
        self.assertIn("scored 2 answers", self.compare())
        samples, reference = (json.loads((self.run_folder / f"{name}.json").read_text()) for name in ("samples", "reference"))
        self.assertEqual([len(r["losses"]) for r in reference], [train.learned(samples["validation"][r["sample"]]) for r in reference])
        self.assertLess(train.gap_to_server(self.model, samples, reference), 1e-3)

    def test_another_prompt_is_refused(self):
        def answer(path, body):
            result = self.answer(path, body)
            return {"tokens": result["tokens"][:3] + [77] + result["tokens"][4:]} if path == "/v1/tokenize" else result
        with self.assertRaisesRegex(SystemExit, r"train.jsonl line 1: the endpoint builds another prompt .* the first 3 agree"):
            self.compare(answer)

    def test_a_shifted_answer_is_refused(self):
        def answer(path, body):
            result = self.answer(path, body)
            if path == "/generate":
                result["meta_info"]["input_token_logprobs"].pop()
            return result
        with self.assertRaisesRegex(SystemExit, "did not score the tokens it was given"):
            self.compare(answer)

    def test_a_served_candidate_is_no_reference(self):
        self.assertIn("no reference", self.compare(served="/srv/deepseek/training/older/merged"))
        self.assertFalse((self.run_folder / "reference.json").exists())


if __name__ == "__main__":
    unittest.main()
