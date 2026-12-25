import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file, save_file
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Install torch and safetensors to run SFT tests: {error}") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "files"))
from dataset import validate
from extract import examples, extract_row
from fit import fit


def worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", world_size=2, rank=rank, init_method=(root / "init").as_uri(),
    )
    try:
        fit(root / "base", root / str(rank), root / str(rank), torch.device("cpu"), 0, 1)
    finally:
        dist.destroy_process_group()


class SFTTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "messages.jsonl"
        self.data.write_text(''.join(json.dumps({"messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": answer}
        ]}) + "\n" for answer in ["bc", "d", "efg"]))

    def test_teacher_forcing_and_distribution(self):
        self.assertEqual(validate(self.data), hashlib.sha256(self.data.read_bytes()).hexdigest())
        def encode(messages):
            return [ord(c) for msg in messages for c in msg["content"]]
        self.assertEqual(list(examples(self.data, 0, 10, encode)),
                         [([97, 98], [98, 99]), ([97, 101, 102], [101, 102, 103])])
        self.assertEqual(list(examples(self.data, 1, 10, encode)), [([97], [100])])
        with self.assertRaises(ValueError):
            list(examples(self.data, 0, 2, encode))
        self.data.write_text('{"messages":[{"role":"user","content":"prompt only"}]}\n')
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_hidden_state_alignment_fails_closed(self):
        states = [[1., 0.], [0., 1.], [1., 0.]]
        result = {"meta_info": {"hidden_states": [states]}, "output_ids": [0]}
        engine = SimpleNamespace(generate=lambda **kw: result)
        head = torch.eye(2, dtype=torch.bfloat16)
        saved = extract_row(engine, [5, 6, 7], [1, 0], head)
        self.assertEqual(saved["x"].tolist(), states[-2:])
        result["output_ids"] = [1]
        with self.assertRaises(ValueError):
            extract_row(engine, [5, 6, 7], [1, 0], head)
        with self.assertRaises(ValueError):
            extract_row(engine, [5, 6, 7, 8], [1, 0], head)

    def test_distributed_uneven_batches_and_reload(self):
        model = self.root / "base"
        model.mkdir()
        filename = "head.safetensors"
        index = "model.safetensors.index.json"
        (model / index).write_text(json.dumps({"weight_map": {"head.weight": filename}}))
        save_file({"head.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
                   "norm.weight": torch.ones(4)}, model / filename)
        for rank in (0, 1):
            work = self.root / str(rank)
            work.mkdir()
            (work / "params.json").write_text(json.dumps({
                "epochs": 3, "learning_rate": 0.05, "adapter_rank": 2,
            }))
            for i in range(2-rank):
                save_file({"x": torch.ones(i+1, 4, dtype=torch.bfloat16),
                           "y": torch.full((i+1,), 3)}, work / f"{i}.safetensors")
        torch.multiprocessing.spawn(worker, args=(self.root,), nprocs=2)
        metrics = json.loads((self.root / "0/metrics.json").read_text())
        self.assertEqual(metrics, json.loads((self.root / "1/metrics.json").read_text()))
        self.assertEqual(metrics[0]["tokens"], 4)
        self.assertLess(metrics[-1]["loss"], metrics[0]["loss"])
        self.assertFalse((self.root / "0/merged").exists())
        merged = self.root / "1/merged"
        self.assertEqual((merged / index).resolve(), model / index)
        saved = load_file(merged / filename)
        adapter = load_file(self.root / "1/adapter.safetensors")
        self.assertTrue(torch.equal(saved["head.weight"], (adapter["B"] @ adapter["A"]).bfloat16()))
        self.assertTrue(torch.equal(saved["norm.weight"], torch.ones(4)))
        self.assertEqual(load_file(model / filename)["head.weight"].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
