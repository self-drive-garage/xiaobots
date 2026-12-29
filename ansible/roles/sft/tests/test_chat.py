import sys
import tempfile
import unittest
from pathlib import Path

ROLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROLE / "files"), str(ROLE / "tests")]
import chat
import data
import small

ROW = {"incident": "x", "messages": [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Is it on?"},
    {"role": "assistant", "content": "Yes.", "reasoning_content": "The light is green."},
    {"role": "user", "content": "Sure?"},
    {"role": "assistant", "content": "I guess.", "reasoning_content": "No idea.", "learn": False},
    {"role": "user", "content": "And now?"},
    {"role": "assistant", "content": "It is off.", "reasoning_content": "The light went out."},
]}


class ChatTest(unittest.TestCase):
    """Both models learn the same turns from the same examples, each in its own format."""

    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.chats = {"deepseek": chat.DeepSeekChat(small.write_deepseek(folder / "deepseek")), "qwen": chat.QwenChat(small.write_qwen(folder / "qwen"))}

    def parts(self, name, sequence):
        """The learned stretches of a sequence, as text."""
        learned, previous = [], chat.IGNORE
        for token, label in zip(sequence["ids"], sequence["labels"], strict=True):
            self.assertIn(label, (token, chat.IGNORE))
            if label != chat.IGNORE:
                learned.append([]) if previous == chat.IGNORE else None
                learned[-1].append(token)
            previous = label
        return [self.chats[name].tokenizer.decode(part) for part in learned]

    def test_only_learned_turns_carry_labels(self):
        first, last = "The light is green.</think>Yes.", "The light went out.</think>It is off."
        sequences = chat.encode(self.chats["qwen"], ROW, 1000)
        self.assertEqual([self.parts("qwen", s) for s in sequences], [[first + "<|im_end|>", last + "<|im_end|>"]])
        self.assertEqual([position for position, _ in sequences[0]["turns"]], [2, 6])
        sequences = chat.encode(self.chats["deepseek"], ROW, 1000)  # This format drops old reasoning, so the second turn has another history.
        end = chat.DeepSeekChat.end_token
        self.assertEqual([self.parts("deepseek", s) for s in sequences], [[first + end], [last + end]])
        self.assertNotIn("The light is green.", self.chats["deepseek"].tokenizer.decode(sequences[1]["ids"]))

    def test_the_published_examples_teach_both_models_the_same_answers(self):
        count = 0
        for rows in data.load(ROLE / "examples").values():
            for row in rows:
                wanted = [message["content"] for message in data.learned(row).values()]
                for name, encoder in self.chats.items():
                    learned = [part for s in chat.encode(encoder, row, 16384) for part in self.parts(name, s)]
                    self.assertEqual(len(learned), len(wanted))
                    for part, content in zip(learned, wanted):
                        self.assertIn(content, part)
                        self.assertTrue(part.endswith(encoder.end_token))
                        count += 1
        self.assertGreater(count, 16)

    def test_the_prompt_is_what_a_server_would_build(self):
        for name, encoder in self.chats.items():
            for sequence in chat.encode(encoder, ROW, 1000):
                for position, length in sequence["turns"]:
                    messages = [{k: v for k, v in m.items() if k != "learn"} for m in ROW["messages"][:position]]
                    self.assertEqual(sequence["ids"][:length], encoder.ids(messages, None, True), name)
                    self.assertEqual(sequence["labels"][length - 1], chat.IGNORE)
                    self.assertNotEqual(sequence["labels"][length], chat.IGNORE)


if __name__ == "__main__":
    unittest.main()
