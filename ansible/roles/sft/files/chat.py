"""Turn a shared example into tokens with the chat encoder that each checkpoint ships."""
import copy
import importlib.util
import sys
from pathlib import Path

from data import learned

IGNORE = -100


def tokenizer(path, **options):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True, **options)


class DeepSeekChat:
    end_token = "<｜end▁of▁sentence｜>"

    def __init__(self, path):
        spec = importlib.util.spec_from_file_location("deepseek_encoding", Path(path) / "encoding/encoding.py")
        self.encoding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoding)
        self.tokenizer = tokenizer(path)
        self.end = self.tokenizer.convert_tokens_to_ids(self.end_token)

    def ids(self, messages, tools, thinking):
        """Encode a conversation. It ends with the assistant header unless an assistant spoke last."""
        messages = copy.deepcopy(messages)
        if tools:
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = tools
        prompt = self.encoding.encode_messages(messages, thinking_mode="thinking" if thinking else "chat")
        return self.encoding.tokenize_prompt(prompt, self.tokenizer)


class QwenChat:
    end_token = "<|im_end|>"

    def __init__(self, path):
        self.tokenizer = tokenizer(path, trust_remote_code=True)
        module = sys.modules[type(self.tokenizer).__module__]
        self.encoder = module.Qwen4ChatEncoder(self.tokenizer)
        self.end = self.tokenizer.convert_tokens_to_ids(self.end_token)

    def ids(self, messages, tools, thinking):
        """Encode a conversation. It ends with the assistant header unless an assistant spoke last."""
        return self.encoder.render_tokens(messages, tools, reasoning_effort="high" if thinking else "off",
                                          add_generation_prompt=messages[-1]["role"] != "assistant")


def encode(chat, row, limit):
    """Return the token sequences to learn from one example.

    Each learned turn is encoded behind exactly the prompt the server would build for it, and only the
    turn itself and its end token carry labels. Turns share a sequence for as long as the chat format
    keeps their history unchanged. DeepSeek drops old reasoning, for example, which starts a new one.
    """
    turns = learned(row)
    thinking = any("reasoning_content" in turn for turn in turns.values())
    messages = [{key: value for key, value in message.items() if key != "learn"} for message in row["messages"]]
    sequences = []
    for position in turns:
        prompt = chat.ids(messages[:position], row.get("tools"), thinking)
        ids = chat.ids(messages[:position + 1], row.get("tools"), thinking)
        ids = ids[:len(ids) - ids[::-1].index(chat.end)]
        if ids[:len(prompt)] != prompt or len(ids) == len(prompt):
            raise ValueError(f"message {position + 1} does not continue its own prompt")
        if len(ids) > limit:
            raise ValueError(f"message {position + 1} ends at token {len(ids)}, over the limit of {limit}")
        last = sequences[-1] if sequences else None
        if last is None or prompt[:len(last["ids"])] != last["ids"]:
            last = {"ids": [], "labels": [], "turns": []}
            sequences.append(last)
        last["labels"] += [IGNORE] * (len(prompt) - len(last["ids"])) + ids[len(prompt):]
        last["ids"] = ids
        last["turns"].append([position, len(prompt)])
    return sequences
