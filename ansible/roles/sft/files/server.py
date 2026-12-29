"""Compare a prepared run with the live DeepSeek endpoint while it still serves.

    server.py RUN ADDRESS KEY_FILE

Every learned turn must follow exactly the tokens that the endpoint makes of the messages before it. The
endpoint's losses for a few answers go to reference.json. Training compares them with its own copy of the
model before it learns anything. This runs on the node itself, where root can read the key.
"""
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import data

ANSWERS = 4  # The endpoint scores this many of the shortest validation sequences.


def connect(address, key):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(path, body):
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        try:
            with opener.open(urllib.request.Request(address + path, json.dumps(body).encode(), headers), timeout=600) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise SystemExit(f"The endpoint refused {path}: {error.read().decode(errors='replace')[:1000]}") from None
        except urllib.error.URLError as error:
            raise SystemExit(f"The endpoint does not answer: {error.reason}") from None
    return ask


def compare_prompts(rows, samples, ask):
    """Return how many prompts were compared."""
    count = 0
    for split, sequences in samples.items():
        for sequence in sequences:
            row = rows[split][sequence["line"] - 1]
            messages = [{key: value for key, value in message.items() if key != "learn"} for message in row["messages"]]
            thinking = any("reasoning_content" in message for message in data.learned(row).values())
            for position, length in sequence["turns"]:
                request = {"messages": messages[:position], "chat_template_kwargs": {"thinking": thinking}}
                if row.get("tools"):
                    request["tools"] = row["tools"]
                theirs, mine = ask("/v1/tokenize", request)["tokens"], sequence["ids"][:length]
                if theirs != mine:
                    same = next((n for n, pair in enumerate(zip(theirs, mine)) if pair[0] != pair[1]), min(len(theirs), len(mine)))
                    raise SystemExit(f"{split}.jsonl line {sequence['line']}: the endpoint builds another prompt for message {position + 1}. "
                                     f"It has {len(theirs)} tokens, training has {len(mine)}, and the first {same} agree")
                count += 1
    return count


def reference_losses(samples, ask):
    """What the endpoint thinks of a few answers: the negative log-probability of every learned token."""
    reference = []
    for number in sorted(range(len(samples)), key=lambda n: len(samples[n]["ids"]))[:ANSWERS]:
        ids, labels = samples[number]["ids"], samples[number]["labels"]
        first = next(i for i, label in enumerate(labels) if label == ids[i])
        answer = ask("/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                                   "return_logprob": True, "logprob_start_len": first - 1})
        scored = answer["meta_info"]["input_token_logprobs"][first - len(ids):]
        if [token for _, token, *_ in scored] != ids[first:]:
            raise SystemExit("The endpoint did not score the tokens it was given")
        reference.append({"sample": number, "losses": [-value for (value, *_), label, token in zip(scored, labels[first:], ids[first:]) if label == token]})
    return reference


def main(run, address, key_file):
    run = Path(run)
    samples = json.loads((run / "samples.json").read_text())
    ask = connect(address, Path(key_file).read_text().strip())
    print(f"The endpoint builds the same tokens for all {compare_prompts(data.load(run / 'data'), samples, ask)} prompts")
    container = subprocess.run(["docker", "inspect", "deepseek-inference"], check=True, capture_output=True, text=True).stdout
    served = next(mount["Source"] for mount in json.loads(container)[0]["Mounts"] if mount["Destination"] == "/model")
    if served != json.loads((run / "settings.json").read_text())["model_path"]:
        print(f"The endpoint serves {served} and not the released model, so its losses are no reference")
        return
    reference = reference_losses(samples["validation"], ask)
    (run / "reference.json").write_text(json.dumps(reference))
    print(f"It scored {len(reference)} answers with {sum(len(r['losses']) for r in reference)} learned tokens for training to compare")


if __name__ == "__main__":
    main(*sys.argv[1:])
