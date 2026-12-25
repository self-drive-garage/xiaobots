"""Controller-side validation uses only Python's standard library."""
import hashlib
import json
import sys


def rows(path, digest=None):
    with open(path, "rb") as stream:
        for n, line in enumerate(stream, 1):
            if digest is not None:
                digest.update(line)
            messages = json.loads(line)["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"Row {n}: expected a list of messages")
            for item in messages:
                if (not isinstance(item, dict) or set(item) != {"role", "content"}
                        or not isinstance(item["content"], str) or not item["content"].strip()):
                    raise ValueError(f"Row {n}: expected text-only role and content")
            roles = [m["role"] for m in messages]
            if roles[0] == "system":
                roles = roles[1:]
            if not roles or roles != ["user", "assistant"] * (len(roles) // 2):
                raise ValueError(f"Row {n}: expected user/assistant pairs after optional system")
            yield messages


def validate(path):
    digest = hashlib.sha256()
    if sum(1 for _ in rows(path, digest)) < 2:
        raise ValueError("Need at least two examples to train across both nodes")
    return digest.hexdigest()


if __name__ == "__main__":
    print(validate(sys.argv[1]))
