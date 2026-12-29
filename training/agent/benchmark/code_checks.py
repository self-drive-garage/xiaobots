"""Bind private executable results to the exact inputs used by the evaluator."""

import hashlib
import json
import re

from bench import HOSTS, sha

IMAGE = "python@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d"


def fingerprint(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def configuration(run, contracts, checker):
    return {
        "run": run.name,
        "image": IMAGE,
        "contracts_sha256": fingerprint(contracts),
        "checker_sha256": hashlib.sha256(checker.read_bytes()).hexdigest(),
    }


def submission(row):
    # Bind even an unfinished response to its state so a stale pass cannot count.
    return fingerprint({key: row[key] for key in ("model", "id", "prompt_sha256", "answer", "status")})


def protect_blinded(run, label, batch):
    """Allow incremental checks without invalidating existing review packets."""
    path = run / f"{label}-code.json"
    key_file = run / "key.json"
    if path.is_symlink() or key_file.is_symlink():
        raise ValueError("Unsafe code result or blinding key")
    if not path.exists() or not key_file.exists():
        return
    previous = json.loads(path.read_text())
    if previous == batch:
        return
    blinded = json.loads(key_file.read_text())
    models = HOSTS if label == "reference" else [label]
    frozen = {
        key for key in previous["results"]
        if any(f"{model}/knowledge-{key}" in blinded for model in models)
    }
    # All candidate checks depend on the entire reference calibration.
    if frozen and (
        label == "reference"
        or any(previous.get(k) != batch.get(k) for k in ("configuration", "calibration_sha256"))
        or any(
            previous[field][key] != batch[field].get(key)
            for key in frozen for field in ("inputs", "results")
        )
    ):
        raise ValueError(f"Cannot replace blinded executable results in {path.name}")


def valid_result(key, result):
    if not isinstance(result, dict) or result.get("id") != key:
        return False
    state = result.get("status")
    errors = result.get("errors", {})
    if (
        not isinstance(result.get("reason", ""), str)
        or not isinstance(result.get("multiple_blocks", False), bool)
        or not isinstance(errors, dict)
        or not all(isinstance(value, str) for value in errors.values())
    ):
        return False
    if state == "review":
        return bool(result.get("reason"))
    if state == "fail" and result.get("reason") == "resource limit":
        return True
    total, passed = result.get("total"), result.get("passed")
    if type(total) is not int or type(passed) is not int or not 0 <= passed <= total or not total:
        return False
    if state == "pass":
        return passed == total and not result.get("errors")
    return state == "fail" and passed < total


def load_results(run, label, config, keys):
    path = run / f"{label}-code.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or unsafe {label} executable results")
    obj = json.loads(path.read_text())
    if (
        not isinstance(obj, dict)
        or obj.get("configuration") != config
        or not isinstance(obj.get("results"), dict)
        or obj["results"].keys() != keys
        or not isinstance(obj.get("inputs"), dict)
        or obj["inputs"].keys() != keys
    ):
        raise ValueError(f"Stale or invalid {label} executable results")
    return obj


def calibration(run, config, keys, reference=None):
    obj = load_results(run, "reference", config, keys)
    if not re.fullmatch("[0-9a-f]{64}", str(obj.get("dataset", ""))) or any(
        not valid_result(k, obj["results"][k])
        or obj["results"][k]["status"] != "pass"
        or not re.fullmatch("[0-9a-f]{64}", str(obj["inputs"][k]))
        for k in keys
    ):
        raise ValueError("Incomplete or failed reference calibration")
    if reference is not None and (
        obj["dataset"] != reference["dataset"]
        or obj["inputs"] != {k: sha(a) for k, a in reference["answers"].items()}
    ):
        raise ValueError("Reference calibration differs from the pinned release")
    return obj


def candidate(run, model, reference):
    obj = load_results(run, model, reference["configuration"], reference["results"].keys())
    if obj.get("model") != HOSTS[model][1] or obj.get("calibration_sha256") != fingerprint(reference):
        raise ValueError(f"Stale model or reference calibration for {model}")
    return obj


def checked_result(obj, reference, key, row):
    result = obj["results"][key]
    if obj["inputs"][key] != submission(row):
        raise ValueError(f"Executable input changed for {row['id']}")
    if row["status"] != "complete":
        if result != {"id": key, "status": "no_answer"}:
            raise ValueError(f"Unexpected executable result for unfinished {row['id']}")
    elif not valid_result(key, result) or (
        "total" in result and result["total"] != reference["results"][key]["total"]
    ):
        raise ValueError(f"Invalid executable result for {row['id']}")
    return result
