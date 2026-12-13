"""Frozen cross-prompt experiment bindings and privileged-policy diagnostics."""
from hashlib import sha256
from pathlib import Path

from .metrics import exact_match
from .storage import fingerprint, load_records, read_json

PROTOCOL_SHA = "d9078c0599a4eff78dff4db0cef4406371dab5f5714412b5a5522f21eed50a30"
STAGES = ("small", "strong")
REPORT_FIELDS = ("query_hash", "prediction", "correct", "output_tokens", "input_tokens", "hit_token_limit")
CRITICAL_PACKAGES = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "safetensors")


def verify_protocol(path):
    if sha256(Path(path).read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Frozen cross-prompt protocol checksum mismatch")
    return read_json(path)


def prompt_b(make_a, question, conditions):
    messages = make_a(question)
    if messages != [{"role": "system", "content": conditions["A"]},
                    {"role": "user", "content": f"Question: {question}"}]:
        raise ValueError("Ordinary QA prompt no longer matches condition A")
    return [dict(messages[0], content=conditions["B"]), messages[1]]


def verify_queries(queries, protocol):
    if (fingerprint(queries) != protocol["questions_fingerprint"]
        or len(queries) != protocol["cohort"]["size"]
        or any((q["source_split"], q["split"]) != ("train", "train") for q in queries)):
        raise ValueError("Only the frozen factorized-advantage holdback is eligible")


def archive_a(cache, methods, factorized_path, protocol):
    from .factorized_advantage import prepare_split

    if sha256(Path(factorized_path).read_bytes()).hexdigest() != protocol["factorized_protocol_sha256"]:
        raise ValueError("Unexpected factorized holdback definition")
    _, _, queries = prepare_split(cache, methods, read_json(factorized_path))
    verify_queries(queries, protocol)
    manifest = read_json(Path(cache) / "inference_manifest.json")
    if fingerprint(manifest) != protocol["archive_manifest_fingerprint"]:
        raise ValueError("Archive inference manifest changed")
    records = {role: load_records(cache, role, queries) for role in STAGES}
    verify_records(queries, records, manifest["model_roles"], fingerprint(manifest))
    qa_hash = fingerprint({role: [{key: row[key] for key in REPORT_FIELDS} for row in rows]
                           for role, rows in records.items()})
    if qa_hash != protocol["archive_answers_fingerprint"]:
        raise ValueError("Archived answers changed")
    return queries, manifest, records


def verify_records(queries, records, roles, config_hash):
    from math import isfinite

    for role, rows in records.items():
        for q, row in zip(queries, rows, strict=True):
            if (row["config_hash"] != config_hash or row["model"] != roles[role]
                or row["id"] != q["id"] or row["split"] != q["split"]
                or row["correct"] != exact_match(row["prediction"], q["aliases"])):
                raise ValueError(f"{role} record metadata or scorer mismatch")
            if not isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] <= 0:
                raise ValueError("Nonpositive/invalid service time")


def critical_runtime_differences(archived, current):
    keys = [k for k in ("gpu", "cuda") if archived[k] != current[k]]
    keys.extend(p for p in CRITICAL_PACKAGES if archived["packages"][p] != current["packages"][p])
    return keys
