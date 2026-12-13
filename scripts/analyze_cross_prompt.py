"""Verify archived and fresh predictions, then replay the frozen cross-prompt comparison."""
import argparse
from pathlib import Path

from aca.cross_prompt import (
    PROTOCOL_SHA, STAGES, archive_a, critical_runtime_differences, verify_protocol, verify_records,
)
from aca.cross_prompt_analysis import analyze, make_cohort
from aca.metrics import normalize_answer
from aca.storage import atomic_json, fingerprint, load_records, read_json


def validated_archive(cache, protocol):
    import numpy as np

    queries, archived, records = archive_a(cache, "results/qwen15_methods.json",
                                           "results/factorized_advantage/protocol.json", protocol)
    expected = protocol["cohort"]
    group_a = make_cohort(records)
    counts = np.bincount((group_a.small * 2 + group_a.strong).astype(int), minlength=4)
    keys = ("A_shared_failures", "A_rescues", "A_harms", "A_shared_successes")
    if list(counts) != [expected[k] for k in keys] or counts[:2].sum() != expected["A_small_errors"]:
        raise ValueError("Archived A state counts do not match the protocol")
    return queries, archived, records, group_a


def archive_validation(cache, protocol, out):
    queries, archived, _, group = validated_archive(cache, protocol)
    n = len(queries)
    rescues = int((group.delta == 1).sum())
    errors = int((group.small == 0).sum())
    identical = (rescues / n) * (1 - rescues / errors)
    atomic_json(out, dict(
        evidence="Archived A audit. The identical-outcome reference is analytical, not observed transfer.",
        protocol_sha256=PROTOCOL_SHA, n=n, A_small_errors=errors, A_rescues=rescues,
        A_harms=int((group.delta == -1).sum()),
        A_shared_failures=int(((group.small + group.strong) == 0).sum()),
        A_shared_successes=int(((group.small + group.strong) == 2).sum()),
        identical_outcome_reference=identical, expected_strong_calls=rescues,
        error_informed_probability=rescues / errors,
        historical_warm_seconds=float(group.small_time.sum() + group.strong_time.sum()),
        archive_runtime=archived["runtime"]))
    print(f"Identical-outcome reference: {100 * identical:.4f} pp")


def evaluate(cache, condition_b, protocol, out):
    queries, archived, a, group_a = validated_archive(cache, protocol)
    manifest = read_json(condition_b / "inference_manifest.json")
    keys = ("source_hash", "model_roles", "model_revisions", "quantization", "max_new_tokens", "answer_stop")
    bindings = dict(protocol_sha256=PROTOCOL_SHA, cohort_fingerprint=fingerprint(queries),
                    archive_manifest_fingerprint=fingerprint(archived), system_message=protocol["conditions"]["B"])
    bindings.update({k: archived[k] for k in keys})
    if any(manifest[k] != value for k, value in bindings.items()):
        raise ValueError("Condition B archive/protocol mismatch")
    if critical_runtime_differences(archived["runtime"], manifest["runtime"]):
        raise ValueError("Condition B critical inference version mismatch")
    b = {role: load_records(condition_b, role, queries) for role in STAGES}
    config_hash = fingerprint(manifest)
    verify_records(queries, b, archived["model_roles"], config_hash)
    stamp = read_json(condition_b / "collection_complete.json")
    if stamp != dict(counts={role: len(rows) for role, rows in b.items()},
                     records_fingerprint=fingerprint(b), config_hash=config_hash):
        raise ValueError("Mismatched or incomplete Condition B cache")
    report = analyze(group_a, make_cohort(b), protocol["primary"]["practical_threshold"])
    report.update(protocol_sha256=PROTOCOL_SHA, condition_b_config_fingerprint=config_hash,
                  condition_b_records_fingerprint=stamp["records_fingerprint"],
                  archived_runtime=archived["runtime"], condition_b_runtime=manifest["runtime"],
                  compatibility_warmups={stage: [read_json(p) for p in sorted(
                      (condition_b / "overhead").glob(f"{stage}-*.json"))] for stage in STAGES},
                  truncation={letter: {role: sum(r["hit_token_limit"] for r in rows)
                                       for role, rows in conditions.items()}
                              for letter, conditions in (("A", a), ("B", b))},
                  normalized_answer_changes={role: sum(normalize_answer(x["prediction"]) !=
                                                       normalize_answer(y["prediction"])
                                                       for x, y in zip(a[role], b[role])) for role in STAGES})
    atomic_json(out, report)
    print("Transfer:", report["primary"], "decision:", report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-cache", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--condition-b", type=Path)
    mode.add_argument("--archive-only", action="store_true")
    parser.add_argument("--protocol", type=Path, default=Path("results/cross_prompt/protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    protocol = verify_protocol(a.protocol)
    if a.archive_only:
        archive_validation(a.paired_cache, protocol, a.out)
    else:
        evaluate(a.paired_cache, a.condition_b, protocol, a.out)
