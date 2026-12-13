"""Collect exactly the frozen condition B on a private GPU notebook."""
from pathlib import Path
import os
import subprocess
from time import perf_counter, time_ns
from unittest.mock import patch

from aca import models
from aca.collect import runtime, source_hash
from aca.cross_prompt import (
    PROTOCOL_SHA, STAGES, critical_runtime_differences, prompt_b, verify_protocol, verify_queries,
    verify_records,
)
from aca.metrics import exact_match, token_f1
from aca.storage import atomic_json, bind_manifest, fingerprint, load_records, read_json, record_path


def run(source, out):
    import torch

    os.environ.setdefault("HF_HOME", "/kaggle/temp/huggingface")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    protocol = verify_protocol(source / "protocol.json")
    archived = read_json(source / "archive_manifest.json")
    if (fingerprint(archived) != protocol["archive_manifest_fingerprint"]
        or source_hash() != archived["source_hash"]):
        raise ValueError("Original inference/scorer source or manifest differs from A")
    queries = read_json(source / "cohort.json")
    verify_queries(queries, protocol)
    anchor = read_json(source / "anchor.json")
    if anchor["query_hash"] != fingerprint(queries[0]):
        raise ValueError("Wrong QA compatibility anchor")

    current = runtime()
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    current.update(driver=driver, visible_gpu_count=torch.cuda.device_count(),
                   gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    mismatch = critical_runtime_differences(archived["runtime"], current)
    atomic_json(out / "runtime_preflight.json",
                {"archive": archived["runtime"], "condition_b": current, "critical_mismatches": mismatch})
    if mismatch:
        raise RuntimeError(f"Incompatible inference stack: {', '.join(mismatch)}")

    revisions, roles = archived["model_revisions"], archived["model_roles"]
    config = dict(protocol_sha256=PROTOCOL_SHA, cohort_fingerprint=fingerprint(queries),
                  archive_manifest_fingerprint=fingerprint(archived), runtime=current,
                  model_roles=roles, model_revisions=revisions, source_hash=source_hash(),
                  system_message=protocol["conditions"]["B"], max_new_tokens=archived["max_new_tokens"],
                  quantization=archived["quantization"], answer_stop=archived["answer_stop"])
    bind_manifest(out, "inference_manifest.json", config)
    config_hash = fingerprint(config)
    make_a = models.qa_messages
    first = queries[0]
    for role in STAGES:
        missing = [q for q in queries if not record_path(out, role, q).exists()]
        if not missing:
            continue
        name = roles[role]
        start = perf_counter()
        model, tokenizer = models.load_model(name, revisions[name], archived["quantization"])
        load_seconds = perf_counter() - start
        torch.cuda.reset_peak_memory_stats()
        settings = dict(max_new_tokens=archived["max_new_tokens"], capture_features=role == "small",
                        answer_stop=archived["answer_stop"])
        info_path = out / "overhead" / f"{role}-{time_ns()}.json"
        try:
            a = models.generate_answer(model, tokenizer, first["question"], **settings)
            expected = anchor[role]
            info = dict(load_seconds=load_seconds, warmup_seconds=a["elapsed_seconds"],
                        input_tokens_equal=a["input_tokens"] == expected["input_tokens"],
                        output_tokens_equal=a["output_tokens"] == expected["output_tokens"],
                        prediction_equal=fingerprint(a["prediction"]) == expected["prediction_fingerprint"])
            atomic_json(info_path, info)
            if not info["input_tokens_equal"]:
                raise RuntimeError(f"Original prompt token count mismatch for {role}")
            print(f"{role} compatibility warm-up: {info}", flush=True)
            with patch.object(models, "qa_messages", lambda q: prompt_b(make_a, q, protocol["conditions"])):
                for number, query in enumerate(missing, len(queries) - len(missing) + 1):
                    result = models.generate_answer(model, tokenizer, query["question"], **settings)
                    result.pop("features")
                    result.update(correct=exact_match(result["prediction"], query["aliases"]),
                                  f1=token_f1(result["prediction"], query["aliases"]), id=query["id"],
                                  split=query["split"], model=name, query_hash=fingerprint(query),
                                  config_hash=config_hash)
                    atomic_json(record_path(out, role, query), result)
                    if number % 16 == 0:
                        print(f"{role}: saved {number}/{len(queries)}", flush=True)
            info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            info["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            atomic_json(info_path, info)
        finally:
            del model
            models.release_model(None)
    records = {role: load_records(out, role, queries) for role in STAGES}
    verify_records(queries, records, roles, config_hash)
    atomic_json(out / "collection_complete.json",
                dict(counts={role: len(rows) for role, rows in records.items()},
                     records_fingerprint=fingerprint(records), config_hash=config_hash))
    print("CROSS-PROMPT COLLECTION COMPLETE: 256 paired B answers", flush=True)


if __name__ == "__main__":
    run(Path(__file__).parent, Path("/kaggle/working/cross-prompt-results"))
