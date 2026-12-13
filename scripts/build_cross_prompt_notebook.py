"""Build the ready-to-upload private Kaggle notebook from the frozen holdback."""
import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from aca.cross_prompt import CRITICAL_PACKAGES, PROTOCOL_SHA, archive_a, verify_protocol
from aca.metrics import exact_match
from aca.storage import atomic_json, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def build(cache, out, owner):
    protocol_file = ROOT / "results/cross_prompt/protocol.json"
    protocol = verify_protocol(protocol_file)
    queries, archived, records = archive_a(cache, ROOT / "results/qwen15_methods.json",
                                            ROOT / "results/factorized_advantage/protocol.json", protocol)
    sentinel = {"query_hash": fingerprint(queries[0])}
    for model, rows in records.items():
        first = rows[0]
        if exact_match(first["prediction"], queries[0]["aliases"]) != first["correct"]:
            raise ValueError("Invalid archive anchor")
        sentinel[model] = dict(input_tokens=first["input_tokens"], output_tokens=first["output_tokens"],
                               prediction_fingerprint=fingerprint(first["prediction"]))
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        files = {f"aca/{name}.py": (ROOT / f"src/aca/{name}.py").read_bytes()
                 for name in ("__init__", "collect", "cross_prompt", "ic", "metrics", "models", "storage")}
        files.update({"cross_prompt_runner.py": (ROOT / "kaggle/cross_prompt_runner.py").read_bytes(),
                      "protocol.json": protocol_file.read_bytes(), "cohort.json": json.dumps(queries),
                      "archive_manifest.json": json.dumps(archived), "anchor.json": json.dumps(sentinel)})
        for name, value in files.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 12, 0, 0, 0)), value,
                             compress_type=zipfile.ZIP_DEFLATED)
    payload = buffer.getvalue()
    extract = f"""from pathlib import Path
import base64, hashlib, io, zipfile
source = Path('/kaggle/temp/cross-prompt-source')
source.mkdir(parents=True, exist_ok=True)
payload = base64.b64decode({b64encode(payload).decode()!r})
assert hashlib.sha256(payload).hexdigest() == {sha256(payload).hexdigest()!r}
zipfile.ZipFile(io.BytesIO(payload)).extractall(source)
print('Frozen protocol SHA-256:', {PROTOCOL_SHA!r})
"""
    pins = archived["runtime"]["packages"]
    install = f"""import importlib.metadata as md
import os, shutil, subprocess, sys
assert shutil.which('nvidia-smi'), 'Select a Tesla T4 GPU with Internet enabled'
def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

pins = { {n: pins[n] for n in CRITICAL_PACKAGES + ("numpy",)}!r}
pip = [sys.executable, '-m', 'pip', 'install']
if installed('torch') != pins['torch']:
    subprocess.check_call(pip + ['--extra-index-url', 'https://download.pytorch.org/whl/cu128',
                                 'torch==' + pins['torch']])
missing = [f'{{name}}=={{version}}' for name, version in pins.items()
           if name != 'torch' and installed(name) != version]
if missing:
    subprocess.check_call(pip + missing)
# The text-only run does not use torchvision. A base-image build for a
# different CUDA major version can break Transformers' optional image imports.
if installed('torchvision') is not None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchvision'])
subprocess.check_call([sys.executable, '-c',
                       'from transformers import Qwen2ForCausalLM; print("Qwen2 import preflight passed")'])
"""
    execution = """import os, subprocess, sys
subprocess.check_call([sys.executable, str(source / 'cross_prompt_runner.py')],
                      env=dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1'))
"""
    cells = [dict(id="description", cell_type="markdown", metadata={},
                  source=["# COMP4901B cross-prompt transfer\n",
                          "Private notebook. 256 paired Condition B answers. Enable Internet and T4 ×2.\n"])]
    for name, code in (("extract", extract), ("install", install), ("run", execution)):
        compile(code, name, "exec")
        cells.append(dict(id=name, cell_type="code", metadata={}, source=code.splitlines(keepends=True),
                          execution_count=None, outputs=[]))
    atomic_json(out / "cross-prompt.ipynb", dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}))
    atomic_json(out / "kernel-metadata.json", dict(
        id=f"{owner}/comp4901b-cross-prompt-transfer", title="COMP4901B Cross-Prompt Transfer",
        code_file="cross-prompt.ipynb", language="python", kernel_type="notebook", is_private=True,
        enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[]))
    print("Private notebook:", out / "cross-prompt.ipynb", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner", default="sushobhanrai")
    args = parser.parse_args()
    build(args.paired_cache, args.out, args.owner)
