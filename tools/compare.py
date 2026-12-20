"""Compare serialized ONNX metrics. Does not load a model or access the network."""

import argparse
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "results/benchmark.json"


def compare(reference, observed, path):
    if isinstance(reference, dict) and isinstance(observed, dict):
        for key in sorted(reference.keys() | observed.keys()):
            where = f"{path}.{key}"
            if key not in reference or key not in observed:
                yield f"{where}: missing or extra field"
            else:
                yield from compare(reference[key], observed[key], where)
    elif reference != observed or type(reference) is not type(observed):
        yield f"{path}: expected {reference!r}, observed {observed!r}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    observed = json.loads(args.replay.read_text(encoding="utf-8"))
    failures = []
    print("Provider", observed.get("ort_provider"))
    for section in (
        "onnx_sha256",
        "onnx_bytes",
        "contract_ok",
        "splits",
        "open_set_stress",
    ):
        failures.extend(compare(reference[section], observed.get(section), section))
    if failures:
        print(*failures, sep="\n")
        raise SystemExit(f"{len(failures)} differences")
    print(
        "Model identity, contract, split metrics and stress counts match. Timing excluded."
    )


if __name__ == "__main__":
    main()
