"""Prepare CLINC150 (Larson et al., 2019, CC-BY-3.0): 150 intents plus ``oos``, as 151 labels.

    uv run python -m mikan.data.clinc150 --out data/clinc150

Outputs match ``mikan.data.banking77`` (labels.txt, fewshot/train/val/golden.jsonl, manifest.json).
Golden is the official test split: 4,500 in-scope items (30 per intent) and 1,000 ``oos`` items.
The official train and val splits (in-scope and ``oos``) are pooled and re-split by ``make_splits``.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from mikan.data.banking77 import _sha256, make_splits, write_jsonl

SOURCE = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
OOS = "oos"


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(SOURCE, headers={"User-Agent": "mikan-data"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())
    return dest


def load_records(raw: dict) -> tuple[list[dict], list[dict]]:
    """Return ``(train_pool, test)`` records from a parsed ``data_full.json``."""
    def recs(prefix: str, keys: tuple[str, ...]) -> list[dict]:
        pairs = [p for k in keys for p in raw[k]]
        return [{"id": f"{prefix}-{i:05d}", "text": t, "label": lab} for i, (t, lab) in enumerate(pairs)]

    return recs("train", ("train", "val", "oos_train", "oos_val")), recs("test", ("test", "oos_test"))


def prepare(out: Path, seed: int = 0, val_frac: float = 0.1, fewshot_per_label: int = 5) -> dict:
    path = download(out / "raw" / "data_full.json")
    train, test = load_records(json.loads(path.read_text(encoding="utf-8")))
    splits, stats = make_splits(train, test, seed, val_frac, fewshot_per_label)
    labels = sorted({r["label"] for r in train + test} - {OOS}) + [OOS]
    (out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
    n_oos = sum(r["label"] == OOS for r in splits["golden"])
    manifest = {
        "dataset": "clinc/oos-eval (data_full.json)",
        "license": "CC-BY-3.0",
        "sources": {"data_full": {"url": SOURCE, "sha256": _sha256(path)}},
        "seed": seed,
        "val_frac": val_frac,
        "fewshot_per_label": fewshot_per_label,
        "n_labels": len(labels),
        "counts": {name: len(rows) for name, rows in splits.items()},
        "golden_oos": {"n": n_oos, "share": round(n_oos / len(splits["golden"]), 4)},
        **stats,
        "files_sha256": {p.name: _sha256(p) for p in sorted(out.glob("*.jsonl")) + [out / "labels.txt"]},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Prepare CLINC150 splits")
    p.add_argument("--out", default="data/clinc150")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--fewshot-per-label", type=int, default=5)
    args = p.parse_args(argv)
    m = prepare(Path(args.out), args.seed, args.val_frac, args.fewshot_per_label)
    print(json.dumps({k: m[k] for k in ("counts", "train_leaked_into_test_removed", "train_duplicates_removed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
