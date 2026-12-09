from pathlib import Path

from mikan.data.clinc150 import load_records
from mikan.data.banking77 import make_splits
from mikan.eval.report import TaskConfig

REPO = Path(__file__).resolve().parents[1]


def _raw():
    pairs = lambda lab, n, tag: [[f"{tag} {lab} {i}", lab] for i in range(n)]
    return {
        "train": pairs("a", 20, "tr") + pairs("b", 20, "tr"),
        "val": pairs("a", 5, "va") + pairs("b", 5, "va"),
        "test": pairs("a", 3, "te") + pairs("b", 3, "te"),
        "oos_train": pairs("oos", 12, "tr"),
        "oos_val": pairs("oos", 4, "va"),
        "oos_test": pairs("oos", 5, "te"),
    }


def test_load_records_pools_train_val_and_keeps_test_whole():
    train, test = load_records(_raw())
    assert len(train) == 66 and len(test) == 11
    assert sum(r["label"] == "oos" for r in test) == 5
    assert len({r["id"] for r in train}) == len(train)


def test_oos_is_split_like_any_label():
    train, test = load_records(_raw())
    splits, stats = make_splits(train, test, seed=0, val_frac=0.1, fewshot_per_label=2)
    assert splits["golden"] == test and stats["train_leaked_into_test_removed"] == 0
    assert {r["label"] for r in splits["fewshot"]} == {"a", "b", "oos"}
    assert sum(len(splits[s]) for s in ("fewshot", "train", "val")) == len(train)


def test_clinc150_config_is_valid():
    cfg = TaskConfig.load(REPO / "tasks" / "clinc150.yaml")
    assert cfg.metric == "accuracy"
    assert cfg.labels_file == (REPO / "data" / "clinc150" / "labels.txt").resolve()


def test_prepare_records_oos_share_in_manifest(tmp_path):
    import json
    from mikan.data.clinc150 import prepare
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "data_full.json").write_text(json.dumps(_raw()), encoding="utf-8")  # present, so nothing is downloaded
    m = prepare(tmp_path, fewshot_per_label=2)
    assert m["golden_oos"] == {"n": 5, "share": round(5 / 11, 4)}
