import pytest

from visionqc.data.splits import build_splits, _verify_no_leak


@pytest.fixture
def dataset(tmp_path):
    # Create a small dataset for testing the split logic.
    folders = {
        "train/good": 20,
        "test/good": 10,
        "test/crack": 10,
        "test/scratch": 10,
    }

    for folder, count in folders.items():
        directory = tmp_path / folder
        directory.mkdir(parents=True)

        for i in range(count):
            (directory / f"{i:03d}.png").touch()

    return tmp_path


def test_reproducible_splits(dataset):
    first = build_splits(dataset, seed=42)
    second = build_splits(dataset, seed=42)

    assert first == second


def test_no_test_leakage(dataset):
    splits = build_splits(dataset)["splits"]

    test_paths = {r["path"] for r in splits["test"]}

    for name in ("anomaly_fit", "sup_train", "sup_val"):
        paths = {r["path"] for r in splits[name]}
        assert test_paths.isdisjoint(paths)


def test_no_validation_leakage(dataset):
    splits = build_splits(dataset)["splits"]

    val_paths = {r["path"] for r in splits["sup_val"]}

    for name in ("anomaly_fit", "sup_train"):
        paths = {r["path"] for r in splits[name]}
        assert val_paths.isdisjoint(paths)


def test_anomaly_training_only_normal(dataset):
    splits = build_splits(dataset)["splits"]

    assert len(splits["anomaly_fit"]) >= 2

    for record in splits["anomaly_fit"]:
        assert record["label"] == "good"
        assert record["is_defect"] == 0


def test_class_distribution(dataset):
    splits = build_splits(dataset)["splits"]

    for name in ("sup_train", "sup_val", "test"):
        labels = {r["label"] for r in splits[name]}
        assert labels == {"good", "crack", "scratch"}


def test_invalid_holdout(dataset):
    with pytest.raises(ValueError):
        build_splits(dataset, holdout_frac=1.5)


def test_invalid_validation_fraction(dataset):
    with pytest.raises(ValueError):
        build_splits(dataset, val_frac=-0.1)


def test_leak_detection(dataset):
    manifest = build_splits(dataset)
    splits = manifest["splits"]

    # Intentionally introduce a leaked image.
    splits["sup_train"].append(splits["test"][0])

    with pytest.raises(AssertionError):
        _verify_no_leak(manifest)
