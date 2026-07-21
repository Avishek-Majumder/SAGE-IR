from scripts.data.prepare_div2k_pilot import DIV2KPilotDataset


def test_val_dataset_loads_degradation_manifest_by_default():
    """Regression test: DIV2KPilotDataset's default manifest_dir must match
    where generate_div2k_manifests actually writes (manifests/), or the
    validation split silently falls back to un-seeded random crops and
    degradations -- breaking reproducibility and cross-selector comparability
    for every evaluation run.
    """
    dataset = DIV2KPilotDataset(["0010"], data_dir=None, crop_size=128, split="val")
    assert dataset.val_degs, (
        "val_degs is empty: the default manifest_dir does not point at the "
        "directory generate_div2k_manifests() actually writes to."
    )
    assert dataset.val_degs["0010"]["deg_type"] == "noise"


def test_val_dataset_getitem_is_deterministic_across_calls():
    dataset = DIV2KPilotDataset(["0010"], data_dir=None, crop_size=128, split="val")
    _, _, _, meta_a = dataset[0]
    _, _, _, meta_b = dataset[0]
    assert meta_a["seed"] == meta_b["seed"] == 42
    assert meta_a["deg_type"] == meta_b["deg_type"] == "noise"
