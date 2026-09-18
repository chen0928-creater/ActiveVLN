from dataclasses import asdict

from vlnce_server.env_config import VLNCEEnvConfig


def test_split_is_part_of_environment_and_cache_identity():
    train = VLNCEEnvConfig(data_source="r2r", split="train", episode_id=1137)
    val = VLNCEEnvConfig(
        data_source="r2r",
        split="val_unseen",
        episode_id=1137,
    )

    assert train.config_id() != val.config_id()
    assert train.cache_key != val.cache_key


def test_split_survives_service_config_round_trip():
    original = VLNCEEnvConfig(
        data_source="r2r",
        split="val_unseen",
        episode_id=1137,
    )
    restored = VLNCEEnvConfig(**asdict(original))

    assert restored.split == "val_unseen"
    assert restored.config_id() == original.config_id()
    assert restored.cache_key == original.cache_key
