"""``auxiliary.max_concurrency`` reaches pre-existing configs.

The key is new capability default ON: configs created before it existed must
receive the serialized default (1) through the DEFAULT_CONFIG merge that the
migration path ends in — without the key ever needing to touch disk — and an
explicit user value (including the falsy disable ``0``) must survive.
"""

import os
from unittest.mock import patch

import hermes_yaml as yaml

_REPORT_KEYS = {"env_added", "config_added", "warnings"}


def _migrate_and_load(home, config):
    # Upstream made run_migrations pure (config=/effects= keyword-only); tests drive the
    # disk-backed path through the shared adapter, as upstream's own migration tests do.
    from tests.migration_helpers import run_migrations

    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
        run_migrations(53, {k: [] for k in _REPORT_KEYS}, quiet=True)
        from hermes_cli.config import load_config

        return load_config()


def test_existing_config_without_the_key_gets_the_serialized_default(tmp_path):
    cfg = _migrate_and_load(
        tmp_path / "legacy", {"_config_version": 53, "model": {"default": "some-model"}}
    )
    assert cfg["auxiliary"]["max_concurrency"] == 1


def test_explicit_user_value_survives(tmp_path):
    cfg = _migrate_and_load(
        tmp_path / "pinned",
        {"_config_version": 53, "auxiliary": {"max_concurrency": 3}},
    )
    assert cfg["auxiliary"]["max_concurrency"] == 3


def test_falsy_disable_value_survives_the_merge(tmp_path):
    # 0 = disabled must not be treated as "unset" and replaced by the default.
    cfg = _migrate_and_load(
        tmp_path / "off",
        {"_config_version": 53, "auxiliary": {"max_concurrency": 0}},
    )
    assert cfg["auxiliary"]["max_concurrency"] == 0
