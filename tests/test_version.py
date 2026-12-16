"""version 单元测试：SQLite 落在 tmp_path，时间源注入保证确定性。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from agentkit.common.config import RunConfig
from agentkit.common.errors import VersionError
from agentkit.data_platform.version import (
    activate_version,
    active_version,
    generate_version,
    list_versions,
    register_version,
    rollback_version,
)

_T0 = datetime(2026, 1, 1, 10, 0, 0)


def _cfg(tmp_path) -> RunConfig:
    return RunConfig(sqlite_path=str(tmp_path / "version.db"))


def _t(seconds: int) -> datetime:
    return _T0 + timedelta(seconds=seconds)


def test_generate_version_format():
    assert generate_version(datetime(2026, 12, 16, 9, 5)) == "v20261216_0905"


def test_register_and_list(tmp_path):
    cfg = _cfg(tmp_path)
    register_version("v20260101_1000", cfg, now=_t(0))
    register_version("v20260102_1000", cfg, now=_t(1))
    versions = [v.version for v in list_versions(cfg)]
    assert versions == ["v20260101_1000", "v20260102_1000"]


def test_duplicate_register_raises(tmp_path):
    cfg = _cfg(tmp_path)
    register_version("v1", cfg, now=_t(0))
    with pytest.raises(VersionError):
        register_version("v1", cfg, now=_t(1))


def test_activate_and_switch(tmp_path):
    cfg = _cfg(tmp_path)
    register_version("v1", cfg, now=_t(0))
    register_version("v2", cfg, now=_t(1))

    assert active_version(cfg) is None

    activate_version("v1", cfg, now=_t(2))
    assert active_version(cfg) == "v1"

    activate_version("v2", cfg, now=_t(3))
    assert active_version(cfg) == "v2"


def test_activate_unknown_raises(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(VersionError):
        activate_version("missing", cfg, now=_t(0))


def test_rollback_restores_previous(tmp_path):
    cfg = _cfg(tmp_path)
    register_version("v1", cfg, now=_t(0))
    register_version("v2", cfg, now=_t(1))

    activate_version("v1", cfg, now=_t(2))
    activate_version("v2", cfg, now=_t(3))
    assert active_version(cfg) == "v2"

    rolled = rollback_version(cfg, now=_t(4))
    assert rolled == "v1"
    assert active_version(cfg) == "v1"


def test_rollback_without_history_raises(tmp_path):
    cfg = _cfg(tmp_path)
    register_version("v1", cfg, now=_t(0))
    with pytest.raises(VersionError):
        rollback_version(cfg, now=_t(1))


def test_trace_id_propagates(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.trace_id = "trace-ver-001"
    with pytest.raises(VersionError) as ei:
        activate_version("missing", cfg, now=_t(0))
    assert ei.value.trace_id == "trace-ver-001"
