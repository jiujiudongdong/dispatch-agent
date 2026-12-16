"""索引版本管理：生成 / 注册 / 激活 / 回滚（SQLite 落盘）。

规则（见 docs/TRAE_TASKS.md 第 3 段）：
- index_version 形如 vYYYYMMDD_HHMM
- active 版本 = 最近一次被激活的版本（activated_at 最大）
- 回滚 = 重新激活"上一次激活过的版本"（无历史则抛 VersionError）
- 时间源可注入（now 参数），保证测试确定性
- 异常不吞：先记 trace_id 与原始异常，再抛 VersionError
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from agentkit.common.config import RunConfig
from agentkit.common.db import get_db
from agentkit.common.errors import VersionError
from agentkit.common.trace import TraceLogger

_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_versions (
    version TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    activated_at TEXT
)
"""


@dataclass
class VersionInfo:
    version: str
    created_at: str
    activated_at: str | None = None


def generate_version(now: datetime | None = None) -> str:
    """生成 vYYYYMMDD_HHMM 格式的版本号。"""
    moment = now or datetime.now()
    return moment.strftime("v%Y%m%d_%H%M")


def _ensure_schema(conn) -> None:
    conn.execute(_SCHEMA)


def _to_info(row) -> VersionInfo:
    return VersionInfo(
        version=row["version"],
        created_at=row["created_at"],
        activated_at=row["activated_at"],
    )


def register_version(
    version: str,
    config: RunConfig,
    now: datetime | None = None,
) -> VersionInfo:
    """登记一个新版本（重复登记抛 VersionError）。"""
    logger = TraceLogger(trace_id=config.trace_id, node="version")
    created = (now or datetime.now()).isoformat(timespec="microseconds")
    try:
        with get_db(config.sqlite_path) as conn:
            _ensure_schema(conn)
            exists = conn.execute(
                "SELECT 1 FROM index_versions WHERE version = ?", (version,)
            ).fetchone()
            if exists:
                raise VersionError(f"版本已存在: {version}", trace_id=logger.trace_id)
            conn.execute(
                "INSERT INTO index_versions (version, created_at) VALUES (?, ?)",
                (version, created),
            )
    except VersionError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("register_version failed", version=version, error=repr(exc))
        raise VersionError(
            f"注册版本失败: {version}", trace_id=logger.trace_id, cause=exc
        ) from exc
    logger.info("version registered", version=version)
    return VersionInfo(version=version, created_at=created)


def activate_version(
    version: str,
    config: RunConfig,
    now: datetime | None = None,
) -> None:
    """激活指定版本（版本必须已注册）。"""
    logger = TraceLogger(trace_id=config.trace_id, node="version")
    stamp = (now or datetime.now()).isoformat(timespec="microseconds")
    try:
        with get_db(config.sqlite_path) as conn:
            _ensure_schema(conn)
            row = conn.execute(
                "SELECT 1 FROM index_versions WHERE version = ?", (version,)
            ).fetchone()
            if not row:
                raise VersionError(f"版本不存在: {version}", trace_id=logger.trace_id)
            conn.execute(
                "UPDATE index_versions SET activated_at = ? WHERE version = ?",
                (stamp, version),
            )
    except VersionError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("activate_version failed", version=version, error=repr(exc))
        raise VersionError(
            f"激活版本失败: {version}", trace_id=logger.trace_id, cause=exc
        ) from exc
    logger.info("version activated", version=version)


def active_version(config: RunConfig) -> str | None:
    """返回当前 active 版本；无激活历史返回 None。"""
    with get_db(config.sqlite_path) as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT version FROM index_versions "
            "WHERE activated_at IS NOT NULL "
            "ORDER BY activated_at DESC LIMIT 1"
        ).fetchone()
    return row["version"] if row else None


def rollback_version(
    config: RunConfig,
    now: datetime | None = None,
) -> str:
    """回滚到上一次激活过的版本，返回被激活的版本号。"""
    logger = TraceLogger(trace_id=config.trace_id, node="version")
    stamp = (now or datetime.now()).isoformat(timespec="microseconds")
    try:
        with get_db(config.sqlite_path) as conn:
            _ensure_schema(conn)
            rows = conn.execute(
                "SELECT version FROM index_versions "
                "WHERE activated_at IS NOT NULL "
                "ORDER BY activated_at DESC LIMIT 2"
            ).fetchall()
            if len(rows) < 2:
                raise VersionError("没有可回滚的历史版本", trace_id=logger.trace_id)
            target = rows[1]["version"]
            conn.execute(
                "UPDATE index_versions SET activated_at = ? WHERE version = ?",
                (stamp, target),
            )
    except VersionError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("rollback_version failed", error=repr(exc))
        raise VersionError("回滚版本失败", trace_id=logger.trace_id, cause=exc) from exc
    logger.info("version rolled back", version=target)
    return target


def list_versions(config: RunConfig) -> list[VersionInfo]:
    """按创建时间升序列出全部版本。"""
    with get_db(config.sqlite_path) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT version, created_at, activated_at FROM index_versions "
            "ORDER BY created_at ASC"
        ).fetchall()
    return [_to_info(r) for r in rows]
