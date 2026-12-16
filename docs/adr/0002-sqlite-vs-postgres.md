# ADR-002: 为什么本地用 SQLite 而不是 Postgres

## 状态

已接受

## 背景

关系库承担两类数据：索引版本管理（`index_versions` 表）与工作流 checkpoint。
本地开发要求"克隆仓库后不加任何中间件就能跑"。

## 决策

本地默认 SQLite（`data/app.db`），通过 `agentkit/common/db.py` 的 `get_db()` 统一封装；
生产替换 Postgres 时保持 `get_db()` 上下文管理器接口不变，仅替换内部实现。

## 后果

- 好：零安装、单文件、事务语义够用；测试里用 `tmp_path` 即可隔离。
- 好：LangGraph 有官方 `SqliteSaver`，checkpoint 直接落盘。
- 坏：并发写入受限（WAL 模式下单写多读）；生产多实例必须换 Postgres，且 `get_db()` 需要异步化改造（已留接口）。
- 约束：SQLite 连接不跨线程共享，checkpointer 需要 `check_same_thread=False`。
