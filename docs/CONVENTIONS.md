# 工程约定（CONVENTIONS）

> 本文档为所有后续代码的硬约束。违反即视为 bug。

---

## 一、可测性约定

### 1.1 配置注入（agentkit/common/config.py）

`RunConfig` 数据类承载运行时所有参数，**全部从环境变量或构造参数注入**。

- 禁止在任何函数体内写死 `top_k=5`、`temperature=0.7` 这类字面量。
- 新增字段必须：① 加到 `RunConfig` dataclass；② 在 `.env.example` 补一条示例；③ 在 `as_env_dict()` 中登记。
- 测试时可直接 `RunConfig(top_k=3, threshold=0.8)` 传参覆盖，无需 mock 环境变量。

### 1.2 结果对象（agentkit/common/result.py）

- `RunResult.answer` 可为 `None`，调用方必须判空。
- `RetrievalResult.score` 统一用 **0~1 float**，禁止混用距离/相似度。
- `RunResult` 兼容字符串接口：`str(result)` 返回 answer，`bool(result)` 判断 answer 非空。

### 1.3 结构化日志（agentkit/common/trace.py）

- 每条日志一行 JSON，固定字段：`trace_id, node, level, message, elapsed_ms, extra`。
- `trace_id` 从请求入口一路透传，不得在中间重新生成。
- 测试中通过 `TraceLogger(output=StringIO())` 捕获日志，无需 mock stdout。

### 1.4 数据库（agentkit/common/db.py）

- `get_db()` 返回上下文管理器，自动 commit / rollback / close。
- 生产环境替换为 Postgres 时，**保持 `get_db()` 这个函数名和上下文管理器接口不变**，内部实现换 asyncpg 即可。

---

## 二、本地轻量模式（默认路径）

> **不引入 Docker 作为默认路径**，默认跑在本机裸进程上。

| 组件 | 本地实现 | 生产替换 |
|------|----------|----------|
| 关系库 | SQLite（`data/app.db`） | Postgres |
| 向量库 | qdrant-client 本地模式（`data/qdrant/`） | Qdrant 服务端 |
| 模型 | Ollama + Qwen2.5-7B-Instruct（OpenAI 兼容接口） | vLLM / 自研推理服务 |

### 2.1 本地模式启动检查清单

```bash
# Ollama 已安装且模型已拉取
ollama --version
ollama list | grep qwen2.5

# 向量库路径可写
mkdir -p data/qdrant

# 关系库路径可写
touch data/app.db
```

### 2.2 生产替换步骤（接口不变）

1. `.env` 中把 `SQLITE_PATH` 改为 `POSTGRES_URL`（或新增，二选一保留）。
2. `agentkit/common/db.py` 内部把 `sqlite3` 换成 `asyncpg` / `psycopg`，`get_db()` 仍返回上下文管理器。
3. `qdrant-client` 初始化时把 `path=` 换成 `url=https://qdrant.prod.internal:6333`。
4. `OLLAMA_BASE_URL` 替换为 vLLM 的 OpenAI 兼容地址。
5. 以上 4 步完成后，**所有上层代码无需改动**。

---

## 三、命名与安全硬约束

1. 禁止写入任何真实业务资料、甲方名称、真实人员信息、内网地址、密钥。
2. 禁止生成任何真实业务专有词（甲方名称、业务场景词、人员信息等）作为目录名、类名、表名 —— 统一用中性的 `spec_qa` / `规范条文` 表述。
3. `.pre-commit-config.yaml` 中已启用 gitleaks，commit 前会自动扫描，**0 命中是门禁**。
4. 密钥一律走 `.env`，`.env` 已在 `.gitignore` 中排除。

---

## 四、测试约定

- 测试文件放 `tests/`，命名 `test_*.py`。
- 依赖 `pytest` + `pytest-cov`，覆盖率目标 ≥ 80%。
- `agentkit/common/*` 必须有单元测试（不依赖 Ollama / Qdrant 服务）。
- `app/nodes/*` 的测试用 `Fake LLM / Fake Retriever` 替身，禁止在 CI 中起真实模型服务。

---

## 五、架构决策记录（ADR）

重要决策写入 `docs/adr/`，命名 `YYYY-MM-DD-决策标题.md`。模板：

```markdown
# ADR-NNN: 决策标题

## 状态
提议 / 已接受 / 已废弃

## 背景
为什么需要做这个决策。

## 决策
我们决定……

## 后果
好的 / 坏的。
```
