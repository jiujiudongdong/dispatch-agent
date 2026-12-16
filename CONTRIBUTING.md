# 贡献指南（Contributing）

感谢关注本项目。提交代码前请阅读以下约定。

## 开发环境

```bash
pip install -e ".[dev]"
pre-commit install   # 可选：提交前自动执行 ruff + gitleaks
```

## 提交前自检

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

## 代码约定

- 工程约定见 [docs/CONVENTIONS.md](docs/CONVENTIONS.md)：
  - 运行时参数一律通过 `RunConfig` 注入，禁止在函数体写死检索参数；
  - 日志使用 `TraceLogger`（JSON 行，字段固定）；
  - 异常不吞：记录 trace_id 与原始异常后，抛业务化异常（`AgentKitError` 子类）；
  - 提示词只放在 `app/prompts/*.md`，禁止写进 Python 字符串。
- 测试不依赖外部服务：LLM / Embedding / 向量库通过参数注入替身（见 `tests/fakes.py`）。

## 数据安全红线（强制）

**禁止提交任何真实业务数据、个人信息、内部资料及敏感配置**，包括但不限于：

- 真实业务记录、内部制度文件、客户名称、单位名称；
- 真实人员姓名、手机号、身份证号、地址；
- 内网地址、内部接口、API Key、Token、密码、私钥；
- 含真实案例的提示词与测试数据。

演示数据必须使用 `scripts/gen_synthetic_data.py` 生成的合成数据。
CI 中的 gitleaks 会对提交做凭据扫描；违反上述约定的 PR 会被拒绝。

## 提交信息

建议使用 Conventional Commits 风格：`feat:` / `fix:` / `docs:` / `test:` / `chore:`。
