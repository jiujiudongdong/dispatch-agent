# Changelog

本文件记录项目的真实变更历史（与 Git 提交对应）。

## [0.2.0-alpha.1] - 2026-12-21

- 新增浏览器拍照录像、静帧识别、合成名单人工核验。
- 新增单份 PDF/DOCX 离线查原文、操作问答与中台事件。
- 修复相邻编号去空格后误拼，保留候选边界。
- 增加合成编号图、操作 PDF、独立启动与验证脚本。
- 整理能力边界、验证记录和独立安装说明。真实模型效果未验证。

## [0.1.0] - 2026-12-16

首个公开版本（开发版，尚未接入真实业务数据与生产模型服务）。

### Added

- **工程骨架**：`agentkit/`（数据中台 + 评测中台）、`app/`（Agent）、`api/`、`demo/`、`tests/`、`scripts/`；
  `RunConfig` 全量参数注入、`RunResult`/`RetrievalResult` 结果对象、`TraceLogger` 结构化日志、
  SQLite 封装 `get_db()`、业务化异常体系。
- **数据中台**：
  - `parser.py`：PDF/DOCX 解析，去页眉页脚/水印/空白页，表格独立抽取 + 摘要；
  - `chunker.py`：父子分块（800/200/50 token），标题层级切分，表格独立成块，编号入 `nums`；
  - `tagger.py`：四维打标（层级/行业/时间/类型），规则优先、未命中标 `other`；
  - `quality.py`：三维质量打分（完整度/规范度/时效性），低于阈值标记 `rejected` 不阻断入库；
  - `indexer.py`：批量向量化写入 Qdrant 本地模式，payload 带 tenant/index_version/nums/parent_id；
  - `version.py`：`vYYYYMMDD_HHMM` 版本生成、激活、回滚（SQLite 落盘）；
  - `retriever.py`：混合召回（向量 + 编号精确匹配，RRF 融合）、标签过滤、租户隔离、no_match 兜底。
- **评测中台**：`cases.py`（JSON/Excel 用例导入）、`runner.py`（独立 trace_id / 失败隔离 / 断点续跑 / QPS 限流）、
  `metrics.py`（六项指标）、`report.py`（Markdown 报告 + BadCase 四层归因）、`gate.py`（质量门禁 CLI）。
- **Agent 本体**：六个外置版本化提示词模板；七个节点（rewrite/intent/retrieve/generate/verify/fallback/human）；
  LangGraph 编排（条件路由、`recursion_limit=12`、SQLite checkpointer、高风险 interrupt 人工确认）。
- **API / Demo / CI**：FastAPI 三接口（/ingest、/chat SSE、/eval/run）与统一错误结构；
  单页 demo（内嵌 CSS/JS）；GitHub Actions（ruff + pytest + gitleaks）。
- **文档**：`docs/CONVENTIONS.md`、`docs/metrics.md`、`docs/pitfalls.md`（十条真实踩坑）、`docs/adr/`（5 篇架构决策）。
- **测试**：155 个 pytest 用例（解析/分块/打标/质量/索引/检索/评测/编排/API），覆盖率 91%。

### Known Limitations

- 未接入真实模型进行端到端质量评测；README 中指标为合成用例 + Fake LLM 冒烟数字。
- `.doc`（旧格式）不支持，需先另存为 `.docx`。
- 生产替换（Postgres / Qdrant 服务端 / vLLM）仅预留接口，未做部署验证。
