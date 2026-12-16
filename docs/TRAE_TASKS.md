# dispatch-agent · Trae 执行手册

> 一个项目一份文件，7 段指令全部在这里。生成日期 2026-12-16。

## 使用规则（先读这三条，别跳）

1. **一次只执行一段。** 把该段整块（含第一行的模型/强度）复制进 Trae，不要一次贴多段。
2. **每段跑完必须先验收。** Trae 输出「验收硬指标」的真实结果，你逐条核对通过，才允许开始下一段。
3. **全程关闭 Auto，固定 Seed-Code**，不来回切模型。同一模块连续两次改不明白，才允许换 Seed-2.1-Pro-0915 或 DeepSeek-V4-Pro。

## 执行总表

| 段 | 内容 | 模型 | 强度 | 依赖 | 积分预估 |
|---|---|---|---|---|---|
| 1 | 改名 + 环境可跑 | Seed-Code | 高 | — | 30~50 |
| 2 | 数据中台 A：解析/分块/打标 | Seed-Code | 高 | 第1段 | 120~180 |
| 3 | 数据中台 B：质量/索引/检索/版本 | Seed-Code | 高 | 第2段 | 150~220 |
| 4 | 评测中台 A：用例/跑批/指标 | Seed-Code | 高 | 第3段 | 120~180 |
| 5 | 评测中台 B：报告/门禁/一致性 | Seed-Code | 高 | 第4段 | 80~120 |
| 6 | Agent 本体：提示词/节点/编排 | Seed-Code | 高 | 第3段 | 150~220 |
| 7 | API/Demo/CI/文档收尾 | Seed-Code | 高 | 第5、6段 | 120~180 |

合计约 770~1150 积分。

---

## 第 1 段 · 改名与环境可跑

```text
【模型：Seed-Code｜思考强度：高】

任务一：把顶层包 platform 改名为 agentkit，消除与 Python 标准库同名冲突。
已实测确认冲突：在项目根执行 python -c "import platform" 命中的是项目内 platform/__init__.py，会破坏 pytest 插件、setuptools 等依赖标准库的库；pyproject 的 packages.find 还会把顶层 platform 装进 site-packages 污染环境。

步骤，每步完成输出结果，我确认再下一步：
1. 全仓库检索 platform 作为包名/路径的位置，输出清单（文件+行号+上下文），此步不改
2. 目录重命名 platform/ → agentkit/
3. 替换所有 Python 导入与引用
4. 替换文档路径引用：README.md、docs/CONVENTIONS.md、docs/adr/*、各 __init__.py docstring
5. pyproject.toml 的 packages.find include 中 platform* → agentkit*
6. 检查 .pre-commit-config.yaml、.env.example、scripts/ 的遗留路径
7. 修两个已知问题：删除 dev 依赖里不存在的 gitleaks>=8.18（gitleaks 已由 pre-commit 提供）；[project.scripts] 的 dispatch-api = "api.main:app" 是错的（app 是 FastAPI 实例不可调用），改为正确的 uvicorn 启动入口或删除该节
8. 验证并输出：
   python -c "import platform; print(platform.__file__)"   必须指向 Python 安装目录标准库
   python -c "import agentkit; print(agentkit.__file__)"   必须指向本地 agentkit
   python -c "import agentkit.common.config"               不报错

任务二：把环境跑起来
1. 创建 .venv
2. pip install -e ".[dev]"
3. 复制 .env.example 为 .env
4. git init，首次提交信息写 "chore: 项目骨架与工程约定"
5. pre-commit install
6. 执行 pytest 与 ruff check .，输出真实结果（此时 0 个测试属正常，不要为了通过而编造测试）

禁止：改业务逻辑、改函数签名、新增功能、重排代码格式。
```

**验收硬指标**：`import platform` 指向标准库；`import agentkit` 指向本地；`.venv` 建成且依赖装完；git 有一次提交；pytest 与 ruff 的真实输出已贴出。

---

## 第 2 段 · 数据中台 A：解析 / 分块 / 打标

```text
【模型：Seed-Code｜思考强度：高】

按 docs/CONVENTIONS.md 实现 agentkit/data_platform，一次只做一个文件，写完我确认再下一个。

1. parser.py：PDF/Word 解析，去页眉页脚、空白页、水印；表格单独抽取并额外生成一行自然语言摘要；输出 ParsedDoc(text, blocks, tables, meta)
2. chunker.py：父子分块，父 800 / 子 200 / 重叠 50 token；按标题层级切，不按字数硬切；表格整表独立成块；输出 Chunk(chunk_id, parent_id, file, clause, text, nums)
3. tagger.py：四维标签（层级/行业/时间/类型）；规则关键词优先，抽不到标 other；文号、编号抽进 nums
4. scripts/gen_synthetic_data.py：生成 30 份合成规范文本（含章节号、条款号、表格），固定随机种子可复现，禁止写任何真实业务内容

硬性要求：
- 所有方法必须接受 RunConfig，禁止写死 top_k / threshold / 模型名
- 每模块配 tests/ 单元测试，用构造的合成文本，不依赖 Ollama / Qdrant 服务
- 异常不吞：记 trace_id 与原始异常，向上抛业务化异常

验收硬指标：pytest 全绿；对合成文档能正确切出父子关系；编号被抽进 nums；agentkit/data_platform 内 0 处硬编码检索参数。
```

**验收硬指标**：pytest 全绿；父子 chunk 关系正确；编号进 nums；无硬编码参数。

---

## 第 3 段 · 数据中台 B：质量 / 索引 / 检索 / 版本

```text
【模型：Seed-Code｜思考强度：高】

继续实现 agentkit/data_platform，一次一个文件。

1. quality.py：三维打分（完整度/规范度/时效性），低于 60 标记 rejected，不阻断入库但记录原因
2. indexer.py：批量向量化（Ollama embedding，从 RunConfig 读），批量 32~64 写入 Qdrant 本地模式；payload 带 tenant / index_version / nums / parent_id
3. version.py：index_version 生成（vYYYYMMDD_HHMM）与 active 版本切换、回滚
4. retriever.py：混合召回 = 向量 TopK + 关键词（文号/编号精确匹配），RRF 融合；支持标签前置过滤；最高分低于 RunConfig.threshold 时返回空并标记 no_match，禁止硬答

硬性要求：
- 测试用 Fake embedder（固定向量），不连真实 Ollama 与 Qdrant 服务
- 检索返回 RetrievalResult 列表，score 统一 0~1（见 CONVENTIONS 1.2）
- 多租户过滤必须生效，跨 tenant 不得召回

验收硬指标：pytest 全绿；按编号能召回正确 chunk；threshold 调到 0.99 时返回 no_match 而非硬答；切换 active 版本后同一查询结果随之变化，回滚后恢复。
```

**验收硬指标**：编号可召回；0.99 阈值走 no_match；版本切换与回滚生效；跨租户不串数据。

---

## 第 4 段 · 评测中台 A：用例 / 跑批 / 指标

```text
【模型：Seed-Code｜思考强度：高】

实现 agentkit/eval_platform，一次一个文件。

1. docs/metrics.md：六项指标定义与计算公式（Recall@K、Context Precision、引用正确率、幻觉率、拒答正确率、P95 时延），先写文档再写代码
2. cases.py：测试集管理，从 Excel/JSON 导入；字段 case_id、category、question、expected_answer、expected_sources、should_refuse；支持分类统计
3. runner.py：批量跑批调被测入口，每条独立 trace_id；失败隔离（单条异常不中断整批）；断点续跑（记录已完成 case_id）；可配 QPS 限流
4. metrics.py：按 docs/metrics.md 实现六项指标，幻觉率用规则 + 可选 LLM 两层判定

硬性要求：被测入口通过参数注入（callable），评测中台不直接依赖 app 具体实现，便于替换。

验收硬指标：pytest 全绿；对 30 条合成用例能跑完并输出六项指标数值；构造一条必失败用例被正确计入不通过清单。
```

**验收硬指标**：六项指标有数值；必失败用例被计数；被测入口可注入替换。

---

## 第 5 段 · 评测中台 B：报告 / 门禁 / 一致性

```text
【模型：Seed-Code｜思考强度：高】

完成 agentkit/eval_platform。

1. report.py：输出 Markdown 报告，含指标总表、分类指标、不通过用例清单；每条不通过必须标注卡在哪一层（召回为空 / 召回错 / 答案错 / 引用错）；报告头部记录本次 prompt_version 与 index_version
2. gate.py：阈值门禁，任一指标低于配置返回非 0 退出码，供 CI 使用
3. tests/test_eval_stability.py：同一测试集连跑 3 次，断言六项指标完全一致

硬性要求：若 3 次结果不一致，不要放宽断言或加容差，必须回到索引与生成链路找随机性来源（seed、并发顺序、时间戳），修完再跑。

验收硬指标：pytest 全绿；报告可读且每条 BadCase 有层级归因；把任一指标阈值调到 1.0，gate 返回非 0。
```

**验收硬指标**：报告有层级归因；3 次指标完全一致；门禁能返回非 0。

---

## 第 6 段 · Agent 本体：提示词 / 节点 / 编排

```text
【模型：Seed-Code｜思考强度：高】

实现 app/。业务话术与规则由我提供，你不要自行编写业务表述。

一、app/prompts/ 建六个模板文件：rewrite.md、intent.md、answer.md、verify.md、fallback.md、compress.md
每个文件头部写 version 字段，正文固定五段结构：角色定位 / 核心红线 / 回答规则 / 输出格式 / 兜底规则，使用 {{变量}} 占位符，业务内容留 TODO 由我填。

二、app/nodes/ 七个节点，每个独立文件、单职责：
1. rewrite_node：调 rewrite.md，失败降级用原问题
2. intent_node：调 intent.md，输出结构化 JSON，置信度 < 0.5 归 unknown
3. retrieve_node：调 agentkit.data_platform.retriever，返回空则置 route=fallback
4. generate_node：调 answer.md 生成答案与引用
5. verify_node：调 verify.md 自检，不通过重试一次，仍不通过降级为"仅返回引用原文"
6. fallback_node：固定兜底话术，不做生成
7. human_node：interrupt 暂停等待人工确认，高风险操作强制走这里

三、app/graph/：
agent_state.py：State 只放必要字段，history 用 Annotated[list, add]，必须有 retry_count
builder.py：建图与条件路由，compile 时设 recursion_limit=12
checkpointer.py：SQLite 落盘，thread_id 用业务会话 ID

硬性要求：
- 节点只返回增量 dict，禁止原地改嵌套对象、禁止 return state
- 每节点入口写结构化日志（trace_id、node、elapsed_ms、token_usage）
- 提示词一律从 prompts/*.md 读，禁止写在 py 里
- 测试用 Fake LLM，不在 CI 起真实模型

验收硬指标：pytest 全绿；用 Fake LLM 跑通 改写→召回→生成→自检 全链路并打印各节点耗时；断掉模型服务时走 fallback 而非抛 500；同一输入连跑 3 次输出一致。
```

**验收硬指标**：全链路可跑并打印节点耗时；模型挂了走 fallback；3 次输出一致。

---

## 第 7 段 · API / Demo / CI / 文档收尾

```text
【模型：Seed-Code｜思考强度：高】

一、api/main.py：FastAPI 三个接口
1. POST /ingest：上传文档入库，返回 index_version 与 chunk 数
2. POST /chat：SSE 流式问答，透传 trace_id
3. POST /eval/run：跑评测，返回报告路径与是否通过门禁
统一错误响应结构，异常转人话，禁止 500 透穿；每接口记录 trace_id。

二、demo：一个单页 HTML（内嵌 CSS/JS，不引 CDN），三个区域——上传区、问答区（流式渲染）、评测报告展示区

三、.github/workflows/ci.yml：pytest + ruff check + gitleaks，push 与 PR 触发

四、docs/
1. docs/adr/ 五篇：为什么选 Qdrant 不选 Milvus；为什么本地 SQLite 而非 Postgres；为什么父子分块；为什么做混合召回而非纯向量；为什么提示词外置版本化
2. docs/pitfalls.md 十条：每条写 现象 → 根因 → 改法，必须来自本项目真实踩坑，不确定的不要编

五、README：补"实测指标"表（用第 5 段跑出的真实数字）、补 demo 截图占位、补架构图与目录说明对齐

六、收尾验证并输出真实结果：
pytest --cov 覆盖率数字
ruff check .
grep -riE "接处警|警情|三一|树根|昌瑞" . --exclude-dir=.git --exclude-dir=.venv
git add -A && git commit

验收硬指标：CI 配置文件语法有效；grep 0 命中；README 里的指标数字与实际跑出的一致；pytest 全绿。
```

**验收硬指标**：grep 0 命中；README 指标与实测一致；CI 语法有效；pytest 全绿。

---

## 完工自检清单

- [ ] 第 1~7 段全部通过各自验收
- [ ] `python -c "import platform"` 指向标准库
- [ ] pytest 全绿，覆盖率 ≥ 80%
- [ ] 连续 3 次评测指标一致
- [ ] gitleaks 0 命中，业务关键词 grep 0 命中
- [ ] README 首屏能看懂，架构图正常渲染
- [ ] demo 能现场演示：上传 → 提问 → 带引用回答 → 跑评测出报告
