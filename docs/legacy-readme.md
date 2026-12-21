# 历史版本说明

以下内容记录 0.1.0 时期的设计与演示，功能状态和数字仅供历史参考。当前版本请查看仓库首页与 docs/platform.md。

# Dispatch Agent | 接处警现场记录与规范问答

[现场工作台](http://127.0.0.1:8012/) · [数据中台、评测中台、安全风控中台](../docs/platform.md) · [中台运行记录](http://127.0.0.1:8012/platform)

面向政府现场人员的 AR 浏览器原型。在确定眼镜型号前，以浏览器相机验证拍照、短视频记录、编号人工核验和规范问答。仅用于本机合成数据演示。未连接公安业务系统，也未完成硬件适配、授权身份认证、正式取证或设备可靠性验证。

<p align="center">
  <a href="https://github.com/jiujiudongdong/dispatch-agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/jiujiudongdong/dispatch-agent/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1.x-ff6b6b">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

## 试用现场工作台

在本项目目录安装 Python 3.11+ 和项目依赖后执行以下命令。服务启动后打开 [现场工作台](http://127.0.0.1:8012/)，推荐桌面版 Chrome 或 Edge。

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8012 --no-proxy-headers --no-access-log
```

1. **现场记录**　点击「开启相机」再授权，可拍照或录像。默认静音，麦克风单独勾选。预览和录像最高 720p，每段最长 60 秒。拍摄后在「本次采集」保存照片或录像，设备异常断开时，请保存并核查已生成的片段。关闭页面会丢失未下载的文件。
2. **线索核验**　也可直接导入一张合成图片。点击「识别当前照片」，选择候选，对照原件逐字核验，确认本次授权后提交。可直接手填合成人员编号 P-TEST 或示例车牌 京A12345。精确命中仅提示人工复核，未命中也不能排除风险。系统不做人脸识别、行为推断或自动处置。
3. **规范问答**　四个操作问题可离线回答。选择「单份文件查原文」还能离线检索 PDF 文字版或 DOCX 的正文。输入空格分隔的关键词，查看匹配段落和出处。基于知识库的生成式问答需要先配置对话和向量模型，再在 [文档与评测](http://127.0.0.1:8012/demo/) 导入允许使用的规范材料。无可靠依据时给出提示，照片和录像不会自动附到问题中。
4. **运行记录**　「中台记录」可查采集摘要、识别与核验结果。正式使用前还需要人员和设备鉴权、授权范围控制、受控存储与留存策略，以及可验证的完整性和交接记录。

Windows 识别依赖系统 OCR 语言包。其他系统可安装可选依赖 `.[ocr]`。可选视觉增强只对当前静帧提供版面观察，使用本机 Ollama，和名单匹配相互独立。名单格式、数据边界与各接口见 [中台说明](../docs/platform.md)。

---

## 1. 规范问答的背景与应用场景

规范类文档（标准、办法、细则、规程）存在三个典型痛点：

1. **检索难**：条款分散、编号引用频繁（`GB/T 19001-2016`、`3.2.1`），纯向量检索对字面编号不敏感；
2. **回答难**：答案必须挂在可核查的条文与编号上，不能自由发挥；
3. **验证难**：改了检索或提示词，效果变好还是变坏缺乏量化依据。

本项目以「接处警业务规范问答」为设想场景（**演示数据全部为合成**），实现完整链路：
文档入库 → 清洗分块 → 向量化索引 → 混合召回 → LangGraph 多节点问答 → 六项指标自动评测 → 质量门禁。

---

## 2. 核心功能

| 功能 | 实现方式 | 状态 |
|------|----------|------|
| 浏览器采集 | getUserMedia、MediaRecorder、本机保存、浏览器申报 SHA-256 摘要 | 原型 |
| 人员编号 / 车牌 | 静帧 OCR、手动更正、人工确认、授权名单精确比对 | 原型 |
| PDF / DOCX 解析 | `pypdf` + `python-docx`，去页眉页脚/水印/空白页，表格独立抽取并生成摘要 | ✅ 已实现 |
| 父子分块 | 父块 ~800 token 按标题层级切；子块 ~200 token 句边界切，重叠 50 token；表格整表成块 | ✅ 已实现 |
| 四维打标 | 层级/行业/时间/类型，规则关键词优先，未命中标 `other`；文号编号入 `nums` | ✅ 已实现 |
| 质量打分 | 完整度/规范度/时效性三维加权，低于阈值标 `rejected`（不阻断入库，记录原因） | ✅ 已实现 |
| 向量索引 | Ollama embedding + Qdrant 本地模式，批量写入，payload 带 tenant/版本/标签 | ✅ 已实现 |
| 索引版本 | `vYYYYMMDD_HHMM` 生成、激活、回滚（SQLite 落盘） | ✅ 已实现 |
| 混合召回 | 向量 TopK + 编号精确匹配，RRF 融合；标签过滤、租户隔离、阈值 no_match 兜底 | ✅ 已实现 |
| Agent 编排 | LangGraph 七节点 + 条件路由 + 循环重试 + 高风险人工确认（interrupt） | ✅ 已实现 |
| 状态持久化 | SQLite checkpointer，`thread_id` 绑定业务会话 | ✅ 已实现 |
| 提示词管理 | 六个外置 md 模板（version 头 + 五段结构 + `{{变量}}`），加载时校验版本 | ✅ 已实现 |
| 自动化评测 | JSON/Excel 用例导入、跑批（独立 trace/失败隔离/续跑/QPS）、六项指标、Markdown 报告、门禁 CLI | ✅ 已实现 |
| API / Demo | FastAPI 三接口（/ingest、/chat SSE、/eval/run）+ 单页 demo | ✅ 已实现 |
| 接入真实模型做端到端质量评测 | 需本地 Ollama + embedding 模型 | 🧩 实验性（见「已知限制」） |
| Postgres / Qdrant 服务端 / vLLM 生产部署 | 接口已预留，未做部署验证 | 📋 计划 |

---

## 3. 项目效果展示

> 截图取自仓库内 `demo/index.html`（单页静态 Demo；本地启动后访问 `http://127.0.0.1:8012/demo` 即为同一页面，含上传入库 / SSE 流式问答 / 评测报告三个区域）。
> 页面中展示的问答内容与评测数值为 **Mock 合成数据**，仅用于呈现界面结构，**非真实模型输出**；所有示例文档均为脚本生成的虚构规范文本。

![demo-overview](../docs/images/demo-overview.png)

---

## 4. 核心技术亮点

- **可测性优先的工程约定**：所有运行参数经 `RunConfig` 注入；LLM / Embedding / 向量库全部可参数注入替身，CI 不依赖任何外部服务。
- **父子分块**：检索用小粒度子块（精度），回答可回带父块（完整），解决"块太大语义稀释、块太小上下文断裂"。
- **混合召回**：向量路 + 编号精确路，RRF 融合排序；分数语义保持余弦相似度，`threshold` 仍决定"宁可不答"。
- **结构化日志**：每节点输出 JSON 行日志（trace_id / node / elapsed_ms / token_usage），跨服务可串联。
- **优雅降级**：改写失败降级原问题、意图失败归 `unknown`、生成失败走兜底、自检两次不通过降级为"仅返回引用原文"——模型不可用时**不抛 500**。
- **人工介入**：高风险意图在图中 `interrupt` 暂停，`Command(resume=...)` 恢复，checkpoint 落 SQLite。
- **评测闭环**：六项指标 + 分类指标 + BadCase 四层归因 + 阈值门禁（CI 非 0 退出码）+ 3 次运行指标严格一致。

---

## 5. 系统总体架构

```mermaid
flowchart LR
    subgraph 数据中台 agentkit.data_platform
        A[PDF/DOCX] --> B[parser 解析]
        B --> C[chunker 父子分块]
        C --> D[tagger 四维打标]
        D --> Q[quality 质量打分]
        Q --> E[embedder 向量化]
        E --> F[(Qdrant 本地向量库)]
        V[version 版本管理] --> F
        R[retriever 混合召回] --> F
    end

    subgraph 评测中台 agentkit.eval_platform
        G[cases 用例] --> H[runner 跑批]
        H --> I[metrics 六项指标]
        I --> J[report 报告]
        I --> K[gate 门禁]
    end

    subgraph 应用层 app
        M[LangGraph 编排] --> N[七节点]
        N --> R
        N --> O[Ollama / Qwen2.5]
        P[prompts/*.md 版本化提示词] --> N
    end

    S[FastAPI /ingest /chat /eval/run] --> M
    T[demo 单页] --> S
```

## 6. RAG 数据处理流程

```mermaid
flowchart TD
    A[文档输入 PDF/DOCX] --> B[解析: 去页眉页脚/水印/空白页]
    B --> C[表格抽取 + 自然语言摘要]
    B --> D[按标题层级分块]
    C --> D
    D --> E[父块 800 token]
    E --> F[子块 200 token / 重叠 50]
    F --> G[四维打标 + 编号抽取]
    G --> H[质量打分: rejected 记录原因, 不阻断]
    H --> I[批量向量化]
    I --> J[Qdrant 写入: tenant/index_version/nums/parent_id]
    J --> K[版本激活]
```

## 7. Agent 工作流程

```mermaid
flowchart TD
    S[用户问题] --> RW[rewrite 改写]
    RW --> IT[intent 意图+风险]
    IT -->|risk=high| HU[human 人工确认 interrupt]
    IT -->|normal| RE[retrieve 混合召回]
    RE -->|召回为空| FB[fallback 固定话术]
    RE -->|有召回| GE[generate 生成答案+引用]
    GE -->|生成失败| FB
    GE --> VF[verify 自检]
    VF -->|通过| END1[结束]
    VF -->|不通过 且 retry_count<1| GE
    VF -->|两次不通过| DEG[降级: 仅返回引用原文]
    DEG --> END1
    FB --> END1
    HU --> END2[等待人工恢复]
```

路由规则：`recursion_limit=12`；节点只返回增量 dict；每节点入口写结构化日志。

## 8. 数据处理模块设计

| 模块 | 职责 | 关键设计 |
|------|------|----------|
| `parser.py` | PDF/DOCX → `ParsedDoc(text, blocks, tables, meta)` | 跨页重复的边缘行判定页眉页脚；水印整行匹配；表格行聚类 + 摘要；异常包装 `ParseError` |
| `chunker.py` | `ParsedDoc` → `Chunk(chunk_id, parent_id, file, clause, text, nums)` | 标题层级优先、句边界次之、字符硬切兜底；表格独立成块；chunk_id 确定性生成 |
| `tagger.py` | 四维标签 + `nums` | 规则表按序 first-match；置信规则可审计；`TaggedChunk` 供索引入库 |
| `quality.py` | 三维质量分 + `rejected` 标记 | 权重 0.4/0.4/0.2；阈值来自 `RunConfig.quality_threshold` |
| `indexer.py` | 批量向量化 + 写 Qdrant | 批量大小来自配置；point id 用 `uuid5(tenant:version:chunk_id)` 幂等；父块默认只做上下文 |
| `version.py` | 版本生成/激活/回滚 | SQLite 表 `index_versions`；`activated_at` 最大者为 active |
| `retriever.py` | 混合召回 | RRF(k=60) 排序；tenant 强制过滤；低于阈值返回空列表 |

## 9. 知识检索与引用机制

- **召回**：`q → embedding → TopK` 与 `q 中文号/编号 → payload.nums 精确匹配` 两路并行；
- **融合**：RRF 决定排序，双路命中者排最前；返回分数取向量余弦（0~1），关键词-only 命中给固定基准分 0.6；
- **过滤**：tenant 强制、`index_version` 默认取当前 active 版本、支持 level/industry/type 等标签前置过滤；
- **引用**：生成阶段要求模型输出 `{"answer": ..., "citations": [...]}`；自检阶段核对编号是否可在上下文中找到出处；
- **不硬答**：最高分低于 `RunConfig.threshold`（默认 0.5）返回空列表，上层路由到 fallback。

## 10. 自动化评测体系

- **用例**：`EvalCase(case_id, category, question, expected_answer, expected_sources, should_refuse)`，支持 JSON / Excel 导入与分类统计；
- **跑批**：每条用例独立 trace_id；单条异常不中断整批；JSONL 断点续跑；QPS 限流；
- **六项指标**（口径见 [docs/metrics.md](../docs/metrics.md)）：Recall@K、Context Precision、引用正确率、幻觉率（规则 + 可选 LLM 两层）、拒答正确率、P95 时延；
- **报告**：Markdown 指标总表 + 分类指标 + BadCase 四层归因（召回为空 / 召回错 / 答案错 / 引用错）；
- **门禁**：`python -m agentkit.eval_platform.gate --metrics metrics.json --threshold recall_at_k=1.0`，未达标退出码 1，可直接用于 CI。

## 11. 技术栈与选型理由

| 技术 | 用途 | 选型理由（详见 docs/adr/） |
|------|------|---------------------------|
| FastAPI | API 层 | 类型化、SSE 支持好、与 Pydantic v2 集成 |
| LangGraph | Agent 编排 | 显式图状态、条件路由、interrupt 人工介入、checkpoint 持久化 |
| Qdrant（本地模式） | 向量库 | 本地零服务启动，生产切服务端接口不变（ADR-001） |
| SQLite | 关系库 / checkpointer | 单机零依赖，接口可替换 Postgres（ADR-002） |
| Ollama + Qwen2.5-7B-Instruct | 本地对话模型 | OpenAI 兼容接口，生产可换 vLLM |
| Ollama + nomic-embed-text | 本地 embedding | 同上，避免外部依赖 |
| pytest / ruff / gitleaks | 质量门禁 | 单测 + lint + 凭据扫描 |

## 12. 项目目录结构

```
agentkit/
  data_platform/   # 解析·分块·打标·质量·索引·版本·混合召回
  eval_platform/   # 用例·跑批·六项指标·报告·门禁
  common/          # 配置·日志·异常·trace·RunResult·SQLite 封装
app/
  graph/           # LangGraph 编排（state / builder / checkpointer）
  nodes/           # 七个节点：rewrite/intent/retrieve/generate/verify/fallback/human
  prompts/         # 六个提示词模板（v1，md，五段结构）
  llm.py           # LLM 抽象（Ollama OpenAI 兼容）
api/               # FastAPI（/ingest /chat /eval/run）
demo/              # 单页演示（内嵌 CSS/JS，不引 CDN）
scripts/           # gen_synthetic_data.py（30 份合成规范）
tests/             # pytest（含中台联调测试）
docs/
  CONVENTIONS.md   # 工程约定
  metrics.md       # 六项指标口径
  pitfalls.md      # 十条真实踩坑
  adr/             # 架构决策记录 5 篇
.github/workflows/ci.yml
data/              # 运行期数据（gitignore）
```

## 13. 快速开始

### 13.1 环境要求

- Python 3.11+（开发验证于 3.12）
- [Ollama](https://ollama.com/)（本地模型服务，可先跳过，未安装时问答自动走兜底话术）

### 13.2 安装依赖

```powershell
# Windows PowerShell
git clone https://github.com/jiujiudongdong/dispatch-agent.git
cd dispatch-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

```bash
# Linux / macOS
git clone https://github.com/jiujiudongdong/dispatch-agent.git
cd dispatch-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 13.3 配置环境变量与模型

```powershell
Copy-Item .env.example .env   # Linux/macOS: cp .env.example .env
```

```bash
# 拉取本地模型（已有可跳过）
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

### 13.4 生成合成数据

```bash
python scripts/gen_synthetic_data.py --out data/synthetic --count 30 --seed 42
```

生成 30 份虚构规范 DOCX（含章节号/条款号/表格），固定种子可复现。

### 13.5 启动服务与 Demo

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8012 --no-proxy-headers
# Demo: http://127.0.0.1:8012/demo   API 文档: http://127.0.0.1:8012/docs
```

### 13.6 初始化知识库

通过接口上传合成文档入库（返回 `index_version` 与 chunk 数）：

```bash
curl -X POST http://127.0.0.1:8012/ingest \
  -F "file=@data/synthetic/spec_001.docx" \
  -F "tenant=default"
```

## 14. 环境变量说明

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | OpenAI 兼容接口地址（生产换 vLLM） |
| `MODEL_NAME` | `qwen2.5:7b-instruct` | 对话模型 |
| `EMBEDDING_MODEL` | `nomic-embed-text` | 向量模型 |
| `EMBED_BATCH_SIZE` | `32` | 向量化批量大小 |
| `LLM_TIMEOUT_S` | `60` | 单次模型调用超时（秒），超时即降级 |
| `QDRANT_PATH` | `data/qdrant` | 本地向量库目录（生产换服务端 URL） |
| `SQLITE_PATH` | `data/app.db` | 版本表与 checkpoint 数据库（生产换 Postgres） |
| `TOP_K` | `5` | 检索返回条数 |
| `THRESHOLD` | `0.5` | 相关性阈值，低于则 no_match |
| `TEMPERATURE` / `SEED` | `0.7` / `42` | 生成参数 |
| `PROMPT_VERSION` | `v1` | 提示词版本（与模板 version 校验） |
| `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `200` / `50` | 分块参数（token 估算） |
| `QUALITY_THRESHOLD` | `60` | 质量分阈值 |

## 15. API 调用示例

```bash
# SSE 流式问答（事件：node / answer / done / error）
curl -N -X POST http://127.0.0.1:8012/chat \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"查询 GB/T 98196-2019 的要求？\", \"session_id\": \"demo\"}"

# 跑评测（返回报告路径与门禁结果）
curl -X POST http://127.0.0.1:8012/eval/run \
  -H "Content-Type: application/json" \
  -d "{\"cases_path\": \"cases.json\"}"
```

统一错误结构（异常转人话，不透传堆栈）：

```json
{"error": {"message": "不支持的文件格式", "trace_id": "..."}}
```

评测文件放在 data/eval/ 中，详见[样例与门禁说明](../docs/platform.md)。

## 16. 示例问题

以下问题基于 `scripts/gen_synthetic_data.py` 生成的虚构文档，**不涉及任何真实业务内容**：

- 查询 GB/T 98196-2019 的要求？
- 示例参数文档中，参数 1 的取值范围是多少？
- 模拟流程规范对实施记录有何要求？
- （拒答示例）无法回答的问题 —— 系统应返回兜底话术而非编造答案。

## 17. 测试与评测结果

**历史基线（2026-12-16，中台改造前）**：

```
python -m pytest -q          → 155 passed, 0 failed, 0 skipped
python -m pytest --cov=...   → 覆盖率 91%（1901 statements / 170 missed）
ruff check（stdin 全量）      → 0 失败
ruff format --check（stdin）  → 63 文件全部已格式化
```

测试构成：单元测试（解析/分块/打标/质量/索引/检索/评测）+ Fake 替身 API 测试 + Fake LLM 图编排测试。
**未包含**真实模型集成测试（本机未安装 Ollama 模型）。

**评测冒烟（30 条合成用例，Fake LLM 确定性入口，仅验证评测链路可用）**：

| 指标 | 数值 |
|------|------|
| Recall@K | 96.55%（28/29 非拒答用例） |
| Context Precision | 96.55% |
| 引用正确率 | 96.55% |
| 幻觉率 | 0.00% |
| 拒答正确率 | 100%（30/30） |
| P95 时延 | 0 ms（Fake 入口亚毫秒级；真实模型需重新测量） |

> 上述数字**不代表**真实模型效果，仅证明评测链路与指标计算正确。接入真实模型后应重跑并更新本表。

## 18. 技术难点及解决方案

| 难点 | 解决方案 | 详见 |
|------|----------|------|
| 规则类知识必须"按条查" | 父子分块 + 编号入 payload，编号精确召回与向量召回 RRF 融合 | ADR-003 / ADR-004 |
| 阈值语义被融合分污染 | RRF 只排序，最终分数仍取向量余弦 | ADR-004、pitfalls #9 |
| 模型不可用时接口 500 | 各节点降级：改写→原问题、意图→unknown、生成→fallback、自检→引用原文；客户端 `max_retries=0` 快速失败 | pitfalls、`LLM_TIMEOUT_S` |
| 评测指标不可复现 | 跑批注入确定性时钟；3 次运行六项指标严格相等 | pitfalls #7 |
| 提示词迭代不可追溯 | 模板外置 md + version 头 + 报告记录 prompt_version | ADR-005 |
| 本机 lint 读取异常（E902） | 确认为本机安全代理拦截读（非编码问题），以 stdin 方式完成真实 lint；Linux CI 直接验证 | pitfalls #2/#3 |

## 19. 项目当前状态

- ✅ **已实现**：数据中台全链路、评测中台全链路、Agent 七节点与编排、安全风控中台、运行记录页、Demo 单页和 CI。
- 🧩 **实验性**：接入 Ollama 的真实模型问答（代码就绪，本机未验证模型效果）；demo 页面在无模型时的兜底演示。
- ❌ **未验证**：生产部署（Postgres / Qdrant 服务端 / vLLM）；大文档性能；多租户并发压测。
- 📋 **后续计划**：见 Roadmap。

## 20. 已知限制

1. 本机未安装 Ollama 模型，真实模型的问答质量、六项指标未经实测；README 指标为 Fake 冒烟数字。
2. `.doc`（旧格式）不支持，请先另存为 `.docx`。
3. PDF 表格抽取为启发式（多空格分列），复杂版式表格可能漏抽。
4. 质量打分与打标为规则法，行业词表有限，需按业务词表扩展。
5. 评测分类指标中的 P95 受机器负载影响，仅适合同机比较。
6. 生产替换仅预留接口（`get_db()`、Qdrant client、OpenAI 兼容地址），未做部署验证。
7. 本机 Windows 安全代理会间歇拦截文件读取，导致 ruff 直读报 E902、docx 写后立即读偶发失败——已用 stdin lint 与测试重试规避，Linux CI 不受影响。

## 21. Roadmap

- [ ] 接入真实 Ollama 模型，跑一轮真实评测并更新指标表
- [ ] 评测集扩充（分类、易混淆编号、多跳问题）
- [ ] Postgres checkpointer 与 Qdrant 服务端适配验证
- [ ] 前端 demo 组件化（上传进度、引用展开、报告内嵌渲染）
- [ ] 文档增量更新与索引重建策略

## 22. 数据隐私及使用边界

- 本项目用于 AI Agent、RAG 知识库及自动化评测技术研究；**所有公开演示数据均为合成数据**，由
  `scripts/gen_synthetic_data.py` 生成，不含真实警情、真实个人信息、内部业务规范及实际业务系统访问能力。
- 仓库不包含任何真实单位名称、内网地址、凭据或未公开业务流程。
- 演示文案中的「接处警」仅作为场景背景说明，项目不连接、不模拟任何真实业务系统。
- 请勿将本项目用于处理未经授权的真实业务数据；生产使用前请完成数据合规评估。

## 23. License

[MIT](../LICENSE) © 2026 Dispatch Agent Contributors

---

相关文档：[工程约定](../docs/CONVENTIONS.md) · [指标口径](../docs/metrics.md) · [踩坑记录](../docs/pitfalls.md) · [架构决策](../docs/adr/) · [贡献指南](../CONTRIBUTING.md) · [安全策略](../SECURITY.md) · [变更日志](../CHANGELOG.md)
