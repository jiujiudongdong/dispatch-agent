# dispatch-agent

**spec_qa 智能问答骨架 — 数据中台 + 评测中台 + LangGraph 编排，本地轻量可跑通，生产可平滑替换。**

## 架构总览

```mermaid
flowchart LR
    subgraph 数据中台 data_platform
        A[原始文档 PDF/DOCX] --> B[解析 parser]
        B --> C[父子分块 chunker]
        C --> D[四维打标 tagger]
        D --> Q[质量打分 quality]
        Q --> E[向量化 embedder]
        E --> F[(Qdrant 本地向量库)]
        V[版本管理 version] --> F
        R[混合召回 retriever<br/>向量+编号 RRF] --> F
    end

    subgraph 评测中台 eval_platform
        G[测试集 cases] --> H[跑批 runner]
        H --> I[六项指标 metrics]
        I --> J[报告 report]
        I --> K[门禁 gate]
        K --> L2[CI 非 0 退出码]
    end

    subgraph 应用层 app
        M[LangGraph 编排] --> N[七节点 nodes]
        N --> R
        N --> O[Ollama/Qwen2.5]
        P[提示词模板 prompts/*.md] --> N
    end

    subgraph API
        S[FastAPI /ingest /chat /eval/run] --> M
        T[demo 单页] --> S
    end

    style 数据中台 fill:#e1f5fe
    style 评测中台 fill:#fff3e0
    style 应用层 fill:#f3e5f5
```

## 实测指标

30 条合成用例离线冒烟（Fake LLM 确定性入口，验证评测链路可用；真实模型效果需接入 Ollama 后重跑）：

| 指标 | 数值 | 说明 |
|------|------|------|
| Recall@K | 96.55%（28/29） | 1 条必失败用例未命中 |
| Context Precision | 96.55% | |
| 引用正确率 | 96.55% | |
| 幻觉率 | 0.00% | 答案编号均在上下文内 |
| 拒答正确率 | 100%（30/30） | 含 1 条应拒答用例 |
| P95 时延 | 0 ms | Fake 入口亚毫秒级；真实模型需重新测量 |

> 数字对应 `tests/test_eval_pipeline.py` 同款数据集；重跑方式见 `docs/metrics.md` 口径。

## 快速开始

```bash
# 1. 安装依赖
pip install -e ".[dev]"

# 2. 复制环境变量并启动 Ollama（需本机已安装 Ollama）
cp .env.example .env && ollama pull qwen2.5:7b-instruct

# 3. 启动 API（含 demo：http://localhost:8000/demo ）
uvicorn api.main:app --reload --port 8000
```

### Demo 预览

> 截图占位：启动服务后访问 `http://localhost:8000/demo`，截图保存为 `docs/assets/demo.png` 并替换本节。
> demo 三区域：上传入库（/ingest）→ SSE 流式问答（/chat）→ 评测报告与门禁（/eval/run）。

> 生产环境替换：Postgres + Qdrant 服务端 + vLLM，接口不变，见 [docs/CONVENTIONS.md](docs/CONVENTIONS.md)。

## 目录结构

```
agentkit/
  data_platform/   # 解析·分块·打标·质量·索引·版本·混合召回
  eval_platform/   # 用例·跑批·六项指标·报告·门禁
  common/          # 配置·日志·异常·trace·RunResult·SQLite 封装
app/
  graph/           # LangGraph 编排（state / builder / checkpointer）
  nodes/           # 七个节点（rewrite/intent/retrieve/generate/verify/fallback/human）
  prompts/         # 六个提示词模板（v1，md，五段结构）
  llm.py           # LLM 抽象（Ollama OpenAI 兼容）
api/               # FastAPI 入口（/ingest /chat /eval/run）
demo/              # 单页演示（内嵌 CSS/JS，不引 CDN）
scripts/           # gen_synthetic_data.py（30 份合成规范）
tests/             # pytest（155 用例，含 API / 图 / 评测链路）
docs/
  CONVENTIONS.md   # 工程约定（可测性 / 本地轻量 / 命名安全）
  metrics.md       # 六项指标口径
  pitfalls.md      # 十条真实踩坑
  adr/             # 架构决策记录（5 篇）
.github/workflows/ci.yml   # pytest + ruff + gitleaks
data/              # 运行期数据（.gitignore 排除）
```
