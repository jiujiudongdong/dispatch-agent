# dispatch-agent

**spec_qa 智能问答骨架 — 数据中台 + 评测中台 + LangGraph 编排，本地轻量可跑通，生产可平滑替换。**

## 架构总览

```mermaid
flowchart LR
    subgraph 数据中台 data_platform
        A[原始文档 PDF/DOCX] --> B[解析 parser]
        B --> C[分块 chunker]
        C --> D[打标 tagger]
        D --> E[向量化 embedder]
        E --> F[(Qdrant 本地向量库)]
    end

    subgraph 评测中台 eval_platform
        G[测试集 testset] --> H[运行 runner]
        H --> I[指标 metrics]
        I --> J[报告 report]
        J --> K[门禁 gate]
    end

    subgraph 应用层 app
        L[LangGraph 编排] --> M[nodes 节点]
        M --> F
        M --> N[(SQLite 关系库)]
        M --> O[Ollama/Qwen2.5]
    end

    subgraph API
        P[FastAPI] --> L
    end

    style 数据中台 fill:#e1f5fe
    style 评测中台 fill:#fff3e0
    style 应用层 fill:#f3e5f5
```

## 快速开始

```bash
# 1. 安装依赖
pip install -e ".[dev]"

# 2. 复制环境变量并启动 Ollama（需本机已安装 Ollama）
cp .env.example .env && ollama pull qwen2.5:7b-instruct

# 3. 启动 API
uvicorn api.main:app --reload --port 8000
```

> 生产环境替换：Postgres + Qdrant 服务端 + vLLM，接口不变，见 [docs/CONVENTIONS.md](docs/CONVENTIONS.md)。

## 目录结构

```
agentkit/
  data_platform/   # 解析·分块·打标·向量化·索引版本
  eval_platform/   # 测试集·指标·报告·门禁
  common/          # 配置·日志·异常·trace·RunResult
app/
  graph/           # LangGraph 编排
  nodes/           # 节点实现
  prompts/         # 提示词模板（带版本号文件）
api/               # FastAPI 入口
scripts/           # gen_synthetic_data.py 等
tests/             # pytest
docs/
  CONVENTIONS.md   # 工程约定
  adr/             # 架构决策记录
data/              # 运行期数据（.gitignore 排除）
```
