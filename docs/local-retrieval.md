# 上传文档的智能检索与问答

主应用直接读取已激活的 Qdrant 快照，不依赖 8016 或 8017 实验服务。默认配置仍使用 Ollama 向量接口。启用本地增强模式时，需要以下额外准备。

## 环境

使用 Python 3.12，从仓库根目录执行。模型下载只有首次准备时需要联网。BGE 加载仅使用本机缓存，重排模型的 ONNX 权重及分词器在加载前校验 SHA-256。

```powershell
python -m pip install -e ".[retrieval,dev]"
python retrieval-lab/agentic/download.py
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"
$env:LOCAL_RETRIEVAL="true"
$env:QDRANT_PATH="data/local-demo-index"
$env:SQLITE_PATH="data/local-demo.db"
python -m scripts.start
```

### Mac / Linux 首次运行

使用 Python 3.12，从项目根目录执行。先安装并启动本机 Ollama；复制的 .env 已指定本轮文本模型与结构化输出。准备命令需要联网下载模型，下载完成后再启动工作台。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements/constraints-py312.txt -e ".[retrieval,ocr]"
cp .env.example .env
.venv/bin/python -m scripts.setup_models
.venv/bin/python retrieval-lab/agentic/download.py
.venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"
export LOCAL_RETRIEVAL=true
export QDRANT_PATH=data/local-demo-index
export SQLITE_PATH=data/local-demo.db
.venv/bin/python -m scripts.start
```

export 只对当前终端及其子进程生效；新终端重新启动时需再次设置这三个变量，或将值写入 .env。首次运行需通过文档页面导入完整资料，克隆仓库不会自带已激活索引。Mac 命令根据项目依赖和入口整理，本轮真实模型耗时记录来自 Windows CPU，尚未完成 Mac 全链路实测。

若检索已返回来源，但问答提示核验失败，请保留模型标签、非敏感配置和原始 JSON 响应排查。citations 为空、越界或有歧义时会被拒绝，这是来源约束生效，不应删除校验使未核验答案通过。工作台中的“只检索原文”可先验证资料与索引；它不验证生成模型是否正常。先读 [功能与结果解释](first-look.md) 再做完整模型测试。

重排模型默认为 `retrieval-lab/agentic/models` 中的量化多语言 MiniLM，可通过 `RERANK_DIR` 指定现有目录。切换后端时应使用独立目录和数据库并重新导入资料。请使用本机单进程服务，原型的活跃版本指针由整个数据库共享。查询工作台只读 default 租户。不要把租户参数当作身份认证。

## 使用方法

1. 在 [文档与评测](http://127.0.0.1:8012/demo/) 同时选取 `retrieval-lab/知识库` 下的 20 个合成 DOCX，保持 default 租户，等待入库完成。每批为一个完整快照，未选中的旧文档不会出现在新快照。单个文件最多 10 MiB，每批最多 20 份、50 MiB，主文件名不能重复。解析或索引失败不会激活半成品。历史版本及未激活的中间索引仍占用磁盘。
2. 在 [现场工作台](http://127.0.0.1:8012/) 选择「规范问答 → 已入库资料 · 只检索原文」，输入「XR01503 的处理方法是什么？另外，XR05504 描述了什么限制？」。展开候选可以核对文件、编号段落、分块及版本。再查询 XR99999 验证缺失编号处理。此模式无需生成模型。
3. 使用生成式问答时，先运行本机 Ollama，并执行 `python -m scripts.setup_models`。复制 .env.example 中的模型配置：`MODEL_NAME=qwen3:4b-instruct-2507-q4_K_M` 负责意图和回答生成，`VERIFY_MODEL_NAME=qwen3:4b-instruct-2507-q4_K_M` 保留最终核验；`RETRIEVAL_FIRST=true` 在空检索时直接兜底，`COMPACT_GENERATION=true` 限制结构化输出长度。开启 `BATCH_GENERATION=true` 合并子问生成，`BRIEF_VERIFICATION=true` 使用经正反例校准的简短核验模板。需同时开启 `STRUCTURED_OUTPUT=true`，使用温度 0。文本链路使用同一模型减少切换，完整核验仍有 CPU 开销，尚未达到 5 秒目标。本轮口语检索与问答见[逐题报告](operation/README.md)。此前的对比与失败实验见[跨文件问答实测](cross-file-qa.md)。[上一轮响应优化](qa-latency.md)保留旧配置记录。
4. 开发者可向 `POST /chat` 发送 `{"mode":"search","question":"XR01503 如何处理？"}`，将 mode 改为 chat 可启用 LangGraph。SSE 先回传已完成节点的耗时。风险检查通过后回传 evidence 事件，标记为候选原文，供用户在等待期间查阅；核验完成前不返回中间答案。done 事件含 evidence、trace_id 和 generation 中的真实模型调用、token 与加载耗时。本地检索还返回 parts、missing 和 retrieval_steps。没有足够依据时返回 no_match，模型或核验失败但有候选时返回 evidence_only，高风险判断返回 pending_review。

## 实现范围

- 原问题按规则拆成最多五个部分。筛选租户与快照后，读取最多 5000 个分块，缓存最近一份快照的向量和词频。编号开头的独立案例保留原始段落边界，长段落仍可拆分。普通合并段落没有确切页码时只给分块位置。
- 每个子问计算 BGE 余弦相似度和 BM25，再用加权 RRF 融合。显式编号优先，时长作为辅助线索。首轮重排最多 12 段，低置信度时最多补查接下来的 12 段。按子问题轮流选取，合计最多五段。模型打分与关键词约束属于启发式过滤，无法保证事实充分。
- 本地模式保留用户原问，跳过额外改写。单问直接使用原问生成。多问时，批量模式用一次结构化调用生成全部子答复，每个任务有独立的引用与原文片段枚举。服务检查所有子答复齐全、引用归属和片段编号，再按原问核验合并结果。禁用批量模式时，逐子问生成并将局部引用映射回全局段落序号。任何子问缺少有效答案或引用时，回退到候选原文。服务只接受能唯一映射到模型所见前五段的引用。只把选中段落送给核验模型，合并后的自检失败会重试一次。子问覆盖由检索归属推断，不能代替逐条事实判断。

## 主应用回归

运行 `python -m scripts.check_retrieval`，脚本读取仓库中的展开标注，访问 8012 的真实检索接口，输出到 `data/reports/search-{dev,final}.json`。先确认按上述步骤导入完整的合成资料。本次[逐题记录](search-regression.json)保留修改前后的快照和耗时。

|主应用检索|通用分块 942 段|编号独立分块 997 段|
|---|---:|---:|
|开发集严格 Recall@5|56.67%|68.89%|
|原留出集严格 Recall@5|54.44%|64.44%|
|原留出集等效 Recall@5|56.67%|66.67%|
|45 道有依据题找齐来源|23|28|
|5 道跨文件题找齐来源|0|1|
|5 道无依据题拒答|5|5|
|45 道有依据题被拒答|1|2|
|原留出集 HTTP P95|1508 ms|1413 ms|

按每道有依据题所需来源的命中比例取平均，候选取证据过滤后的前五段，每个分块只匹配一个目标组。等效口径接受组内替代来源。原留出集已多次使用，本次仅用于回归。两次运行同时存在分块和缓存差异，耗时受本机负载影响。历史独立实验用 997 段直接建向量，曾报告过滤前的检索召回率，两套数字不可直接比较。本表未评测生成答案准确率。


## 检索预热与引用错误

本地增强模式可设置 PRELOAD_RETRIEVAL=true。已有索引时，服务启动后在后台读取 default 租户快照，用短句预热 BGE 和重排器，不调用生成模型、不写入演示文档。首页显示进度，首次查询如果与预热重叠仍可能等待。未入库时跳过。新导入的版本按正常查询路径加载。

单题的本机结构化输出只允许本轮可见的来源编号，或者明确留空回答和引用。服务端独立检查来源唯一性、回答中的方括号编号和子问题覆盖。引用不完整可用一次重新生成机会，和内容核验共用重试上限。跨文件问答仍要求各子问题使用各自的证据，不自动拿第一段补引用。生成失败和证据不足时请查看页面说明及最终事件的 issue 字段。命中原文而生成未通过时，route 为 evidence_only，候选段落只在 evidence 中，citations 为空。

运行 python -m pytest -q tests/test_api.py tests/test_batched_answers.py 验证无引用、重试恢复、重试耗尽及空库处理。浏览器实测命令见 [跨文件评测](cross-file-qa.md)。

[本轮浏览器验收记录](workbench-check.json)使用预热后的本机检索与合成资料。一条跨文件问题约 3.28 秒显示候选来源、22.72 秒完成核验，另测缺失编号和转人工。该记录只用于核对运行流程，不能作为总体准确率或延迟分位数。

## 操作类短句漏检时的补检

在独立的测试索引中只导入 examples/reference.pdf，提问“完成录像后文件会保存吗？关页面前要注意什么？”。原先第二问没有通过向量和重排门槛，整题返回 no_match。改动后，检索器会对未命中、没有指定编号、符合动宾和时间结构的短句尝试一次语序调整，例如将“关页面前要注意什么”改写为“页面关闭前要注意什么”。补检只对该子问题生效，保留原提问供生成和核验使用。

页面检索过程的“调整语序补检”对应 rephrase 节点。补检最多重排 12 段，沿用向量和重排门槛。实测该 PDF 的同一段同时支持两问，返回来源 [1]，通过本机模型核验。原文要求手动保存文件并检查回放，关闭页面会丢失未下载的临时文件。该测试针对一份合成 PDF，不能代表所有文档。单份 PDF 的免模型查原文功能不运行上述问答流程。

[同一快照 50 题检索回归](action-regression.json)中，45 道有来源题的严格 Recall@5 为 64.44%，按等效来源为 66.67%，与改动前持平。严格口径找全 28 道，5 道无依据题均未返回候选。预热后的本机 HTTP 检索 P95 为 873 毫秒，受运行负载影响。这里仅评估检索，未逐题评估模型生成质量。该题集已经反复使用。

## 按资料选择检索用词

当 LOCAL_RETRIEVAL=true，VOCABULARY_PROFILE 默认设为 auto。系统使用当前租户和索引版本的分块词频。如果至少 8% 的分块命中“录像”“录制”“拍摄”“音轨”“静帧”中的某一个高频词，使用 recording 词表。低于此门槛使用 general。混合领域或过小的知识库可能误选，可设 VOCABULARY_PROFILE=general 并重启。每次检索的 snapshot 步骤会记录实际选择。

通用模式用标题、英文标识、连续中文短语和问题条件找到候选段落中的重点句。首批最多为 12 个局部窗口补算向量，重排可直接看到长段后面的句子。引用仍指向存储的原始分块。两种模式都保留相似度、重排、合同费用等条件检查，指定文号时仅在精确匹配的候选中查找。重新导入文档后，解析器会避免把换行后的容量、时间等数值当作章节标题。已有快照不会自动重分块。

## 短问题的案例摘答

使用仓库 .env.example 的本地增强配置，开启 LOCAL_RETRIEVAL、STRUCTURED_OUTPUT、RANKED_EXCERPTS、EXTRACTIVE_FIRST 和 BRIEF_VERIFICATION。工作台在模型设置中显示快速摘答状态。简短的单问或多问在各子问有独立首选来源且文段适合摘录时，用本机交叉编码器对连续三句的窗口排序，并保留相邻的部分例外条件。模型检查原问题、各子问题、来源与实际展示的文字。只有每问都有有效引用、内容与原句一致且全部核验通过才展示摘答。核验仍可能误判条件和答题完整性。

程序最多重试一次。多问摘录未通过时，若核验未通过的子问有遗漏的上下文、每份原文都很短，可扩大至对应整段并重新逐问核验。涉及适用范围判断或已展示完整段落的失败子问改走摘要重试。没有合适的窗口或需要综合比较时，沿用常规生成流程。再次不通过时只列出候选原文。候选原文不代表模型确认的结论。需要模型归纳时可在页面勾选「生成摘要」，或将 EXTRACTIVE_FIRST 设为 false 后重启。

RANKED_EXCERPTS 同时启用简短的结构化风险分类。显式风险规则优先执行，只有模型明确判为普通咨询时才放行。无法识别、超时或异常均转人工。将 RANKED_EXCERPTS 设为 false 后重启即可恢复原来的分类和生成流程。配置、模型、提示词、会话及证据变化会隔离已核验回答缓存。评测速率时使用 refresh=true。

[原始测量与适用边界](ranked/README.md) · [公开手册复现方法](business/README.md)
