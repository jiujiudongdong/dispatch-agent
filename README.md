# 文档规范问答 Agent

主要功能是把一组操作说明或规范文档变成可提问的知识库：输入问题，查看带引用的回答，再展开原文核对。仓库名为 dispatch-agent，原名“接处警现场辅助 Agent”。首页默认进入“规范问答”。

**第一次拿到项目：[功能说明与演示顺序](docs/first-look.md)。** 包含每个按钮的用途、测试资料、预期结果，以及“只展示原文”等降级状态的解释。启动后点 **查示例 PDF · 免模型** 即可查原文。要体验跨文件问答，请准备模型并导入资料，代码不包含本机数据库。

配套功能包括拍照录像、示例编号识别与人工核验，以及数据记录和评测。当前版本 **v0.2.0-alpha.1**，资料与名单为合成演示数据，尚未对接真实业务系统。

![规范问答与两份来源](docs/images/workbench.png)

[中台记录](http://127.0.0.1:8012/platform)可查看文档版本与质量、评测结果和风控审计。各模块随应用运行，使用本机存储。多组织权限和统一审计仍需另行建设。

## 严格评测 Harness

[多来源评测与实测门禁](docs/evidence-harness.md)支持等效来源组、来源找齐率、MRR、段落引用解析和逐题归因。真实模型验收保留了 CPU 延迟不达标的门禁结果。

## 上传资料后直接检索

[本地 BGE 与重排模型配置](docs/local-retrieval.md) · [主应用逐题回归记录](docs/search-regression.json)

「文档与评测」支持同时导入多份文档。「规范问答」提供两种查询方式。选择「只检索原文」可直接查看候选段落、来源和检索步骤，选择「已入库规范问答」会调用生成模型，核对引用后再返回答案。只有本地增强模式启用自动拆问、BM25 和重排。

## 问答响应优化

首页点击 **无编号跨文件问答**，直接体验拆问、分问题检索与逐问引用。新配置支持从不同资料逐问摘答并独立核验。[本轮 150 题开发集与 50 题回归](docs/operation/README.md)包含前五段召回、端到端耗时、完整引用以及仍未解决的案例。[上一版实测](docs/focused/README.md)保留了摘要问答的复现记录。

[历史跨文件召回、真实回答与缓存实测](docs/precision/README.md)记录此前版本的自然提问和带编号题表现。

[上一轮跨文件问答对比、失败实验与复现](docs/cross-file-qa.md)。一次批量生成保留每个子问的来源约束，文本链路使用专用 4B 模型减少切换。三类固定合成跨文件题共 6 次通过，原有跨文件题从约 53 秒降至约 32 秒。CPU 完整回答尚未达到 5 秒目标，范围与失败记录见报告。

[同题性能对比与逐节点证据](docs/qa-latency.md)。空检索跳过模型，有依据问题按节点选择生成与核验模型。候选原文提前展示，最终回答保留完整核验。实测报告同时保留未达到 5 秒延迟门禁的结果。

## 独立检索实验

[运行说明与评测口径](retrieval-lab/agentic/README.md) · [原始验收结果](retrieval-lab/agentic/final-report.json) · [规范查阅技能](skills/reference-review/SKILL.md)

独立实验包含 20 份合成文档、150 道开发题与 50 道原留出题。45 道可回答题的严格 Recall@5 从原问向量的 46.67% 提升至混合检索和重排后的 68.89%。二轮补检版本未进一步提升该指标，P95 从 903 ms 增至 1545 ms。克隆后打开 `retrieval-lab/agentic/二轮检索对照.html` 即可查看逐题证据和节点耗时，无需模型。

## OCR 与本地视觉

[模型准备和真实图片验收](docs/media-setup.md)。图片与扫描 PDF 可用 RapidOCR 直接识别，视觉增强使用本机 Qwen3-VL 2B。

## 容器启动

[部署与持久化说明](docs/container.md)。在仓库运行 docker compose up --build -d，可启动基础工作台。基础镜像包含 RapidOCR，增加 --profile models 可自动准备本地模型。

## 本地运行

推荐 Python 3.12。在本仓库根目录执行，独立虚拟环境避免与其他项目同名模块冲突。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/constraints-py312.txt -e ".[dev]"
.\.venv\Scripts\python.exe -m scripts.start
```

打开 [现场工作台](http://127.0.0.1:8012/)、[中台记录](http://127.0.0.1:8012/platform)、[文档与评测](http://127.0.0.1:8012/demo/) 或 [API 文档](http://127.0.0.1:8012/docs)。按 Ctrl+C 停止。

Linux/macOS 使用 `python3 -m venv .venv`，然后运行 `.venv/bin/python -m pip install -c requirements/constraints-py312.txt -e ".[dev]"` 和 `.venv/bin/python -m scripts.start`。位图 OCR 另需安装可选依赖 `.[ocr]`。其他基础交互无需 OCR，可选引擎需按平台验证。

## 不用模型也能试用

1. 切到“线索核验”，导入 [合成编号图片](examples/identifiers.png)。配置 RapidOCR 或 Windows 中文语言包后点击识别，选择 P-TEST 或京A12345，核对原件并确认后提交。也可直接手填示例编号。
2. 命中合成名单仅提示人工复核。输入 P-OTHER 查看未命中提示。勾选授权是原型交互，不能代替机构权限服务。
3. 点击“离线操作帮助”中的问题，或在“规范问答”切到“单份文件查原文”，上传 [合成操作说明](examples/reference.pdf)，输入“录像 保存”，查看原文与页码。
4. 允许摄像头后拍照、录像。默认静音、最高 720p、单段最多 60 秒。保存后检查回放，关闭页面前下载需要的文件。设备中断后保存已生成的片段。

推荐本机 Chrome/Edge。相机启动失败时可导入图片。Windows OCR 依赖系统相关语言包。AR 硬件、真实现场和长期录制可靠性尚未验证。

## 知识库问答

生成式问答使用本机 Ollama 的 OpenAI 兼容接口。复制 `.env.example` 为 `.env`，配置并部署 `MODEL_NAME`、`VERIFY_MODEL_NAME` 与 `EMBEDDING_MODEL` 对应模型后，通过文档页面导入合成 PDF/DOCX。未建库时直接提示缺少依据。

文档处理支持清洗、父子分块、向量检索、编号精确匹配和 RRF 融合。LangGraph 编排改写、意图、检索、生成、验证、兜底与人工节点。本机 BGE 与交叉编码器的回归结果见上方链接。生成质量尚未全面评测。基础采集、手填核验和单份文件查原文无需模型。

## 三类模块与评测 Harness

| 模块 | 当前范围 |
|---|---|
| 数据 | 文档质量、索引版本、采集摘要、候选数量 |
| 评测 | 用例加载、批量执行、失败隔离、六项指标、逐条报告与阈值门禁 |
| 风控 | 文件与文本检查、召回检查、输出脱敏、人工确认及审计 |

执行器支持续跑和限速，当前评测 API 未开放这两项配置。[两条示例用例](examples/cases.json) 只验证来源匹配和拒答流程。默认幻觉检测主要约束编号，不能代表事实正确性。任务轨迹评分、多次试验和审批后恢复仍待完善。

本地名单格式与截止时间配置见 [中台文档](docs/platform.md)，默认无需配置。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

具体环境与边界见 [验证记录](docs/validation.md)。测试替身及离线操作不计作真实模型效果。

## 已知限制与数据

- 按编号核验，不做人脸识别、行为推断或自动处置。未命中不能排除风险或确认身份。
- 相邻标识先分离再规范化。OCR 仍可能误读字母与数字，须核对原件。
- 未连接政府业务系统，不具备正式执法取证、设备认证、完整鉴权与统一治理能力。
- 照片在点击识别后发送到本机，录像不上传。摘要由浏览器申报，不能证明拍摄来源或证据链。
- 知识库会持久化内容及索引。真实名单和业务材料保持在仓库外，具体接口与部署边界见 [中台文档](docs/platform.md)。

[变更记录](CHANGELOG.md) · [安全说明](SECURITY.md) · [历史设计](docs/legacy-readme.md) · [MIT 许可证](LICENSE)

历史文档和旧静态演示的数字属于早期实验，当前能力以本页和验证记录为准。
