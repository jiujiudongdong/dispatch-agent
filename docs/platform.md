# 接处警现场记录与规范问答中台

在项目根目录运行下列 PowerShell 命令，打开 [现场工作台](http://127.0.0.1:8012/)、[接处警运行记录](http://127.0.0.1:8012/platform) 和 [问答演示页](http://127.0.0.1:8012/demo/)。

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8012 --no-proxy-headers
```

没有模型时可在另一个终端执行离线联调。测试使用真实合成 DOCX、内存 Qdrant 及模型和检索替身，数据写入临时目录，不污染正式记录。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py -q
```

## 现场核验

| 接口 | 行为 |
|---|---|
| GET /field/status | 返回已选名单来源。synthetic-v1 使用内置虚构编号，local-list 在提交时检查文件有效性。 |
| POST /field/scan | 处理用户主动选择的单张 PNG/JPEG，返回候选和文字行范围。可选版面增强只请求本机 Ollama。 |
| POST /field/check | 要求确认后按类型和编号精确检索。命中返回 pending_review，未命中返回 no_match。核验事件不写入编号原文。 |
| POST /field/reference | 接受本次查询的 file 和 keywords。使用 PDF 文字版或 DOCX，输入 1 到 6 个关键词，每个 2 到 48 个字符，用空格分隔。返回同时匹配这些词的前 5 个正文段落，排除表格与单独标题。 |
| POST /field/receipts | 记录浏览器声明的文件大小、类型和 SHA-256 摘要。服务端不接收录像原件，不能据此证明拍摄来源、完整性或保存成功。 |

人员编号按 P- 加 4 到 10 位英文字母或数字处理。车辆支持常见七位、八位车牌或 V- 开头的演示编号。规范化全半角、大小写、空白及间隔点，不自动纠正形近字符。遇到特殊号牌或 OCR 误读时，应停止依赖自动提取。

默认使用内置合成名单。可为本机演示另备获授权的测试文件，将 FIELD_REGISTRY_FILE 设为**仓库之外**的绝对路径后重新启动。使用 UTF-8 JSON、带时区的有效截止时间，文件大小上限 2,000,000 字节。以下内容全部用于演示。

```json
{"valid_until":"2027-12-31T23:59:59+08:00","person":["P-TEST"],"vehicle":["京A12345"]}
```

配置后文件丢失、失效或格式错误会中止核验，不会切回内置名单。页面勾选只记录操作人的确认，无法代替机构授权服务。仅在本机使用演示材料。勿把名单、拍摄文件、数据库、问答原文或真实配置提交到公共仓库。

## 单份文件查原文

在「规范问答」选择「单份文件查原文 · 离线」。查询时上传文件到本机，本次解析不参与向量建库。中台记录文件摘要、大小和返回段落数。返回页码（PDF）或解析段落序号（DOCX），解析时有换行整理和页边文字过滤。超过 1000 字的段落只定位到出处，请结合原件查阅。此功能不推导如何处置，关键词未命中也不能排除文档含有相关要求。

## 规范问答和评测

请先按 README 配置对话和向量模型。使用独立测试库执行下列命令。入库成功会按原版本策略切换当前索引，已有业务索引请先隔离。

```powershell
.\.venv\Scripts\python.exe scripts/gen_synthetic_data.py --out data/sample-platform --count 1 --seed 42
curl.exe -F "file=@data/sample-platform/spec_001.docx" http://127.0.0.1:8012/ingest
New-Item -ItemType Directory -Force data/eval
if (!(Test-Path data/eval/cases.json)) { Copy-Item examples/cases.json data/eval/cases.json }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8012/eval/run -ContentType 'application/json' -Body '{"cases_path":"cases.json"}'
```

| 中台 | 当前处理 |
|---|---|
| 数据 | 内存解析 PDF/DOCX，抽取正文表格、分块、评分、打标和建索引。记录 SHA-256 指纹、索引版本、分块均分、低分块数量与原因。低分块按原规则标记，仍可入库，空索引不激活。 |
| 评测 | 只接收 data/eval 下的 JSON 或 XLSX，1~200 条。汇总六项指标、门槛、失败原因及版本，报告在 data/reports。执行异常导致门禁失败。API 区分召回命中和最终答案引用，兜底分支按拒答评测。 |
| 安全风控 | 校验文档格式、压缩包大小、正文和表格。对问题、改写结果和召回上下文进行检查，模型标为高风险时停止返回答案。问答和引用在 SSE 分片前脱敏。 |

现场采集和核验由自动化测试覆盖。下列问答评测不衡量 OCR、名单的准确率或设备可靠性。样例仅包含合成文档来源匹配和注入拒答两项，用于检查流程，不代表真实业务评测集。风控次数按事件统计，例如同一批评测可同时包含样本拦截和批次完成。

## 查看运行记录

服务启动后打开 `/platform`。页面展示数据、评测、风控三类记录。点击追踪编号可联查同一请求。首次使用时记录为空，不会自动回填旧业务数据。

- `GET /platform/overview?limit=10` 返回每类的总数、各状态数量及最近记录，limit 范围为 1~100。传 `trace_id` 筛选单次请求。请使用不含业务信息的随机编号。
- 账本使用本仓库 `SQLITE_PATH` 指定的 SQLite 库，默认 `data/app.db` 的 `platform_events` 表。两个项目须使用不同数据库。仅写入摘要和原因码，不在账本保存图纸、原文、问答或密钥。业务索引、结构化结果和报告另行保存。
- 默认只允许通过回环地址查询账本。配置环境变量 `PLATFORM_READ_KEY` 后，查询时须提供 `X-Platform-Key`，也可在页面输入。该密钥只保护查询接口。请在本机启动，勿直接暴露到公网。
- 单文件内容上限为 10 MiB。风控匹配部分手机、身份证号、邮箱、凭据及中英文提示注入模式，可能误拦或漏拦。仅用于已授权的合成或脱敏数据，不能替代正式鉴权、人工核验和隐私审查。
- `pending_review` 表示需要人工处理。当前提供状态和追踪记录，未接入工单、审批或恢复服务。

## 代码位置

数据与质量处理在 `agentkit/data_platform/`，指标与门禁在 `agentkit/eval_platform/`，风险策略在 `agentkit/risk_platform/`。三个模块在 `api/main.py` 的业务接口中串联，通过 `agentkit/common/platform.py` 写入事件。页面和只读接口位于 `api/platform.html`、`api/platform.py`。
