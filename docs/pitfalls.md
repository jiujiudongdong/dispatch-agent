# 踩坑记录（pitfalls）

> 每一条都来自本项目开发过程中的真实问题。格式：现象 → 根因 → 改法。

## 1. 顶层包名 `platform` 与标准库冲突

**现象**：在项目根执行 `python -c "import platform"` 命中的是项目内 `platform/__init__.py`，
pytest 插件、setuptools 等依赖标准库的库行为异常；`pip install -e .` 还会把顶层
`platform` 装进 site-packages 污染环境。

**根因**：项目根目录在 `sys.path[0]`，同名顶层包会遮蔽标准库模块。

**改法**：顶层包改名为 `agentkit`；验证方式固定为两条命令：
`python -c "import platform; print(platform.__file__)"` 必须指向 Python 安装目录，
`python -c "import agentkit; print(agentkit.__file__)"` 必须指向本地。

## 2. ruff 报 `E902 stream did not contain valid UTF-8`（假象）

**现象**：合法 UTF-8 文件（含中文）被 ruff 全部拒读；`ruff format` 直接 `io:` 失败；
Python 编译器与 tokenizer 均能正常解析。

**根因**：本机安全代理/DLP 会**间歇性拦截大文件读取**（同一文件 `zipfile.is_zipfile`
连续 5 次出现 2 真 3 假），ruff 的读取路径被影响，不是编码问题也不是 ruff 版本问题。

**改法**：用标准输入方式做真实 lint（绕过被拦截的直读）：
`Get-Content -Raw f | ruff check --stdin-filename f -`；
同时在 pyproject 里保留 `E902` ignore（注释说明是环境问题），换机/升级后应移除。

## 3. `E902` 被 ignore 后掩盖了 14 处真实 lint 告警

**现象**：给 `E902` 加 ignore 后 `ruff check .` 显示 "All checks passed!"，
但同一批文件用 stdin 方式 lint 时爆出 14 处 UP007/UP035/UP037/I001。

**根因**：E902 是"文件读取失败"，ignore 它等于对读取失败的文件**静默跳过**，
lint 门禁实际失效。

**改法**：清理全部真实告警（`Optional[X]` → `X | None`、`typing.Iterator` →
`collections.abc.Iterator`、import 排序），并保持 stdin 方式的全量 lint 作为日常验证；
把"ignore E902 是环境妥协、不是规范"写进 pyproject 注释。

## 4. 批量转码脚本误伤 `.venv` 里的依赖

**现象**：一次为了修编码的 PowerShell 批量转码脚本（递归扫 `*.py`）把
`.venv/Lib/site-packages` 里的 `pypdf`、`click`、`pip` 的 vendor 文件改坏，
之后 `import pypdf` 直接 `SyntaxError: unterminated string literal`。

**根因**：脚本没有排除 `.venv`；被"转码"的包文件包含非 UTF-8 字面量，重写后语法损坏。

**改法**：重装受损包（`pip install --force-reinstall --no-deps pypdf click`，
pip 本身用 `python -m ensurepip --upgrade` 恢复）；任何批量文件改写脚本必须先
`if '.venv' in path: continue`。教训：永远不要把 `.venv` 纳入批量改动范围。

## 5. python-docx / openpyxl "写后立即读"偶发失败

**现象**：`Document.save()` 成功后立刻 `Document(path)` /
`load_workbook(path)` 偶发 `PackageNotFoundError` / `PermissionError`；
同一文件重试一次往往就成功。

**根因**：同第 2 条——安全代理对"刚写入的文件"有间歇性读取拦截，
zip 头读取失败会被 python-docx 判定为"不是合法包"。

**改法**：测试层对文档读取加重试（最多 5 次、间隔 0.2s），**不放宽断言**
（真失败时 5 次后仍然 fail）；业务代码不加这种重试。

## 6. chunker 相邻子块去重导致内容丢失

**现象**：对 500 个重复字符"甲"做硬切分块，子块合计只剩 300 个"甲"，
内容被静默丢弃。

**根因**：初期为处理"小父块 + 大重叠"场景，对"相邻完全相同的子块"做了去重；
硬切场景（相同字符切片）被误伤。

**改法**：删除相邻去重；硬切路径不复用重叠窗口（避免整段重复）；
用测试锁定"所有子块拼接覆盖原始字符数"（`sum(text.count("甲")) >= 500`）。

## 7. P95 时延导致评测 3 次结果不一致

**现象**：同一测试集连跑 3 次，其余五项指标完全一致，P95 每次不同。

**根因**：P95 基于 `time.perf_counter()` 的真实 wall-clock，
机器的调度抖动直接进入指标。

**改法**：`run_cases` 增加 `clock` 注入参数；稳定性测试注入确定性递增时钟
（elapsed 恒为 1000ms），断言保持严格相等。**不允许**用容差或放宽断言掩盖。

## 8. qdrant-client 1.20 移除了 `search()` API

**现象**：`QdrantClient.search(...)` 抛 `AttributeError`，
6 个 retriever 测试全部失败（错误被业务异常包装成 `RetrievalError`）。

**根因**：新版 qdrant-client 用 `query_points()` 取代了旧 `search()`；
本地模式和内存模式同样受影响。

**改法**：改用 `response = client.query_points(...)`，取 `response.points`；
其余过滤参数签名不变。

## 9. RRF 归一化会破坏 threshold 语义

**现象**：初版把 RRF 融合分归一化到 0~1（top1 恒为 1.0），
`threshold=0.99` 时依然返回结果，"低于阈值返回空"的验收无法通过。

**根因**：归一化让"相对排名"冒充"绝对相关度"，阈值失去意义。

**改法**：RRF 只决定**排序**，最终 `score` 仍取向量余弦（0~1）；
纯关键词命中的文档给固定基准分 0.6（可被默认阈值放行、被 0.99 拒绝）。

## 10. LangGraph 把节点参数名 `config` 当作 RunnableConfig

**现象**：编译图时出现 42 条 `UserWarning: The 'config' parameter should be typed
as 'RunnableConfig'...`，且语义上容易与 LangGraph 自身的运行时 config 混淆。

**根因**：LangGraph 按参数名 `config` 识别运行时配置注入点，
业务侧的 `RunConfig` 用同名参数会被误判。

**改法**：所有节点参数统一改名 `run_config: RunConfig`，
由 builder 通过 `partial(..., run_config=config)` 注入；
`build_graph(llm, config)` 对外的参数名保持不变。
