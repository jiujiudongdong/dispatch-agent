# 换一套业务文档，检索还能找齐依据吗？

用 Kubernetes 运维文档替换现场记录手册，测试同一套文档入库、问题拆分、检索和重排程序。先看 [题目与证据标注](cases.json) 里的 `ops-09`。这道题先问不同名字空间能否重用资源名称，再问 NodePort 的默认端口范围。只找到网络文档，或两个问题都分到同一份文档，均无法通过逐问检查。

## 同一批问题的两次测量

| 运行 | 前五段目标命中 | 跨文件目标命中 | 跨文件逐问找齐 | 无关问题拒答 |
|---|---:|---:|---:|---:|
| [原版 5eab260](before.json) | 17/24 | 11/16 | 4/8 | 4/4 |
| [更新后](after.json) | 21/24 | 15/16 | 7/8 | 4/4 |

两次使用相同的上游提交、题集摘要、向量相似度和重排门槛。修改数字开头的段落识别后，分块由 494 段变为 490 段，故每次用原始数据重新建库。新版在四个跨文件子问找回了遗漏证据，包括容器初始化失败处理、配置容量限制、默认转发端口和滚动更新比例。仍未找齐的是 ops-02 的并发任务跳过策略、ops-04 的每节点采集进程和 ops-14 的镜像默认标签。

这 20 道问题用于错误分析和调整检索，因此属于开发集。只判断检索到的证据，不评判最终回答。单个行业、同一版本的公开中文文档不能代表客户工单、企业规章或扫描件的效果。

## 用自己的授权资料离线复测

在仓库之外准备一个目录，放入 cases.json 和 documents 子目录。documents 下放 1 至 20 份可提取文字的 PDF 或 DOCX，主文件名不能重复。下面示例需要“退款手册.docx”。将 source 写成不带扩展名的主文件名，contains 写成必须在同一段里出现的文字。跨文件题按子问顺序标注不同文档。无依据题用空数组。

~~~json
[
  {"question":"退款申请要多久处理？","expected":[{"source":"退款手册","contains":["退款","三个工作日"]}]},
  {"question":"公司允许带宠物吗？","expected":[]}
]
~~~

模型准备完毕后，在问答项目根目录运行以下命令，最后一个参数改成资料目录。

~~~shell
python -m scripts.check_local_business ../local-eval
~~~

这条命令只用已安装的本地检索模型，不下载公开语料，不调用生成模型。任务建立临时索引，报告写入已被 Git 忽略的 data/reports/local-business.json，以行号定位问题。报告只保留统计、路由、命中名次和耗时。请使用经授权的脱敏资料，保管好本地文件和运行日志。这个检查不会修改工作台正在使用的索引。

本机还用两份新写的合成 DOCX 做过一次独立运行检查。问题涉及紧急工单响应时间和住宿报销凭证，两处目标证据都在前五段且归属正确。另一个涉及办公室宠物的问题返回无匹配。这次只验证本地评测流程，未并入上表。

## 资料与处理

语料来自 Kubernetes 项目贡献者维护的 [中文概念文档](https://github.com/kubernetes/website/tree/a6b9d383dfe5cba5d846d3f05475c6cc25f3d2d7/content/zh-cn/docs/concepts)，遵循上游 [CC BY 4.0 许可](https://github.com/kubernetes/website/blob/a6b9d383dfe5cba5d846d3f05475c6cc25f3d2d7/LICENSE)。[来源清单](sources.json) 固定提交、各篇相对路径和原始字节的 SHA-256。题目由本项目编写，标注保留用于核对的原文短语。

[评测脚本](../../scripts/check_business.py) 从 12 篇 Markdown 提取标题及中文正文，去除页头、注释、围栏代码块和模板标记等，在内存中转换为 DOCX。脚本不执行原文中的命令。转换会丢失部分表格、链接和上下文。原始 Markdown 缓存在本机，转换件不写入仓库。

## 在本机复现

在项目根目录使用 Python 3.12。首次安装依赖、准备两个检索模型及下载文档需要网络。已有同名 BGE 缓存和量化 MiniLM 的环境可跳过前三条命令，已有的重排模型目录可用环境变量 `RERANK_DIR` 指定。

```shell
python -m pip install -c requirements/constraints-py312.txt -e ".[retrieval]"
python retrieval-lab/agentic/download.py
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"
python -m scripts.check_business
```

已有缓存时，可断网重跑并保存独立报告。校验和不匹配时脚本会中止，检查来源后可改用新的 `--cache` 目录联网重取。离线模式缺少任何原文也会中止。

```shell
python -m scripts.check_business --offline --cache data/reports/business-cache --output data/reports/business-repeat.json
```

脚本在同一进程内用 FastAPI TestClient 调用 `/ingest/batch` 和 `/chat` 的 `search` 模式。SQLite 与 Qdrant 使用临时目录，退出后清理。无需启动 8012 或 Ollama。脚本固定 `VOCABULARY_PROFILE=auto`、相似度阈值 0.5、父子块大小 800 和 200、重叠 50，关闭预热。题目和标注不会加入索引，检索请求只传入原问题和模式。所有目标短语必须先能在对应文件的某一分块内找到，否则停止评测。

## 怎么读报告

默认结果文件为 `data/reports/business.json`。比较两次实验前，核对 `source_commit`、`cases_sha256`、文档数和分块数，另行记录代码版本、依赖及本机模型版本。报告保留名次、分块编号与耗时，不保存返回的原文。

| 指标 | 口径 |
| --- | --- |
| `hits_at_5 / targets` | 单文件和跨文件题按证据目标计数。前五个候选中，文件名相符且同一分块包含该目标全部短语才算命中。忽略空白和大小写。 |
| `cross_hits_at_5 / cross_targets` | 只在跨文件题上按目标计数。每个子问标注一份不同的来源。 |
| `cross_complete / cross_questions` | 按题计数，所有目标均命中才算找齐。 |
| `cross_assigned_complete / cross_questions` | 在找齐的基础上，每个目标都要有命中分块的 `parts` 包含相应子问序号。可对照逐题的 `hit_ranks` 和 `assigned_ranks` 排查分错问题的情况。 |
| `negative_rejected / negative` | 无依据题同时满足 `route=no_match` 和候选为空才算拒答。 |
| `median_search_ms` | 所有题从发起检索到读完最终事件的毫秒数中位数，包含首题的按需加载开销，排除下载、入库、生成与核验。 |

这套小样本包含 8 道单文件题、8 道跨文件题和 4 道无依据题，覆盖一个公开技术领域。短语匹配可能漏掉等效表述，也无法判断语义是否充分。题目公开可见，适合回归和定位失败。要评估客户场景中的效果，还需在独立标注、未参与调优的目标业务样本上验证完整问答。
