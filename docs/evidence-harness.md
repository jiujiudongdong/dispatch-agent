# 多来源证据评测

启动工作台并导入 retrieval-lab/知识库 中的 20 份合成资料后，执行 python -m scripts.check_evidence_eval。脚本通过真实的 /eval/run 调用工作台配置的模型、检索和核验节点。它将两个已知用例写入 data/eval/evidence-live.json 并保存 JSON 报告，包含一道跨文件双问和一道不存在编号的拒答题。固定样例只验证集成链路。

[本机原始评测记录](evidence-runtime.json)中，两题正确拒答或回答，双问来源 Recall@5 和引用完整率均为 1。该运行的 P95 为 71976 ms，超过未修改的 5000 ms 门禁，因此整体 gate_passed 为 false。生成模型是 CPU 上的 DeepSeek-R1 8B。报告中 prompt 和 completion 是字符与词数估算，不能用于计费。

显式标注采用以下格式。

~~~json
{
  "cases": [
    {
      "case_id": "cross-01",
      "category": "cross",
      "question": "这两个步骤如何操作？",
      "source_groups": [["XR01503", "等效来源编号"], ["XR05504"]]
    }
  ]
}
~~~

source_groups 的每一组都必须命中，组内允许等效来源。来源精确匹配 doc_id、metadata.file 或 metadata.nums，前缀相同不算命中。API 的 citations 可使用 [1] 到 [5] 序号，文件名和来源编号必须唯一映射到本轮候选。未知或歧义引用不计正确。

每个返回分块最多匹配一个来源组，相同 doc_id 的重复返回不能增加覆盖。使用二分图匹配处理重叠的等效标注。只评价前五段，按题平均必需来源的命中比例，另报找齐率、MRR@5 和引用完整率。执行错误进入失败分母，不能当作正确拒答。模型核验失败后展示的候选原文不能算成功生成答案。

旧 expected_sources 保持兼容口径，新严格实验使用 source_groups。混用时，原 recall_at_k 汇总包含两种口径，evidence_metrics 仅汇总显式组标注题目。

/eval/run 返回 evidence_metrics 和逐题结果。Markdown 报告展示总体、分类和多来源覆盖。旁边的 JSON 报告保存指标、用例状态、阈值、门禁失败项、索引版本和估算 Token。默认门禁不随模型速度自动放宽。规则层的幻觉检查仅约束编号，不能代表所有事实都正确。
