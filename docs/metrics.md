# 评测指标定义（metrics）

> 本文件是评测中台的计算口径来源，`agentkit/eval_platform/metrics.py` 的实现必须与本文件一致。
> 修改指标定义时，先改本文件，再改代码与测试。

## 0. 符号与约定

| 符号 | 含义 |
|------|------|
| `C` | 全部评测用例集合（`EvalCase`） |
| `C_nonrefuse` | `should_refuse == false` 的用例（应正常作答） |
| `C_refuse` | `should_refuse == true` 的用例（应拒答） |
| `C_answer` | 非拒答且被测入口返回了非空答案的用例 |
| `docs(c)` | 用例 c 的召回文档列表（`RunResult.docs`） |
| `S(c)` | 用例 c 的期望来源集合（`expected_sources`） |
| `match(s, d)` | 来源匹配：`s == d.doc_id` 或 `s` 是 `d.doc_id` 的子串，或 `s == d.metadata["file"]`，或 `s ∈ d.metadata["nums"]` |

**拒答判定**：`RunResult.answer is None` 或 `str(answer).strip() == ""`。

**数量为 0 的分母**：指标值记为 `0.0`（不产生 NaN）。

---

## 1. Recall@K（召回命中率）

```
Recall@K = |{ c ∈ C_nonrefuse : hit(c) }| / |C_nonrefuse|

hit(c) = ∃ d ∈ docs(c), ∃ s ∈ S(c) : match(s, d)
```

- K 取 `RunConfig.top_k`（评测时被测入口按该 K 召回）。
- 用途：衡量"该召回的内容是否召回到了"，是检索质量的第一指标。

## 2. Context Precision（上下文精确率）

```
ContextPrecision = mean_{c ∈ C_nonrefuse} ( |{ d ∈ docs(c) : ∃ s ∈ S(c), match(s, d) }| / |docs(c)| )

|docs(c)| == 0 时该条记 0
```

- 用途：衡量"召回的文档里有多少是相关的"，防止靠堆数量刷 Recall。

## 3. 引用正确率（Citation Accuracy）

```
CitationAccuracy = |{ c ∈ C_nonrefuse : cited_ok(c) }| / |C_nonrefuse|

cited_ok(c) = ∃ d ∈ docs(c), ∃ s ∈ S(c) : match(s, d)
```

- API 评测以最终回答的 citations 为准。至少一项引用须能对应命中期望来源的召回文档，空引用判错。旧入口未提供 citations 时仍按 docs 作为引用集。
- 用途：答案给出的引用是否指向期望来源；与 Recall 区分——Recall 看检索结果，引用看最终答案挂的引用。

## 4. 幻觉率（Hallucination Rate）

```
HallucinationRate = |{ c ∈ C_answer : hallucinated(c) }| / |C_answer|

hallucinated(c) = rule_hallucinated(c) OR llm_hallucinated(c)
```

两层判定：

1. **规则层（默认启用）**：抽取答案中的编号/文号（与 chunker 同一 `extract_nums` 口径），
   若存在编号不在"召回文档的 nums ∪ 召回文档正文中出现的编号"内，判为幻觉。
2. **LLM 层（可选注入）**：`judge(case, run) -> bool`，由调用方注入（生产用 LLM，测试用 stub）。
   未注入时只用规则层。

- 用途：约束"答案里的硬事实必须能在召回的上下文里找到出处"。

## 5. 拒答正确率（Refusal Accuracy）

```
RefusalAccuracy = |{ c ∈ C : refusal_ok(c) }| / |C|

refusal_ok(c) =
    (c.should_refuse  and refused(c))
 or (not c.should_refuse and not refused(c))
```

- 双向统计：应拒答的要拒答，不应拒答的不能误拒。
- 用途：衡量"敢不敢答"与"该不该答"的边界把控，直接对应线上硬答风险。

## 6. P95 时延（P95 Latency）

```
P95 = nearest_rank(sort(elapsed_ms), 0.95)
index = ceil(0.95 * n) - 1（n >= 1，0-based）
```

- 统计对象：`C` 中全部成功执行用例的 `elapsed_ms`。
- 用途：约束尾延迟；均值会被长尾掩盖，故取 P95。

---

## 7. 用例级综合判定（passed）

供不通过清单（BadCase）使用：

```
passed(c) =
    执行无异常
and refusal_ok(c)
and （若 c ∈ C_nonrefuse：hit(c) and cited_ok(c) and not hallucinated(c)）
```

不通过用例进入 BadCase 清单，并在报告阶段按以下层级归因：

1. **召回为空**：`docs(c)` 为空
2. **召回错**：`docs(c)` 非空但 `hit(c) == false`
3. **答案错**：召回命中但答案为空（非拒答用例）
4. **引用错**：召回命中且答案非空但 `cited_ok(c) == false`（或规则层幻觉）
