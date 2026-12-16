"""生成合成规范文本（仅演示用途，禁止写入任何真实业务内容）。

- 输出 30 份 DOCX 合成规范（含章节号、条款号、表格）
- 固定随机种子，重复运行内容可复现
- 所有主题词均为中性示例词（合成测试数据 / 示例参数 / 模拟流程等）

用法：
    python scripts/gen_synthetic_data.py --out data/synthetic --count 30 --seed 42
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path

from docx import Document

TOPICS = ("合成测试数据", "示例参数", "模拟流程", "样例指标", "演示接口", "示例配置")
DOC_TYPES = ("规范", "办法", "细则", "指南", "标准", "规程")
CHAPTERS = ("总则", "基本要求", "实施要求", "检查与评估", "附则")
STANDARD_PREFIXES = ("GB/T", "Q/SYN", "DL/T", "JGJ")
SENTENCES = (
    "本文件规定了{topic}的基本要求。",
    "相关参数的取值应满足示例表中的约定。",
    "实施过程应保留必要的记录以便核查。",
    "如遇特殊情况，可按示例流程处理并说明原因。",
    "本文件的解释权归示例编写组所有。",
)


def generate(out_dir: str | Path, count: int = 30, seed: int = 42) -> list[Path]:
    """生成 count 份合成规范 DOCX，返回文件路径列表。"""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for idx in range(1, count + 1):
        topic = rng.choice(TOPICS)
        doc_type = rng.choice(DOC_TYPES)
        title = f"{topic}{doc_type}"
        doc_no = (
            f"{rng.choice(STANDARD_PREFIXES)} "
            f"{rng.randint(1000, 99999)}-{rng.randint(2015, 2025)}"
        )

        document = Document()
        # 固定文档元数据时间，减少不可复现因素
        document.core_properties.created = datetime(2020, 1, 1)
        document.core_properties.modified = datetime(2020, 1, 1)
        document.add_heading(title, level=1)
        document.add_paragraph(f"文件编号：{doc_no}")

        chapter_count = rng.randint(2, 4)
        for ci in range(1, chapter_count + 1):
            document.add_heading(f"第{ci}章 {rng.choice(CHAPTERS)}", level=1)
            article_count = rng.randint(2, 3)
            for ai in range(1, article_count + 1):
                document.add_heading(f"第{ci}{ai}条 示例要求", level=2)
                sentence_count = rng.randint(1, 2)
                for _ in range(sentence_count):
                    document.add_paragraph(rng.choice(SENTENCES).format(topic=topic))
                if rng.random() < 0.3:
                    rows = rng.randint(2, 4)
                    table = document.add_table(rows=rows, cols=2)
                    table.cell(0, 0).text = "参数名称"
                    table.cell(0, 1).text = "示例取值"
                    for r in range(1, rows):
                        table.cell(r, 0).text = f"参数{r}"
                        table.cell(r, 1).text = str(rng.randint(1, 100))
        document.add_paragraph(f"发布日期：{rng.randint(2015, 2025)}年")

        path = out / f"spec_{idx:03d}.docx"
        document.save(str(path))
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成规范文本（演示用）")
    parser.add_argument("--out", default="data/synthetic", help="输出目录")
    parser.add_argument("--count", type=int, default=30, help="生成份数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（保证可复现）")
    args = parser.parse_args()

    paths = generate(args.out, count=args.count, seed=args.seed)
    print(f"已生成 {len(paths)} 份合成规范 -> {Path(args.out).resolve()}")
    print(f"种子={args.seed}，重复运行时内容一致")


if __name__ == "__main__":
    main()
