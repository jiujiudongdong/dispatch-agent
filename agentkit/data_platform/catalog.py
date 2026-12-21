"""按索引版本登记文档指纹和分块质量摘要。"""

from collections import Counter

from agentkit.common.platform import Ledger
from agentkit.data_platform.quality import QualityScore
from agentkit.risk_platform import fingerprint


def record_document(
    ledger: Ledger,
    trace: str,
    version: str,
    content: bytes,
    scores: list[QualityScore],
    indexed: int,
) -> dict:
    rejected = [item for item in scores if item.rejected]
    summary = {
        "version": version,
        "sha256": fingerprint(content),
        "size": len(content),
        "indexed": indexed,
        "rejected": len(rejected),
        "quality": round(sum(item.total for item in scores) / len(scores), 1),
        "reasons": dict(
            Counter(reason.split("(")[0] for item in rejected for reason in item.reasons)
        ),
    }
    ledger.record("data", trace, "ingest", "review" if rejected else "accepted", **summary)
    return summary
