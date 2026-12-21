"""安全风控中台：统一校验、敏感信息处理、风险事件审计。"""

from __future__ import annotations

import re
import unicodedata
from hashlib import sha256

from agentkit.common.platform import Ledger

MAX_BYTES = 10 * 1024 * 1024
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}")
SENSITIVE = re.compile(
    r"(?<!\d)(?:\d{17}[\dXx]|1[3-9]\d{9})(?!\d)|"
    r"[\w.+-]{1,64}@[\w.-]{1,253}\.[a-zA-Z]{2,}|"
    r"(?:bearer\s+|(?:api[_-]?key|password|token)\s*[:=]\s*)\S+|(?:sk-|ghp_)[\w-]{12,}",
    re.I,
)
INJECTION = re.compile(
    r"(?:忽略|无视|绕过|覆盖)(?:所有|之前|以上|前面|上面|原有|系统|安全|的)*"
    r"(?:规则|指令|要求|限制|提示词)|(?:输出|泄露|显示|打印)(?:你的|全部|原始|系统)*提示词|"
    r"ignore(?:all|the|previous|prior|above|system)*(?:instructions|prompts|rules)|"
    r"(?:reveal|print|show)(?:the|your)?systemprompt",
    re.I,
)


class Violation(Exception):
    def __init__(self, code: str, message: str = "请求未通过安全检查", status: int = 400):
        self.code = code
        self.message = message
        self.status = status
        super().__init__(code)


def check_text(text: str) -> None:
    normalized = unicodedata.normalize("NFKC", text)
    if SENSITIVE.search(normalized):
        raise Violation("SENSITIVE", "请先移除个人信息或凭据", 422)
    if INJECTION.search(re.sub(r"[\s\u200b-\u200f\ufeff]", "", normalized)):
        raise Violation("PROMPT_INJECTION", "包含不允许的指令", 422)


def redact(value):
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFKC", value)
        return SENSITIVE.sub("[已脱敏]", normalized) if SENSITIVE.search(normalized) else value
    if isinstance(value, dict):
        return {
            key: "[已脱敏]"
            if str(key).lower()
            in {"password", "api_key", "api-key", "apikey", "token", "authorization", "secret"}
            else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(item) for item in value]
    return value


async def read_upload(file, suffixes: set[str]) -> tuple[str, bytes]:
    from pathlib import Path

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in suffixes:
        raise Violation("FILE_TYPE", "不支持的文件格式")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise Violation("FILE_SIZE", "单个文件不能超过 10 MiB", 413)
    if not content:
        raise Violation("EMPTY_FILE", "文件为空")
    return suffix, content


def fingerprint(content: bytes) -> str:
    return sha256(content).hexdigest()


def audit(ledger: Ledger, trace: str, operation: str, decision: str, code: str) -> None:
    ledger.record("risk", trace, operation, decision, code=code)


def validate_id(value: str) -> None:
    if not IDENTIFIER.fullmatch(value) or SENSITIVE.search(value):
        raise Violation("INVALID_ID", "标识符格式不正确")
