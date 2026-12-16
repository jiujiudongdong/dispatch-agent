"""业务化异常：携带 trace_id 与原始异常，禁止向上抛裸异常。"""

from __future__ import annotations


class AgentKitError(Exception):
    """所有业务异常的基类。"""

    def __init__(
        self,
        message: str,
        trace_id: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.trace_id = trace_id
        self.cause = cause

    def __str__(self) -> str:
        parts = [self.message]
        if self.trace_id:
            parts.append(f"trace_id={self.trace_id}")
        if self.cause is not None:
            parts.append(f"cause={type(self.cause).__name__}: {self.cause}")
        return " | ".join(parts)


class ParseError(AgentKitError):
    """文档解析失败（PDF/DOCX 读取、解码、结构异常）。"""


class ChunkError(AgentKitError):
    """分块失败（结构异常、参数非法等）。"""


class TagError(AgentKitError):
    """打标失败（输入非法、规则执行异常等）。"""


class QualityError(AgentKitError):
    """质量打分失败（输入非法、规则执行异常等）。"""


class IndexBuildError(AgentKitError):
    """索引构建失败（向量化异常、写入异常等）。"""


class VersionError(AgentKitError):
    """索引版本管理失败（重复注册、版本不存在、无回滚历史等）。"""


class RetrievalError(AgentKitError):
    """检索失败（向量库访问、embedding 异常等）。"""


class EvalCaseError(AgentKitError):
    """评测用例加载/校验失败（字段缺失、重复 case_id、文件格式不支持等）。"""


class RunnerError(AgentKitError):
    """跑批失败（配置非法、续跑文件损坏等）。"""


class MetricsError(AgentKitError):
    """指标计算失败（输入不匹配等）。"""


class PromptError(AgentKitError):
    """提示词模板加载失败（文件缺失、version 不匹配等）。"""
