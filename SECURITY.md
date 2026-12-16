# 安全策略（Security Policy）

## 支持版本

| 版本 | 支持状态 |
|------|----------|
| 0.1.x | 是 |

## 报告安全问题

请**不要**通过公开 Issue 报告安全漏洞。请使用 GitHub 的
[Private vulnerability reporting](../../security/advisories/new) 功能提交，
或联系仓库维护者。我们会在确认后尽快修复并致谢。

## 本项目的数据边界

- 所有公开演示数据均为**合成数据**（`scripts/gen_synthetic_data.py` 生成），
  不含真实业务记录、个人信息或内部资料。
- 本项目不内置任何真实业务系统访问能力、内网地址或凭据。
- `.env` 已在 `.gitignore` 中排除；请勿在代码、测试或文档中硬编码任何密钥。

## 依赖安全

- CI 中启用 gitleaks 扫描全部提交历史；
- 建议定期执行 `pip-audit`（可选）检查依赖漏洞；
- 生产部署时请替换为独立的 Postgres / Qdrant 服务端 / vLLM，并按最小权限配置网络访问。
