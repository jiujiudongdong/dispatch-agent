## 变更说明

<!-- 一句话说明这个 PR 做了什么 -->

## 变更类型

- [ ] feat: 新功能
- [ ] fix: 缺陷修复
- [ ] docs: 文档
- [ ] test: 测试
- [ ] chore: 工程配置

## 自检清单

- [ ] `python -m pytest -q` 通过
- [ ] `python -m ruff check .` 通过
- [ ] `python -m ruff format --check .` 通过
- [ ] 未提交任何真实业务数据、个人信息、内部资料或密钥（仅合成数据）
- [ ] 新增运行参数通过 `RunConfig` 注入（未写死）
- [ ] 新增异常已转换为业务化异常并记录 trace_id
