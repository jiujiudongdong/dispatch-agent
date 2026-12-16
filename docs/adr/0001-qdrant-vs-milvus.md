# ADR-001: 为什么选 Qdrant 而不是 Milvus

## 状态

已接受

## 背景

本项目要同时满足两种场景：

1. 开发与测试必须**单机零依赖**跑通（不引入 Docker 作为默认路径）；
2. 生产要能平滑切换到服务端向量库，接口不变。

候选为 Milvus 与 Qdrant。

## 决策

选 Qdrant，理由：

- **本地模式开箱即用**：`qdrant-client` 支持 `QdrantClient(path=...)` 本地持久化，无需起服务；Milvus 需要独立部署（standalone 也要 etcd/minio）。
- **过滤能力强**：payload 过滤（tenant / index_version / 标签）是硬需求，Qdrant 的 `Filter + FieldCondition` 表达直接、性能好。
- **本地与生产 API 一致**：本地 `path=` 换成 `url=` 即切换服务端，索引与检索代码零改动。

## 后果

- 好：测试不依赖外部服务；迁移成本低；过滤逻辑在一个 client API 下通用。
- 坏：超大规模（亿级）场景下 Qdrant 不是最强项，需要分片/集群调优；本项目当前规模（万级 chunk）无此压力。
