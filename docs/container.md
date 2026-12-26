# 容器运行

在仓库根目录执行 docker compose up --build -d，需要 Docker Engine 和 Compose 插件。用 docker compose ps 查看状态，用 docker compose logs --tail=50 查看日志。

打开 http://127.0.0.1:8012/ 。容器以非 root 用户运行，端口仅绑定本机。SQLite 和索引使用命名卷持久化。停止使用 docker compose down，再次启动后数据仍在。两个仓库的 Compose 项目名和数据卷独立。

GET /healthz 仅检查 HTTP 服务存活，不代表模型、OCR 或知识库就绪。基础镜像支持原生 PDF 与合成样例，未安装可选 BGE 或 MCP 依赖。Linux 没有 Windows OCR，扫描图需要额外配置。容器不会自动启动生成模型、向量服务或视觉模型，配置服务地址时需使用容器能够访问的地址。规范问答默认向量后端需要先配置服务和导入资料。

构建使用仓库的 Python 3.12 依赖约束。上下文按目录白名单复制，并排除个人配置、数据库、日志、模型与虚拟环境。GitHub Container smoke 工作流会实际构建镜像、运行真实样例验收、等待 HTTP 健康检查，再写入账本并重启检查数据持久性。本机未安装 Docker，镜像执行结果以该工作流为准。
