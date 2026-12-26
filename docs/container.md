# 容器运行

在仓库根目录执行 docker compose up --build -d，需要 Docker Engine 和 Compose 插件。用 docker compose ps 查看状态，用 docker compose logs --tail=50 查看日志。

打开 http://127.0.0.1:8012/ 。容器以非 root 用户运行，端口仅绑定本机。SQLite 和索引使用命名卷持久化。停止使用 docker compose down，再次启动后数据仍在。两个仓库的 Compose 项目名和数据卷独立。

GET /healthz 仅检查 HTTP 服务存活，不代表模型、OCR 或知识库就绪。基础镜像已安装 RapidOCR 的检测、方向分类和识别模型，可直接处理扫描图片与扫描 PDF。默认只启动工作台。执行 docker compose --profile models up --build -d，会再启动 Ollama，并由 model-setup 自动下载所需的本地模型。模型保存在独立的 model-data 卷，首次启动需要等待下载结束。docker compose --profile models logs model-setup 可查看进度。视觉模型为 Qwen3-VL 2B，规范问答还下载 Qwen3 4B Instruct 2507 Q4_K_M 和 nomic-embed-text。两个项目分别运行该配置时，会各自保存模型。低内存电脑请错开使用生成与视觉增强。BGE 检索和 MCP 仍为可选依赖。

构建使用仓库的 Python 3.12 依赖约束。上下文按目录白名单复制，并排除个人配置、数据库、日志、模型与虚拟环境。GitHub Container smoke 工作流会实际构建镜像、运行真实样例验收、等待 HTTP 健康检查，检查真实扫描件 OCR，再写入账本并重启检查数据持久性。本机未安装 Docker，镜像执行结果以该工作流为准。
