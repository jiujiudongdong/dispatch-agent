# 本地模型与 OCR

浏览器工作台的 OCR 可以在 Windows、Linux 容器中使用同一套 RapidOCR CPU 模型。安装 python -m pip install -e ".[ocr]"，并设置 OCR_ENGINE=rapidocr。模型包含在 RapidOCR 的安装包中，运行时不下载额外的 OCR 权重。

OCR_ENGINE=auto 在 Windows 上优先尝试系统 OCR，系统 SDK 或语言包不可用时回退到 RapidOCR。明确指定 windows 则保留语言包错误信息。检测框、文字和置信度来自 OCR，视觉模型只判断版面类型、清晰度和区域，不能改写编号与尺寸。

本机需先安装并运行 Ollama，再执行 python -m scripts.setup_models。审图项目会准备 qwen3-vl:2b；规范问答还会准备 Qwen3 4B Instruct 2507 Q4_K_M 和 nomic-embed-text。已有模型会复用缓存。设置 VISION_MODEL、MODEL_NAME、VERIFY_MODEL_NAME、EMBEDDING_MODEL 可覆盖这些选择。问答模板用同一个 4B 文本模型执行意图、批量生成和最终核验，详见 [跨文件响应实测](cross-file-qa.md)。此前的 8B 模型不要求删除，可通过配置切回。VISION_TIMEOUT_S 默认 180 秒，首次 CPU 加载可能较慢。工作台只有勾选「本机视觉增强」才会发送当前图片给本机 Ollama。

运行 python -m scripts.check_media_runtime 会通过真实 API 与隔离数据库检查仓库中的固定合成样例，不调用生成模型。加 --vision 会额外请求已准备好的本地视觉模型。--output data/reports/media-runtime.json 可以保存结果。两种运行都没有替换 OCR 或模型。固定样例通过不能说明真实业务图像的平均准确率。

本机已保存 [真实 OCR 测试记录](ocr-runtime.json)。

容器也支持自动准备模型，参见 container.md。模型权重、个人配置和数据库不提交到 GitHub。

模型与运行资料可参阅 [Ollama 的 Qwen3-VL 模型页](https://ollama.com/library/qwen3-vl) 和 [RapidOCR 官方文档](https://rapidai.github.io/RapidOCRDocs/main/en/install_usage/rapidocr/usage/)。

文本生成模型另有 [跨文件问答实测](qa-model-runtime.json)，记录 DeepSeek-R1 8B 的回答、引用来源与本机耗时。

本机 Ollama 0.40.15 的 Qwen3-VL 默认聊天路径曾在短输出预算内返回空答案。适配器对 qwen3-vl 标签使用带图像占位符的原生生成请求，在提示末尾显式结束思考段，并以 JSON Schema 约束版面输出。关注点中的角色标记会被转义。其他本地视觉模型保留标准聊天请求。返回内容必须通过严格枚举校验，不能把模型的任意文字当作 OCR 编号或尺寸。

[本机视觉增强实测记录](vision-runtime.json)保存了真实 API 的标签和耗时。与 OCR-only 记录对比，样例中的编号、日期与尺寸没有被视觉模型改写。区域标签已去重；这些粗粒度标签仍可能判断错误，不能作为审图结论。

![本机 OCR 与视觉增强](images/ocr-vision.png)
