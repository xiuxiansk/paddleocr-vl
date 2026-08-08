# PaddleOCR-VL 1.6 文档解析工具

项目通过官方 `PaddleOCRVL` v1.6 文档解析管线，使用本地 `llama.cpp` Vulkan 服务加载 `PaddleOCR-VL-1.6-GGUF`。文档版面、表格、区域和阅读顺序由官方 `doc_parser` 处理；项目负责运行前检查、结果落盘、GFM 表格校验、缓存和诊断。

模型文件位于 `models\PaddleOCR-VL-1.6-GGUF\`。Python 依赖已在 `requirements.txt` 中使用精确版本固定。

## 下载模型

首次运行前需要下载 GGUF 模型和 `mmproj` 文件。安装依赖后执行：

```powershell
pip install huggingface_hub
hf download PaddlePaddle/PaddleOCR-VL-1.6-GGUF `
  --include "*.gguf" `
  --local-dir ".\models\PaddleOCR-VL-1.6-GGUF"
```

确认目录中存在 `PaddleOCR-VL-1.6-GGUF.gguf` 和 `PaddleOCR-VL-1.6-GGUF-mmproj.gguf`，再启动模型服务。

## 安装依赖

```powershell
pip install -r requirements.txt
```

## 启动模型服务

```powershell
python .\start_paddleocr_vl_server.py
```

服务监听 `http://127.0.0.1:8088`，客户端使用其 OpenAI 兼容地址 `http://127.0.0.1:8088/v1`。启动脚本加载 GGUF 与 `mmproj`，并使用 Vulkan、`--gpu-layers all`、`--mmproj-offload`、`--ctx-size 8192` 和 `--temp 0`。

服务空闲 5 分钟后会自动停止。`ocr_document.py` 在官方管线调用期间持续刷新服务活动状态，避免正在进行的解析被空闲监控停止；异常中断遗留的活动标记在 5 分钟后失效。

停止服务：

```powershell
python .\start_paddleocr_vl_server.py stop
```

## 解析文档

```powershell
python .\ocr_document.py "D:\Documents\sample-page.png"
```

```powershell
python .\ocr_document.py "D:\Documents\report.pdf" --output-dir "D:\Documents\ocr-output"
```

支持 PDF、PNG、JPG、JPEG 和 WEBP。PDF 直接传给官方管线处理。客户端在调用前检查 `/health` 和 `/v1/models`，并要求模型 ID 包含 `PaddleOCR-VL-1.6`。

- `--output-dir`：指定 JSON、Markdown、manifest 的产物目录；不传时使用输入文件旁的 `<输入名>.ocr\` 目录。
- `--force`：忽略输入、模型和参数均匹配的成功缓存，强制重新调用官方管线。
表格诊断由 `ocr_settings.py` 中的 `KEEP_DIAGNOSTICS` 控制，默认关闭；需要记录校验详情时将其改为 `True`。

每次成功解析的全部产物保存在同一个目录中。默认目录为输入文件旁的 `<输入名>.ocr\`；例如 `IMX327LQR_LQR1_Flyer.pdf` 的产物都位于 `IMX327LQR_LQR1_Flyer.ocr\`。目录内生成：

- `<输入名>.official\result-*.json`：官方结果 JSON。
- `<输入名>.official\result-*.md`：官方结果 Markdown。
- `<输入名>.ocr.md`：最终 Markdown。
- `<输入名>.ocr.manifest.json`：输入、模型、运行参数、缓存和诊断信息。

PDF 会先复制为临时的 5 页批次 PDF，再交给官方管线处理，不会渲染为图片。交互终端只显示一行完成进度，包含已完成页数、已用时间和预计剩余时间。每批结果返回后，会逐页保存 `result-*.json`、`result-*.md` 和当前 `.ocr.md`，并更新进行中 manifest；异常中断后，输入、模型和参数均匹配时会从首个未完成页自动继续。`--force` 会从第 1 页重新处理。临时批次文件在运行结束后自动删除。

表格处理固定为自动校验：能够可靠解析的 GFM 表格会被规范化；无法确认结构的内容保留官方 Markdown 并记录警告。
跨页表格合并由 `ocr_settings.py` 中的 `MERGE_CROSS_PAGE_TABLES` 控制，默认在整份文档转换完成后执行一次；只合并列结构兼容且位于相邻页面边界的高置信度续表。
