# 文溯 Wensu

文溯用 Docling 解析材料和待核查文书，在本机 CPU 上用中文向量检索候选证据。SQLite 存储材料片段、向量和来源位置。

## 安装与运行

以下命令适用于源码发布后。需要 Python 3.10 或更新版本。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mkdir -p data results

wensu --db data/evidence.sqlite ingest materials/合同.docx materials/签收单.pdf materials/回单.png
wensu --db data/evidence.sqlite search data/情况说明.docx --top-k 5 > results/evidence.jsonl
```

PDF 默认开启中文 OCR，扫描 PDF 可以通过全局参数 `--full-page-ocr` 强制整页 OCR。图片始终启用整页 OCR。旧版 `.doc` 请先转换成 DOCX 或 PDF。相同绝对路径的材料再次成功入库时会替换旧片段。

Linux 云环境如果已安装 uv，可用 `uv pip install --torch-backend cpu -e .` 安装 CPU 版 PyTorch。

首次运行可能需要下载向量模型、Docling 模型和 RapidOCR 权重。离线运行前，请在联网机器上用目标格式完成一次入库和查询，准备同一套模型缓存。向量模型可用 `--model` 指定本地目录，Docling 模型可用 `--artifacts` 指定目录。使用相同的 `--model` 值入库和查询。

## 阅读结果

每行 JSON 对应一条文书原句，包含句序、字符范围、原文块编号和可用的页码或坐标。候选保留文件名、路径、摘录、章节和位置。DOCX 没有页码时，可使用文本块或表格行编号定位。坐标使用 Docling 提供的页坐标与原点。

`single` 和 `with_neighbors` 分别给出单句与相邻句模式的结果，可用它们比较标注证据进入前五条的比例。`candidates` 合并同一材料片段并保留各路排名和相似度。相似度仅表示检索相关程度，支持、冲突等结论应以原文为准。可用 `--min-score` 设置相关性阈值。无候选时仍输出原句，检索状态为“未找到候选”。

`review_status` 初始为“待复核”，可在导出的 JSONL 中人工改为“有依据”“部分有依据”或“材料冲突”。重新运行查询会生成新的结果。
