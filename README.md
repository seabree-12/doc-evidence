# 文溯 Wensu

文溯用 Docling 解析材料和待核查文书，在本机 CPU 上用中文向量检索候选证据。SQLite 存储材料片段、向量和来源位置。

## 构建与安装 wheel

在仓库根目录运行 `uv build --wheel`，产物写入 `dist/`。在其他项目目录创建干净的 Python 3.12 环境，并把示例中的 wheel 路径换成实际产物：

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python /path/to/dist/wensu-0.1.0-py3-none-any.whl
.venv/bin/wensu --help
.venv/bin/python -c 'from wensu import ingest, search'
```

wheel 包含文溯代码和依赖声明。依赖包由安装环境解析，模型和 OCR 权重按下文准备。Linux CPU 环境可先从 PyTorch CPU 软件包源安装匹配的 `torch` 和 `torchvision`。交付给其他项目时，也可以用仓库锁文件导出的依赖约束复现安装环境。

## 本地环境校验

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在仓库根目录运行：

```sh
uv sync --locked
uv run --locked wensu check
```

项目默认使用 Python 3.12，锁文件面向 Apple Silicon macOS 和 x86_64 Linux。Linux 使用 CPU 版 PyTorch。环境检查会用临时 DOCX 验证 Docling 解析、SQLite 读写和 CPU 上的 PyTorch 与 NumPy 运算。`uv sync` 需要可访问软件包源，安装好依赖后，基础检查无需下载模型。要额外检查本地向量模型，使用：

```sh
uv run --locked wensu check --local-model /path/to/bge-small-zh-v1.5
```

## 导入与查询

```sh
mkdir -p data results
uv run --locked wensu --db data/evidence.sqlite ingest materials/合同.docx materials/签收单.pdf materials/回单.png
uv run --locked wensu --db data/evidence.sqlite search data/情况说明.docx --top-k 5 > results/evidence.jsonl
```

PDF 默认开启中文 OCR，扫描 PDF 可以通过全局参数 `--full-page-ocr` 强制整页 OCR。图片始终启用整页 OCR。旧版 `.doc` 请先转换成 DOCX 或 PDF。相同绝对路径的材料再次成功入库时会替换旧片段。

首次运行可能需要下载向量模型、Docling 模型和 RapidOCR 权重。离线运行前，请在联网机器上用目标格式完成一次入库和查询，准备同一套模型缓存。向量模型可用 `--model` 指定本地目录，Docling 模型可用 `--artifacts` 指定目录。使用相同的 `--model` 值入库和查询。

## Python 调用

```python
from wensu import ingest, search

options = {"db": "data/evidence.sqlite", "model": "/path/to/bge-small-zh-v1.5"}
ingest(["materials/合同.docx", "materials/签收单.pdf"], **options)
results = search("data/情况说明.docx", top_k=5, **options)
```

入库前请先创建索引文件的父目录。两个函数接受字符串或 `Path`，支持 `artifacts`、`no_ocr` 和 `full_page_ocr` 选项。`search()` 返回按原句排列的字典列表，每项与 CLI 的一行 JSONL 对应。查询返回前会关闭数据库连接，失败时由 Python 异常报告。

## 阅读结果

每行 JSON 对应一条文书原句，包含句序、字符范围、原文块编号和可用的页码或坐标。候选保留文件名、路径、摘录、章节和位置。DOCX 没有页码时，可使用文本块或表格行编号定位。坐标使用 Docling 提供的页坐标与原点。

`single` 和 `with_neighbors` 分别给出单句与相邻句模式的结果，可用它们比较标注证据进入前五条的比例。`candidates` 合并同一材料片段并保留各路排名和相似度。相似度仅表示检索相关程度，支持、冲突等结论应以原文为准。可用 `--min-score` 设置相关性阈值。无候选时仍输出原句，检索状态为“未找到候选”。

`review_status` 初始为“待复核”，可在导出的 JSONL 中人工改为“有依据”“部分有依据”或“材料冲突”。重新运行查询会生成新的结果。

## 代码结构

- `wensu/documents/` 负责解析、OCR、来源定位和断句。
- `wensu/evidence/` 负责向量编码、SQLite 索引和候选检索。
- `wensu/api.py` 连接文档处理与证据检索。`wensu/cli.py` 负责命令行参数和输出。
- `tests/` 放单元和接口测试，`checks/chengdu/` 放成都案例的分阶段验证。
