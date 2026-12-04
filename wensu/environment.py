"""Check the local runtime without downloading model weights."""

import sqlite3
import sys
from contextlib import closing
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .documents.parser import read_passages
from .evidence.embedding import Encoder


def check_environment(local_model: Path | None) -> None:
    import numpy as np
    import torch
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter
    from docx import Document

    import_module("rapidocr")
    import_module("torchvision")
    import_module("transformers")

    sample = "文溯环境校验。"
    with TemporaryDirectory(prefix="wensu-check-") as directory:
        path = Path(directory) / "check.docx"
        document = Document()
        document.add_paragraph(sample)
        document.save(path)

        converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
        passages = list(read_passages(converter, path))
        if len(passages) != 1 or passages[0].text != sample:
            raise RuntimeError("Docling failed to read the DOCX check text")

        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE check_text (text TEXT NOT NULL)")
            db.execute("INSERT INTO check_text VALUES (?)", (passages[0].text,))
            if db.execute("SELECT text FROM check_text").fetchone() != (sample,):
                raise RuntimeError("SQLite failed to store the DOCX check text")

    tensor = torch.tensor([1.0, 2.0], device="cpu")
    if not np.array_equal(tensor.numpy(), [1.0, 2.0]):
        raise RuntimeError("PyTorch and NumPy failed the CPU interoperability check")

    print(f"Python {sys.version.split()[0]}, Docling {version('docling')}, PyTorch {torch.__version__}")
    print("通过：DOCX 解析、SQLite 读写、PyTorch 与 NumPy 的 CPU 运算")
    if local_model is None:
        print("跳过：向量模型推理（可指定 --local-model）")
    else:
        if not local_model.is_dir():
            raise ValueError(f"Local model directory does not exist: {local_model}")
        vector = Encoder(str(local_model.resolve())).encode([sample])
        if (
            vector.ndim != 2
            or vector.shape[0] != 1
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1)
        ):
            raise RuntimeError("Local model did not return a normalized embedding")
        print(f"通过：本地向量模型，输出 {vector.shape[1]} 维向量")
    print("未运行：PDF 版面解析和图片 OCR")
