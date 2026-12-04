"""Create CPU-based document and query embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


class Encoder:
    def __init__(self, model: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model, use_safetensors=True).to("cpu").eval()

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        import numpy as np

        torch = self.torch
        batches = []
        for start in range(0, len(texts), 16):
            inputs = self.tokenizer(
                texts[start : start + 16],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.inference_mode():
                pooled = self.model(**inputs).last_hidden_state[:, 0]
                normalized = torch.nn.functional.normalize(pooled, dim=1)
            batches.append(normalized.numpy().astype("<f4", copy=False))
        return np.concatenate(batches)
