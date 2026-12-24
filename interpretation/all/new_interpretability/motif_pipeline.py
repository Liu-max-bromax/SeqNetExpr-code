from __future__ import annotations

import argparse
import gc
import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer


class FrozenSequenceEncoder:
    """Reproduce the exact frozen NT/AgroNT mean-pooled embedding definition."""

    def __init__(self, config: dict, device: torch.device, batch_size: int) -> None:
        self.config = config
        self.device = device
        self.batch_size = int(batch_size)
        model_path = config["model_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        ).to(device).eval()

    def _tokenize_agro(self, sequences: Sequence[str]) -> dict:
        max_length = int(self.config["max_tokens"])
        encoded = self.tokenizer(
            list(sequences), add_special_tokens=True, padding=False,
            truncation=False, verbose=False,
        )["input_ids"]
        left = max_length // 2
        right = max_length - left
        input_ids, masks = [], []
        for token_ids in encoded:
            if len(token_ids) > max_length:
                token_ids = token_ids[:left] + token_ids[-right:]
            attention = [1] * len(token_ids)
            padding = max_length - len(token_ids)
            input_ids.append(token_ids + [self.tokenizer.pad_token_id] * padding)
            masks.append(attention + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(masks, dtype=torch.long, device=self.device),
        }

    def _encode_batch(self, sequences: Sequence[str]) -> torch.Tensor:
        if self.config["kind"] == "agro_nt":
            inputs = self._tokenize_agro(sequences)
            with torch.inference_mode():
                outputs = self.model.base_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            hidden = outputs.last_hidden_state
            token_mask = inputs["attention_mask"].bool()
            for token_id in self.tokenizer.all_special_ids:
                token_mask &= inputs["input_ids"].ne(token_id)
            mask = token_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return pooled.float().cpu()

        inputs = self.tokenizer(
            list(sequences), return_tensors="pt", padding="max_length",
            truncation=True, max_length=int(self.config["max_tokens"]),
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                encoder_attention_mask=inputs["attention_mask"],
                output_hidden_states=True,
            )
        hidden = outputs.hidden_states[-1]
        mask = inputs["attention_mask"].unsqueeze(-1).expand_as(hidden).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled.float().cpu()

    def encode(self, sequences: Sequence[str]) -> torch.Tensor:
        batches = []
        for start in range(0, len(sequences), self.batch_size):
            batches.append(self._encode_batch(sequences[start:start + self.batch_size]))
        return torch.cat(batches, dim=0)

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
