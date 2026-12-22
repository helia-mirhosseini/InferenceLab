"""Prepare the public Salesforce CodeGen checkpoint and MBPP training index."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from inferencelab.adapters.codegen_rag import load_code_encoder

_BASE_MODEL = "Salesforce/codegen-350M-multi"
_BASE_REVISION = "b25de779e2044ed5e7707505dea0e5a9bb08556a"
_MBPP_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl"
)


def build_index(directory: Path) -> None:
    import faiss

    with urlopen(_MBPP_URL, timeout=30) as response:
        rows = [json.loads(line) for line in response if line.strip()]
    train_rows = sorted(
        (row for row in rows if 601 <= row["task_id"] <= 974),
        key=lambda row: row["task_id"],
    )
    if [row["task_id"] for row in train_rows] != list(range(601, 975)):
        raise ValueError("The MBPP source did not contain the expected training split")

    corpus = [
        {"id": row["task_id"], "text": f"{row['text']}\n```python\n{row['code']}\n```"}
        for row in train_rows
    ]
    vectors = load_code_encoder().encode(
        [row["text"][:512] for row in corpus],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(directory / "rag_index.faiss"))
    (directory / "rag_corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    print(f"Saved {len(corpus)} MBPP training examples and their FAISS index")


def save_base_model(directory: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(_BASE_MODEL, revision=_BASE_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        _BASE_MODEL,
        revision=_BASE_REVISION,
        use_safetensors=False,
        weights_only=True,
        torch_dtype="auto",
    )
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    print(f"Saved the public CodeGen base model in {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, nargs="?", default=Path("artifacts/codegen-base-rag")
    )
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)

    if not all(
        (directory / name).is_file() for name in ("rag_index.faiss", "rag_corpus.json")
    ):
        build_index(directory)
    checkpoint = directory / "codegen-350m-multi"
    if not all(
        (checkpoint / name).is_file()
        for name in ("model.safetensors", "tokenizer.json")
    ):
        save_base_model(checkpoint)


if __name__ == "__main__":
    main()
