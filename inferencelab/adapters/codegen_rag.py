from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from transformers.models.codegen.modeling_codegen import CodeGenForCausalLM

from inferencelab.adapters.base import ModelInputError

if TYPE_CHECKING:
    import faiss

_ENCODER = "jinaai/jina-embeddings-v2-base-code"
_ENCODER_REVISION = "516f4baf13dec4ddddda8631e019b5737c8bc250"
_ENCODER_CODE_REVISION = "3baf9e3ac750e76e8edd3019170176884695fb94"


def load_code_encoder() -> SentenceTransformer:
    return SentenceTransformer(
        _ENCODER,
        revision=_ENCODER_REVISION,
        trust_remote_code=True,
        device="cpu",
        config_kwargs={"code_revision": _ENCODER_CODE_REVISION},
        model_kwargs={"code_revision": _ENCODER_CODE_REVISION, "use_safetensors": True},
    )


class CodeGenInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    instruction: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=180, ge=1, le=512)


class CodeExample(BaseModel):
    id: int | str
    text: str = Field(min_length=1)


class CodeRetriever:
    def __init__(
        self,
        index: faiss.Index,
        corpus: list[CodeExample],
        encoder: SentenceTransformer,
    ) -> None:
        if not corpus or index.ntotal != len(corpus):
            raise ValueError(
                "The FAISS index and corpus must contain the same nonzero number of rows"
            )
        if index.d != encoder.get_sentence_embedding_dimension():
            raise ValueError(
                "The Jina encoder dimension does not match the FAISS index"
            )
        self._index = index
        self._corpus = corpus
        self._encoder = encoder

    def retrieve(self, instruction: str) -> list[CodeExample]:
        vector = self._encoder.encode(
            [instruction], normalize_embeddings=True, convert_to_numpy=True
        )
        _, rows = self._index.search(np.ascontiguousarray(vector, dtype=np.float32), 3)
        return [self._corpus[row] for row in rows[0] if row >= 0]


class CodeGenRagAdapter:
    def __init__(
        self,
        model: CodeGenForCausalLM,
        tokenizer: PreTrainedTokenizerBase,
        retriever: CodeRetriever,
    ) -> None:
        self._model = model.eval()
        self._tokenizer = tokenizer
        self._retriever = retriever

    @classmethod
    def from_artifacts(
        cls,
        directory: Path,
        device_name: str,
        *,
        model_directory: str,
    ) -> CodeGenRagAdapter:
        # Import FAISS after PyTorch to avoid an OpenMP runtime conflict on macOS.
        import faiss

        checkpoint = directory / model_directory
        index_path = directory / "rag_index.faiss"
        corpus_path = directory / "rag_corpus.json"
        for path in (checkpoint, index_path, corpus_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing CodeGen RAG artifact: {path}")

        if device_name == "auto":
            device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        if device_name not in {"cpu", "mps"}:
            raise ValueError("INFERENCELAB_CODEGEN_DEVICE must be auto, cpu, or mps")
        if device_name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested for CodeGen but is unavailable")

        corpus = TypeAdapter(list[CodeExample]).validate_json(corpus_path.read_bytes())
        index = faiss.read_index(str(index_path))
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True
        )
        if not isinstance(model, CodeGenForCausalLM):
            raise ValueError("The checkpoint must use the CodeGen architecture")

        encoder = load_code_encoder()
        return cls(
            model.to(device_name), tokenizer, CodeRetriever(index, corpus, encoder)
        )

    def predict(self, inputs: JsonValue) -> JsonValue:
        try:
            request = CodeGenInput.model_validate(inputs)
        except ValidationError as error:
            raise ModelInputError(
                "Expected an instruction of 1–4000 characters and an optional "
                "integer max_new_tokens between 1 and 512"
            ) from error

        prefix = "### Context:\n"
        suffix = f"\n\n### Instruction:\n{request.instruction}\n\n### Response:\n"
        budget = self._model.config.max_position_embeddings - request.max_new_tokens
        encoded = self._tokenizer(prefix + suffix, return_tensors="pt")
        if encoded.input_ids.shape[1] > budget:
            raise ModelInputError(
                "The instruction and output budget exceed the model context window"
            )

        context: list[str] = []
        source_ids: list[JsonValue] = []
        for example in self._retriever.retrieve(request.instruction):
            candidate = self._tokenizer(
                prefix + "\n\n".join([*context, example.text]) + suffix,
                return_tensors="pt",
            )
            if candidate.input_ids.shape[1] <= budget:
                encoded = candidate
                context.append(example.text)
                source_ids.append(example.id)

        encoded = encoded.to(self._model.device)
        input_length = encoded.input_ids.shape[1]
        with torch.inference_mode():
            output = self._model.generate(
                **encoded,
                max_new_tokens=request.max_new_tokens,
                do_sample=False,
                eos_token_id=self._tokenizer.eos_token_id,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        completion = self._tokenizer.decode(
            output[0, input_length:], skip_special_tokens=True
        )
        return {"completion": completion.rstrip(), "source_ids": source_ids}
