import asyncio
import json
from http import HTTPStatus
from pathlib import Path

import httpx
import pytest

from inferencelab.main import create_app


def test_codegen_rag_serves_local_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    faiss = pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")
    pytest.importorskip("sentence_transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import CodeGenConfig, CodeGenForCausalLM, PreTrainedTokenizerFast

    from inferencelab.adapters import codegen_rag

    student = tmp_path / "student_codegen350M_merged"
    config = CodeGenConfig(
        vocab_size=7,
        n_positions=64,
        n_embd=32,
        n_head=4,
        n_layer=1,
        rotary_dim=8,
        bos_token_id=0,
        eos_token_id=1,
    )
    CodeGenForCausalLM(config).save_pretrained(student)
    vocab = {
        "[UNK]": 0,
        "[EOS]": 1,
        "Instruction": 2,
        "Response": 3,
        "relevant": 4,
        "task": 5,
        "distant": 6,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(student)

    index = faiss.IndexFlatIP(2)
    index.add(np.array([[0, 1], [1, 0]], dtype=np.float32))
    faiss.write_index(index, str(tmp_path / "rag_index.faiss"))
    (tmp_path / "rag_corpus.json").write_text(
        json.dumps(
            [
                {"id": 21, "text": "distant " * 64},
                {"id": 42, "text": "relevant"},
            ]
        )
    )

    class FixtureEncoder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], **kwargs: object):
            assert texts == ["task"]
            assert kwargs["normalize_embeddings"] is True
            return np.array([[1, 0]], dtype=np.float32)

    original_generate = CodeGenForCausalLM.generate

    def check_prompt(model, *, input_ids, **kwargs):
        tokens = input_ids[0].tolist()
        assert vocab["relevant"] in tokens
        assert vocab["distant"] not in tokens
        assert tokens.index(vocab["Instruction"]) < tokens.index(vocab["task"])
        assert tokens.index(vocab["task"]) < tokens.index(vocab["Response"])
        return original_generate(model, input_ids=input_ids, **kwargs)

    monkeypatch.setattr(codegen_rag, "SentenceTransformer", FixtureEncoder)
    monkeypatch.setattr(CodeGenForCausalLM, "generate", check_prompt)
    monkeypatch.setenv("INFERENCELAB_CODEGEN_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("INFERENCELAB_CODEGEN_DEVICE", "cpu")

    async def exercise_api() -> None:
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            model_id = "codegen-350m-rag"
            path = f"/models/{model_id}/predict"
            assert (await client.get("/models")).json() == {
                "models": [model_id, "echo"]
            }
            response = await client.post(
                path, json={"inputs": {"instruction": "task", "max_new_tokens": 2}}
            )
            assert response.status_code == HTTPStatus.OK
            prediction = response.json()
            assert prediction["model_id"] == model_id
            assert prediction["output"]["source_ids"] == [42]
            assert len(prediction["output"]["completion"].split()) <= 2

            for inputs in (
                {"instruction": "    "},
                {"instruction": "task", "max_new_tokens": 64},
            ):
                response = await client.post(path, json={"inputs": inputs})
                assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    asyncio.run(exercise_api())
