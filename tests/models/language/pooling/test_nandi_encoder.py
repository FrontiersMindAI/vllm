# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from vllm import PoolingParams
from vllm.transformers_utils.configs.nandi_encoder import NandiEncoderConfig

from ...utils import check_embeddings_close

MODELS = [
    ("FrontiersMind/EmbeddingNandi-450M", 1024, [128, 256, 512, 768, 1024]),
    ("FrontiersMind/EmbeddingNandi-150M", 768, [128, 256, 512, 768]),
]

PROMPTS = [
    "task: search result | query: What causes the northern lights?",
    "task: search result | query: फ्रांस की राजधानी क्या है?",
    (
        "title: none | text: The northern lights are caused by charged particles "
        "from the sun hitting the Earth's atmosphere."
    ),
    "title: none | text: पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।",
]


@pytest.mark.cpu_test
def test_nandi_encoder_config_validation():
    cfg = NandiEncoderConfig()
    assert cfg.model_type == "nandi_encoder"
    assert cfg.head_dim == 128
    assert cfg.layer_sharing_repeats == 1

    with pytest.raises(ValueError):
        NandiEncoderConfig(classifier_pooling="last")
    with pytest.raises(ValueError):
        NandiEncoderConfig(factorized_embedding=True, embedding_rank=0)
    with pytest.raises(ValueError):
        NandiEncoderConfig(mlm_head="tied_factorized", classifier_head="mlm")


@pytest.mark.parametrize("model_id,hidden_size,expected_dims", MODELS)
def test_embedding_nandi_parity(vllm_runner, model_id, hidden_size, expected_dims):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    hf_model = (
        AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    with torch.inference_mode():
        raw_ref = torch.stack(
            [
                hf_model(**tok([p], return_tensors="pt").to("cuda"))
                .last_hidden_state.mean(dim=1)[0]
                .cpu()
                for p in PROMPTS
            ]
        )
    del hf_model
    torch.accelerator.empty_cache()

    with vllm_runner(
        model_id,
        runner="pooling",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    ) as vllm_model:
        mc = vllm_model.llm.llm_engine.model_config
        assert mc.attn_type == "encoder_only"
        assert mc.matryoshka_dimensions == expected_dims

        embs = vllm_model.embed(PROMPTS)
        assert torch.tensor(embs).shape == (len(PROMPTS), hidden_size)
        check_embeddings_close(
            embeddings_0_lst=F.normalize(raw_ref, dim=-1).tolist(),
            embeddings_1_lst=embs,
            name_0="hf_fp32",
            name_1="vllm_bf16",
            tol=1e-2,
        )

        embs_256 = vllm_model.embed(
            PROMPTS, pooling_params=PoolingParams(dimensions=256)
        )
        assert torch.tensor(embs_256).shape == (len(PROMPTS), 256)
        check_embeddings_close(
            embeddings_0_lst=F.normalize(raw_ref[:, :256], dim=-1).tolist(),
            embeddings_1_lst=embs_256,
            name_0="hf_fp32_256",
            name_1="vllm_bf16_256",
            tol=1e-2,
        )
