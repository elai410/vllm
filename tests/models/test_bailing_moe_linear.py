# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import PreTrainedConfig

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.models.bailing_moe_linear import BailingMoeV25


@pytest.mark.parametrize("expert_bias", [True, False])
@override_parallel_groups(SingleRankGroup())
def test_routing_without_score_function(expert_bias: bool):
    """Biased routing scores experts with sigmoid, unbiased with softmax."""
    config = PreTrainedConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=0,
        norm_topk_prob=False,
        moe_router_enable_expert_bias=expert_bias,
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        moe = BailingMoeV25(config)
    if expert_bias:
        # Moves expert 5 past 6 on sigmoid scores, but not on softmax scores.
        moe.gate.expert_bias.data = 0.1 * torch.eye(8)[5]

    logits = torch.arange(8.0).unsqueeze(0)
    weights, ids = moe.experts.router.select_experts(torch.empty(1, 32), logits)

    assert set(ids[0].tolist()) == ({5, 7} if expert_bias else {6, 7})
    scores = logits.sigmoid() if expert_bias else logits.softmax(dim=-1)
    torch.testing.assert_close(weights, scores.gather(1, ids.long()))
