# SPDX-License-Identifier: Apache-2.0
"""One rank of tests/test_bailing_pipeline_forward.py (ring backend over loopback).

Builds the vendored Ling 3.0 Flash ``bailing_hybrid`` model with identical
weights on every rank, records the single-process forward, then pipelines the
same model and checks that the split forward (prefill chunks + single-token
decode, with caches) reproduces it on every rank.
"""

import json
import sys

import mlx.core as mx

CONFIG = dict(
    model_type="bailing_hybrid",
    architectures=["BailingHybridForCausalLM"],
    hidden_size=32,
    intermediate_size=64,
    moe_intermediate_size=16,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    num_experts=2,
    num_experts_per_tok=1,
    num_shared_experts=0,
    n_group=1,
    topk_group=1,
    first_k_dense_replace=1,
    layer_group_size=3,
    group_norm_size=1,
    vocab_size=128,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    max_position_embeddings=256,
    routed_scaling_factor=1.0,
    head_dim=8,
    kv_lora_rank=8,
    qk_rope_head_dim=4,
    qk_nope_head_dim=4,
    v_head_dim=4,
    short_conv_kernel_size=3,
)


def main() -> int:
    group = mx.distributed.init(backend="ring", strict=True)

    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    assert apply_bailing_hybrid_patch()
    import mlx_lm.models.bailing_hybrid as bailing_hybrid

    mx.random.seed(7)
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(CONFIG))
    mx.eval(model.parameters())

    prompt = mx.array([[3, 9, 27, 81, 5, 15, 45, 7]])
    steps = [prompt[:, :5], prompt[:, 5:7], prompt[:, 7:8]]

    def run(m):
        cache = m.make_cache()
        outs = []
        for chunk in steps:
            out = m(chunk, cache=cache)
            mx.eval(out)
            outs.append(out)
        return outs

    reference = run(model)

    model.model.pipeline(group)
    assert model.model.pipeline_size == group.size()
    cache = model.make_cache()
    for ref, chunk in zip(reference, steps):
        out = model(chunk, cache=cache)
        mx.eval(out)
        assert mx.allclose(ref, out, atol=1e-4).item(), (
            f"rank {group.rank()}: split logits differ, max abs "
            f"{mx.abs(ref - out).max().item()}"
        )
    print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
