"""DeepSeek's native checkpoint to HF conversion, from Transformers PR #48721.

The pinned Transformers 5.19 core has the conversion engine and native FP8/FP4
quantizer but does not ship this model's mapping. Keep the rules as data so they
can be tested without importing Transformers, then build the real upstream
objects only when the vendored model is registered.
"""

import re


DEEPSEEK_V41_RENAMES = (
    (r"^layers\.(\d+)\.engram\.embed\.", r"engram_tables.\1."),
    (r"\.attn\.", r".self_attn."),
    (r"\.ffn\.", r".mlp."),
    (r"^embed\.weight$", "embed_tokens.weight"),
    (r"^head\.weight$", "lm_head.weight"),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"),
    (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"),
    (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"),
    (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"),
    (r"\.wq_a\.", ".q_a_proj."),
    (r"\.q_norm\.", ".q_a_norm."),
    (r"\.wq_b\.", ".q_b_proj."),
    (r"\.self_attn\.wkv\.", ".self_attn.kv_proj."),
    (r"\.compressor\.wkv\.", ".compressor.kv_proj."),
    (r"\.compressor\.wgate\.", ".compressor.gate_proj."),
    (r"\.compressor\.norm\.", ".compressor.kv_norm."),
    (r"\.indexer\.wk\.", ".indexer.k_proj."),
    (r"\.wo_a\.", ".o_a_proj."),
    (r"\.wo_b\.", ".o_b_proj."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.gate\.bias_vl$", ".gate.e_score_correction_bias_vl"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
)


def rename_native_key(key):
    """Apply the model mapping and the FP8 quantizer's global scale rename."""
    for source, target in DEEPSEEK_V41_RENAMES:
        key = re.sub(source, target, key)
    if key.endswith(".scale"):
        return key[: -len(".scale")] + ".weight_scale_inv"
    return key


def register_deepseek_v41_conversion():
    """Register the exact PR #48721 text-backbone conversion with HF."""
    from transformers.conversion_mapping import (
        Concatenate,
        MergeModulelist,
        WeightConverter,
        WeightRenaming,
        register_checkpoint_conversion_mapping,
    )

    renames = [
        WeightRenaming(source_patterns=source, target_patterns=target)
        for source, target in DEEPSEEK_V41_RENAMES
    ]
    experts = [
        WeightConverter(
            source_patterns=[r"\.experts.*.w1.weight", r"\.experts.*.w3.weight"],
            target_patterns=r"\.experts.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"\.experts.*.w2.weight",
            target_patterns=r"\.experts.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
    ]
    rules = renames + experts
    register_checkpoint_conversion_mapping("deepseek_v41_text", rules)
    return rules
