"""Expose the exact tensor consumed by the frozen LM head for text SFT."""
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as Base


class DeepseekV4ForCausalLM(Base):
    def _postprocess_output(self, hidden_states, input_ids, forward_batch):
        # In SGLang 6b374a55 the stock model passes pre-mHC states as
        # hidden_states_before_norm, which overrides the normalized 5120-D states.
        # This extractor has neither speculative decoding nor tail-only replay.
        if self.capture_aux_hidden_states or self._get_dspark_prefill_tail(forward_batch) is not None:
            raise RuntimeError("SFT requires full, non-speculative hidden states")
        normalized, _ = hidden_states
        return super()._postprocess_output((normalized, None), input_ids, forward_batch)


EntryClass = DeepseekV4ForCausalLM
