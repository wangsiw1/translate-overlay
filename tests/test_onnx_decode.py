from types import SimpleNamespace

import numpy as np

from translate_overlay.utils.onnx_decode import (
    batched_beam_search_with_past_new,
    create_init_past_key_values,
)


def test_decoder_prefills_then_reuses_cache_until_eos():
    feeds = []

    class DecoderSession:
        def get_outputs(self):
            return [SimpleNamespace(name="logits"), SimpleNamespace(name="present.0.key")]

        def run(self, output_names, inputs):
            feeds.append(inputs.copy())
            if len(feeds) == 1:
                return [np.array([[[0.0, 4.0, -1.0]]]), np.array([[[[7.0], [8.0]]]])]
            return [np.array([[[0.0, -1.0, 4.0]]]), np.array([[[[7.0], [8.0], [9.0]]]])]

    tokens = batched_beam_search_with_past_new(
        DecoderSession(),
        "input_ids",
        np.array([[10, 11]]),
        {
            "position_ids": np.array([[1, 2]]),
            "past_key_values.0.key": create_init_past_key_values(1, 1),
        },
        {"present.0.key": "past_key_values.0.key"},
        max_length=5,
        beam_size=1,
        eos_id=2,
    )

    np.testing.assert_array_equal(tokens, [[1, 2]])
    prefill, cached = feeds
    np.testing.assert_array_equal(prefill["input_ids"], [[10, 11]])
    assert prefill["past_key_values.0.key"].shape == (1, 1, 0, 1)
    np.testing.assert_array_equal(cached["input_ids"], [[1]])
    np.testing.assert_array_equal(cached["position_ids"], [[3]])
    np.testing.assert_array_equal(cached["past_key_values.0.key"], [[[[7.0], [8.0]]]])
