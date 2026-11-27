from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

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


@pytest.mark.parametrize(
    ("beam_size", "eos_id", "stop_token"),
    [(None, 2, 2), (2, 2, 2), (2, (1, 2), 1)],
)
def test_decoder_stops_when_first_token_is_eos(beam_size, eos_id, stop_token):
    class DecoderSession:
        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, inputs):
            np.testing.assert_array_equal(inputs["input_ids"], [[2]])
            logits = np.zeros((1, 1, 3))
            logits[0, 0, stop_token] = 4.0
            return [logits]

    tokens = batched_beam_search_with_past_new(
        DecoderSession(), "input_ids", np.array([[2]]), {}, {},
        max_length=5, beam_size=beam_size, eos_id=eos_id,
    )
    np.testing.assert_array_equal(tokens, [[stop_token]])


def test_decoder_does_not_expand_finished_beams_and_keeps_parent_caches():
    feeds = []

    class DecoderSession:
        def get_outputs(self):
            return [SimpleNamespace(name=name) for name in ("logits", "present.0.key")]

        def run(self, output_names, inputs):
            feeds.append(inputs.copy())
            if len(feeds) == 1:
                return [np.array([[[4.0, 2.0, 0.0]]]), np.array([[[[7.0]]]])]
            if len(feeds) == 2:
                return [np.array([[[4.0, 3.0, 3.5]], [[4.0, 0.0, 0.0]]]), np.array([[[[10.0]]], [[[20.0]]]])]
            np.testing.assert_array_equal(inputs["input_ids"], [[0]])
            np.testing.assert_array_equal(inputs["position_ids"], [[3]])
            np.testing.assert_array_equal(inputs["past_key_values.0.key"], [[[[10.0]]]])
            return [np.array([[[0.0, 0.0, 8.0]]]), np.array([[[[30.0]]]])]

    tokens = batched_beam_search_with_past_new(
        DecoderSession(), "input_ids", np.array([[99]]),
        {"position_ids": np.array([[1]]), "past_key_values.0.key": create_init_past_key_values(1, 1)},
        {"present.0.key": "past_key_values.0.key"},
        max_length=3, beam_size=2, eos_id=2,
    )
    np.testing.assert_array_equal(tokens, [[0, 0, 2]])


def test_decoder_passes_batched_cache_without_copying_unchanged_rows():
    self_input = "past_key_values.0.decoder.key"
    cross_input = "past_key_values.0.encoder.key"
    first_cache = np.array([[[[7.0]]]])
    second_cache = np.array([[[[8.0]]], [[[9.0]]]])
    empty_cache = create_init_past_key_values(1, 1)
    missing_output = np.empty((0, 1, 1, 1))

    class DecoderSession:
        cross_cache = None

        def get_outputs(self):
            return [
                SimpleNamespace(name=name)
                for name in ("logits", "present.0.decoder.key", "present.0.encoder.key")
            ]

        def run(self, output_names, inputs):
            if not inputs["use_cache_branch"][0]:
                logits = np.array([[[3.0, 0.0, 0.0], [5.0, 4.0, 0.0]]])
                self.prefill_logits = ref(logits)
                return [logits, first_cache, first_cache]
            assert self.prefill_logits() is None
            if self.cross_cache is None:
                self.cross_cache = inputs[cross_input]
                np.testing.assert_array_equal(self.cross_cache, np.repeat(first_cache, 2, axis=0))
                logits = np.array([[[6.0, 0.0, -10.0]], [[6.0, 0.0, -10.0]]])
                return [logits, second_cache, missing_output]
            assert inputs[cross_input] is self.cross_cache
            assert inputs[self_input] is second_cache
            return [np.array([[[0.0, 0.0, 8.0]], [[0.0, 0.0, 8.0]]]), second_cache, missing_output]

    tokens = batched_beam_search_with_past_new(
        DecoderSession(), "input_ids", np.array([[99]]),
        {self_input: empty_cache, cross_input: empty_cache, "use_cache_branch": np.array([False])},
        {"present.0.decoder.key": self_input, "present.0.encoder.key": cross_input},
        max_length=3, beam_size=2, eos_id=2,
    )
    np.testing.assert_array_equal(tokens, [[0, 0, 2]])
