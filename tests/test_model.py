import unittest

import torch

from turn_detection.model import EndpointHead, WHISPER_INPUT_SAMPLES, left_pad_waveform, pool_encoder_states
from scripts.train import stratified_split


class ModelTests(unittest.TestCase):
    def test_pooling_shape(self):
        hidden = torch.randn(3, 400, 384)
        pooled = pool_encoder_states(hidden)
        self.assertEqual(tuple(pooled.shape), (3, 1152))

    def test_endpoint_head_shape_and_parameter_budget(self):
        head = EndpointHead()
        output = head(torch.randn(4, 1152))
        self.assertEqual(tuple(output.shape), (4,))
        self.assertLess(sum(parameter.numel() for parameter in head.parameters()), 200_000)

    def test_waveform_is_left_padded_for_whisper(self):
        waveform = left_pad_waveform(torch.ones(16_000).numpy())
        self.assertEqual(len(waveform), WHISPER_INPUT_SAMPLES)
        self.assertEqual(float(waveform[-1]), 1.0)
        self.assertEqual(float(waveform[0]), 0.0)

    def test_stratified_split_preserves_every_stratum(self):
        records = [
            {"candidate_id": f"{language}-{label}-{index}", "language_mode": language, "label": label}
            for language in ("hi", "en")
            for label in (0, 1)
            for index in range(5)
        ]
        train_indices, validation_indices = stratified_split(records, 0.2, 42)
        self.assertEqual(len(validation_indices), 4)
        self.assertEqual(len(train_indices), 16)
        validation_strata = {(records[index]["language_mode"], records[index]["label"]) for index in validation_indices}
        self.assertEqual(len(validation_strata), 4)


if __name__ == "__main__":
    unittest.main()
