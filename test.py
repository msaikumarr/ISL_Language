"""
Tests for the sign language video-to-sentence system.
Tests the configuration, preprocessing, models and training utilities.
"""

import os
import sys
import unittest
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config, Config


class TestConfig(unittest.TestCase):
    """Test configuration module."""

    def test_config_creation(self):
        """Test that config can be created."""
        config = get_config()
        self.assertIsInstance(config, Config)

    def test_config_paths(self):
        """Test path configuration."""
        config = get_config()
        self.assertTrue(os.path.isabs(config.paths.output_dir))
        self.assertTrue(config.paths.features_dir.startswith(config.paths.output_dir))

    def test_config_hyperparameters(self):
        """Test hyperparameter values are valid."""
        config = get_config()
        self.assertGreater(config.model.learning_rate, 0)
        self.assertGreater(config.dataset.batch_size, 0)
        self.assertEqual(len(config.model.tcn.dilation_rates), config.model.tcn.num_layers)

    def test_feature_layout(self):
        """Model input size follows the feature layout."""
        config = get_config()
        self.assertEqual(config.model.tcn.input_size, config.mediapipe.features_per_frame)


class TestPreprocessing(unittest.TestCase):
    """Test normalisation, derived features and augmentation on fake landmarks."""

    def setUp(self):
        from data.preprocessing import FeatureNormalizer, DataAugmenter
        self.config = get_config()
        self.normalizer = FeatureNormalizer(self.config)
        self.augmenter = DataAugmenter(self.config)
        rng = np.random.default_rng(0)
        self.raw = rng.random((40, self.config.mediapipe.base_features_per_frame)).astype(np.float32)

    def test_model_input_shape(self):
        features = self.normalizer.normalize_features(self.raw)
        self.assertEqual(features.shape, self.raw.shape)
        model_input = self.normalizer.add_temporal_derivatives(self.normalizer.add_hand_shape(features))
        self.assertEqual(model_input.shape, (40, self.config.mediapipe.features_per_frame))
        self.assertTrue(np.isfinite(model_input).all())

    def test_augmentation_keeps_feature_count(self):
        features = self.normalizer.normalize_features(self.raw)
        augmented = self.augmenter.augment(features, np.random.default_rng(1))
        self.assertEqual(augmented.shape[1], features.shape[1])
        self.assertGreater(len(augmented), 0)


class TestIncludeDataset(unittest.TestCase):
    """Test INCLUDE helpers that need no network."""

    def test_word_from_label(self):
        from data.include_dataset import word_from_label
        self.assertEqual(word_from_label('61. Father'), 'Father')
        self.assertEqual(word_from_label('46. you (plural)'), 'you (plural)')
        self.assertEqual(word_from_label('Hello'), 'Hello')

    def test_include_dirs(self):
        from data.include_dataset import include_dirs
        config = get_config()
        dirs = include_dirs(config, 50)
        self.assertTrue(dirs['features'].startswith(dirs['output']))
        self.assertEqual(os.path.basename(dirs['features']), os.path.basename(config.paths.features_dir))


class TestTCNModel(unittest.TestCase):
    """Test TCN module."""

    def setUp(self):
        from models.tcn import TCNEncoder, TCNBlock, CausalConv1d
        self.TCNEncoder = TCNEncoder
        self.TCNBlock = TCNBlock
        self.CausalConv1d = CausalConv1d
        self.config = get_config()

    def test_causal_conv1d(self):
        """Test causal convolution maintains causality."""
        conv = self.CausalConv1d(64, 64, kernel_size=3, dilation=2)

        x = torch.randn(2, 64, 100)
        y = conv(x)

        # Output should have same length as input
        self.assertEqual(x.shape[2], y.shape[2])

    def test_tcn_block(self):
        """Test TCN block."""
        block = self.TCNBlock(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            dilation=2,
            dropout=0.1
        )

        x = torch.randn(2, 64, 100)
        y = block(x)

        self.assertEqual(y.shape, (2, 128, 100))

    def test_tcn_encoder(self):
        """Test full TCN encoder."""
        tcn_config = self.config.model.tcn
        encoder = self.TCNEncoder(tcn_config)

        batch_size = 4
        seq_len = 100
        x = torch.randn(batch_size, seq_len, tcn_config.input_size)

        output = encoder(x)

        self.assertEqual(output.shape, (batch_size, seq_len, tcn_config.hidden_size))
        print(f"✓ TCN receptive field: {encoder.receptive_field}")


class TestSignClassifier(unittest.TestCase):
    """Test the word-sign classifier and its batching."""

    def test_forward_and_padding(self):
        from models.sign_classifier import SignClassifier
        from data.sign_dataset import collate_signs
        config = get_config()
        model = SignClassifier(config.model, num_classes=50).eval()
        dim = config.mediapipe.features_per_frame
        clips = [(torch.randn(30, dim), 3), (torch.randn(18, dim), 7)]
        features, lengths, labels = collate_signs(clips)
        self.assertEqual(features.shape, (2, 30, dim))
        self.assertEqual(lengths.tolist(), [30, 18])
        with torch.no_grad():
            logits = model(features, lengths)
            alone = model(clips[1][0][None], torch.tensor([18]))
        self.assertEqual(logits.shape, (2, 50))
        # Padding must not change a clip's prediction
        self.assertTrue(torch.allclose(logits[1], alone[0], atol=1e-4))

    def test_training_step(self):
        from models.sign_classifier import SignClassifier
        config = get_config()
        model = SignClassifier(config.model, num_classes=10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        features = torch.randn(4, 25, config.mediapipe.features_per_frame)
        loss = torch.nn.functional.cross_entropy(model(features, torch.tensor([25, 20, 15, 10])),
                                                 torch.tensor([0, 1, 2, 3]))
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))


class TestSegmentation(unittest.TestCase):
    """
    Splitting a sequence into signs at the rests between them. The fake wrists
    jump between rest and raised in one frame, so the height tests switch the
    speed condition off.
    """

    def _sequence(self, raised_runs, length):
        """Fake features: wrists at rest (y=1.6) except in the given [start, end) runs."""
        config = get_config()
        features = np.zeros((length, config.mediapipe.base_features_per_frame), dtype=np.float32)
        features[:, [13, 16]] = 1.6
        for start, end in raised_runs:
            features[start:end, 13] = 0.4
        return config, features

    def test_signs_between_rests(self):
        from utils.segmentation import find_sign_segments
        config, features = self._sequence([(5, 20), (30, 50)], 60)
        segments = find_sign_segments(features, config, context=3, max_rest_speed=None)
        self.assertEqual(segments, [(2, 23), (27, 53)])

    def test_neighbours_share_a_short_rest(self):
        from utils.segmentation import find_sign_segments
        config, features = self._sequence([(0, 10), (13, 25)], 30)
        segments = find_sign_segments(features, config, context=3, max_rest_speed=None)
        self.assertEqual(len(segments), 2)
        self.assertLessEqual(segments[0][1], segments[1][0])  # no overlap

    def test_low_but_moving_hand_is_not_a_rest(self):
        from utils.segmentation import find_sign_segments
        # Sign raised for frames 5-15, then the hand keeps moving while partly lowered (15-25)
        config, features = self._sequence([(5, 15)], 40)
        features[15:25, 13] = 1.25 + 0.2 * (np.arange(10) % 2)   # 1.25 / 1.45, moving 0.2 per frame
        self.assertEqual(find_sign_segments(features, config, context=0, max_rest_speed=None), [(5, 15)])
        moving = find_sign_segments(features, config, context=0, max_rest_speed=0.1)
        self.assertEqual(len(moving), 1)
        self.assertGreaterEqual(moving[0][1], 24)

    def test_fully_lowered_moving_hand_is_a_rest(self):
        from utils.segmentation import find_sign_segments
        # Two signs with a quick pass through the resting position (moving, but fully down)
        config, features = self._sequence([(5, 15), (17, 27)], 35)
        features[15:17, 13] = [1.55, 1.65]
        segments = find_sign_segments(features, config, context=0, max_rest_speed=0.1)
        self.assertEqual(len(segments), 2)

    def test_short_rest_and_twitch_ignored(self):
        from utils.segmentation import find_sign_segments
        # 1-frame dip inside a sign must not split it; a 2-frame twitch is not a sign
        config, features = self._sequence([(5, 15), (16, 25), (40, 42)], 50)
        self.assertEqual(len(find_sign_segments(features, config, max_rest_speed=None)), 1)


class TestSentenceBuilder(unittest.TestCase):
    """Prompt building and the missing-sign check (no language model needed)."""

    def test_unsure_sign_shows_alternatives(self):
        from sentence_builder import describe_signs
        signs = [{'word': 'I', 'confidence': 0.95, 'top': [('I', 0.95)]},
                 {'word': 'Hat', 'confidence': 0.4, 'top': [('Hat', 0.4), ('Fall', 0.3)]}]
        self.assertEqual(describe_signs(signs), "I | Hat / Fall (unsure)")

    def test_missing_signs(self):
        from sentence_builder import missing_signs
        self.assertEqual(missing_signs(['I', 'happy', 'small little', 'Good Morning'],
                                       "Good morning, I am a little happier."), [])
        self.assertEqual(missing_signs(['long', 'Window', 'hot'], "The window is hot."), ['long'])
        unsure = [{'word': 'Hat', 'confidence': 0.4, 'top': [('Hat', 0.4), ('Fall', 0.3)]}]
        self.assertEqual(missing_signs(unsure, "Leaves fall."), [])

    def test_fallback_without_model(self):
        from sentence_builder import SentenceBuilder
        builder = SentenceBuilder("local", model="no-such-org/no-such-model-for-tests")
        self.assertEqual(builder.build(["I", "happy"]), "I happy.")
        self.assertIsNotNone(builder.last_error)


class TestTrainingUtils(unittest.TestCase):
    """Test training utilities."""

    def setUp(self):
        from utils.training_utils import (
            AverageMeter, EarlyStopping,
            get_optimizer, count_parameters
        )
        self.AverageMeter = AverageMeter
        self.EarlyStopping = EarlyStopping
        self.get_optimizer = get_optimizer
        self.count_parameters = count_parameters

    def test_average_meter(self):
        """Test AverageMeter."""
        meter = self.AverageMeter()

        meter.update(1.0)
        meter.update(2.0)
        meter.update(3.0)

        self.assertEqual(meter.count, 3)
        self.assertEqual(meter.avg, 2.0)
        self.assertEqual(meter.val, 3.0)

    def test_early_stopping_min_mode(self):
        """Test EarlyStopping in min mode."""
        es = self.EarlyStopping(patience=3, mode='min', verbose=False)

        # Improving scores
        self.assertFalse(es(1.0))
        self.assertFalse(es(0.9))
        self.assertFalse(es(0.8))

        # Stagnating scores
        self.assertFalse(es(0.85))
        self.assertFalse(es(0.82))
        self.assertFalse(es(0.81))
        self.assertTrue(es(0.80))  # Should trigger after patience

    def test_early_stopping_max_mode(self):
        """Test EarlyStopping in max mode."""
        es = self.EarlyStopping(patience=2, mode='max', verbose=False)

        self.assertFalse(es(0.5))
        self.assertFalse(es(0.6))
        self.assertFalse(es(0.55))  # Not improving
        self.assertFalse(es(0.58))  # Still not improving
        self.assertTrue(es(0.57))  # Trigger

    def test_count_parameters(self):
        """Test parameter counting."""
        model = torch.nn.Linear(100, 50)

        counts = self.count_parameters(model)

        self.assertIn('total', counts)
        self.assertIn('trainable', counts)
        self.assertEqual(counts['total'], 100 * 50 + 50)  # weights + bias


def run_tests(verbosity=2):
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    test_classes = [
        TestConfig,
        TestPreprocessing,
        TestIncludeDataset,
        TestTCNModel,
        TestSignClassifier,
        TestSegmentation,
        TestSentenceBuilder,
        TestTrainingUtils,
    ]

    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")

    if result.wasSuccessful():
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed.")
        for test, traceback in result.failures + result.errors:
            print(f"\nFailed: {test}")
            print(traceback)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run tests for the sign language system")
    parser.add_argument('--verbose', '-v', action='count', default=2,
                        help='Increase verbosity (can be used multiple times)')
    parser.add_argument('--test', '-t', type=str, default=None,
                        help='Run specific test class (e.g., TestPreprocessing)')

    args = parser.parse_args()

    if args.test:
        # Run specific test class
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()

        test_class = globals().get(args.test)
        if test_class:
            suite.addTests(loader.loadTestsFromTestCase(test_class))
            runner = unittest.TextTestRunner(verbosity=args.verbose)
            runner.run(suite)
        else:
            print(f"Test class '{args.test}' not found.")
            print("Available test classes:")
            for name in list(globals()):
                if name.startswith('Test'):
                    print(f"  - {name}")
    else:
        run_tests(verbosity=args.verbose)
