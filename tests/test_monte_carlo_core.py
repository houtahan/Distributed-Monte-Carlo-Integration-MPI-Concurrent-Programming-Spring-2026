import math
import unittest

from monte_carlo_core import compute_partial_sum, distribute_samples, estimate_integral


class SampleDistributionTests(unittest.TestCase):
    def test_even_distribution(self):
        self.assertEqual(distribute_samples(12, 3), [4, 4, 4])

    def test_remainder_goes_to_first_workers(self):
        counts = distribute_samples(10, 3)
        self.assertEqual(counts, [4, 3, 3])
        self.assertEqual(sum(counts), 10)

    def test_more_workers_than_samples(self):
        self.assertEqual(distribute_samples(2, 4), [1, 1, 0, 0])

    def test_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            distribute_samples(0, 2)

    def test_invalid_worker_count(self):
        with self.assertRaises(ValueError):
            distribute_samples(10, 0)


class MonteCarloHelperTests(unittest.TestCase):
    def test_seed_makes_worker_sum_reproducible(self):
        first = compute_partial_sum(2.0, 1000, 12345)
        second = compute_partial_sum(2.0, 1000, 12345)
        self.assertEqual(first, second)

    def test_different_seeds_produce_different_streams(self):
        first = compute_partial_sum(2.0, 1000, 12345)
        second = compute_partial_sum(2.0, 1000, 12346)
        self.assertNotEqual(first, second)

    def test_estimator(self):
        self.assertAlmostEqual(estimate_integral(2.0, 500.0, 1000), 1.0)

    def test_zero_samples_rejected(self):
        with self.assertRaises(ValueError):
            estimate_integral(2.0, 0.0, 0)

    def test_non_finite_limit_rejected(self):
        with self.assertRaises(ValueError):
            compute_partial_sum(math.inf, 10, 1)


if __name__ == "__main__":
    unittest.main()
