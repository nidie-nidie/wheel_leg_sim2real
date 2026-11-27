import math
import unittest

import torch

from recovery.single_pose_rewards import (
    compute_nonwheel_support_penalty,
    default_nonwheel_support_penalty_config,
)


class SinglePoseSupportPenaltyTests(unittest.TestCase):
    def setUp(self):
        self.parameters = {"control_dt_s": .02, **default_nonwheel_support_penalty_config()}
        self.force = torch.tensor([100.], dtype=torch.float64)
        self.weight = torch.tensor([100.], dtype=torch.float64)
        self.height = torch.tensor([.20], dtype=torch.float64)

    def evaluate(self, force=None, weight=None, height=None, **parameters):
        return compute_nonwheel_support_penalty(
            self.force if force is None else force,
            self.weight if weight is None else weight,
            self.height if height is None else height,
            **{**self.parameters, **parameters},
        )

    def test_configuration_returns_independent_exact_four_field_dictionaries(self):
        expected = {"weight_per_second": 20., "support_fraction_tolerance": .05,
                    "gate_start_height_m": .10, "gate_full_height_m": .18}
        first = default_nonwheel_support_penalty_config()
        self.assertEqual(first, expected)
        first["weight_per_second"] = 1.
        self.assertEqual(default_nonwheel_support_penalty_config(), expected)

    def test_free_contact_and_five_percent_tolerance_have_zero_penalty(self):
        force = torch.tensor([0., 4., 5., 5.0001], dtype=torch.float64)
        penalty, fraction, gate = self.evaluate(force, self.weight.expand(4), self.height.expand(4))
        torch.testing.assert_close(penalty[:3], torch.zeros(3, dtype=force.dtype), rtol=0, atol=0)
        self.assertLess(float(penalty[-1]), 0.)
        torch.testing.assert_close(fraction, force / 100.)
        torch.testing.assert_close(gate, torch.ones_like(force))

    def test_low_height_allows_required_support(self):
        height = torch.tensor([-.02, 0., .099, .10], dtype=torch.float64)
        penalty, fraction, gate = self.evaluate(self.force.expand(4), self.weight.expand(4), height)
        torch.testing.assert_close(penalty, torch.zeros_like(height), rtol=0, atol=0)
        torch.testing.assert_close(gate, torch.zeros_like(height), rtol=0, atol=0)
        torch.testing.assert_close(fraction, torch.ones_like(height))

    def test_height_gate_matches_independent_smoothstep_values(self):
        height = torch.tensor([.10, .12, .14, .16, .18, .30], dtype=torch.float64)
        penalty, _, gate = self.evaluate(self.force.expand(6), self.weight.expand(6), height)
        expected = torch.tensor([0., .15625, .5, .84375, 1., 1.], dtype=height.dtype)
        torch.testing.assert_close(gate, expected, rtol=0, atol=1e-14)
        torch.testing.assert_close(penalty, -.4 * expected, rtol=0, atol=1e-14)

    def test_load_is_proportional_above_tolerance_and_bounded_at_weight(self):
        force = torch.tensor([5., 28.75, 52.5, 76.25, 100., 250.], dtype=torch.float64)
        penalty, fraction, _ = self.evaluate(force, self.weight.expand(6), self.height.expand(6))
        torch.testing.assert_close(penalty, torch.tensor([0., -.1, -.2, -.3, -.4, -.4], dtype=force.dtype))
        self.assertEqual(float(fraction[-1]), 2.5)

    def test_actual_example_has_stronger_penalty_than_maximum_height_and_upright(self):
        penalty, fraction, gate = self.evaluate(
            torch.tensor([38.5], dtype=torch.float64), torch.tensor([106.73], dtype=torch.float64))
        expected = -.4 * ((38.5 / 106.73 - .05) / .95)
        self.assertAlmostEqual(float(penalty), expected, places=14)
        self.assertLess(float(penalty), -.06)
        self.assertAlmostEqual(float(fraction), 38.5 / 106.73, places=14)
        self.assertEqual(float(gate), 1.)

    def test_different_actual_weights_preserve_relative_load(self):
        weight = torch.tensor([10., 100., 200.], dtype=torch.float64)
        force = weight * .525
        penalty, fraction, _ = self.evaluate(force, weight, self.height.expand(3))
        torch.testing.assert_close(penalty, torch.full_like(weight, -.2))
        torch.testing.assert_close(fraction, torch.full_like(weight, .525))

    def test_same_force_has_smaller_penalty_for_heavier_robot(self):
        penalty, _, _ = self.evaluate(self.force.expand(2), torch.tensor([100., 200.], dtype=torch.float64),
                                      self.height.expand(2))
        self.assertLess(float(penalty[0]), float(penalty[1]))
        self.assertLess(float(penalty[1]), 0.)

    def test_dt_and_weight_scale_once(self):
        baseline = self.evaluate()[0]
        torch.testing.assert_close(baseline, torch.tensor([-.4], dtype=torch.float64))
        torch.testing.assert_close(self.evaluate(control_dt_s=.01)[0], baseline / 2)
        torch.testing.assert_close(self.evaluate(weight_per_second=40.)[0], baseline * 2)

    def test_huge_finite_contact_force_remains_bounded_and_preserves_dtype(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                force = torch.tensor([torch.finfo(dtype).max], dtype=dtype)
                penalty, fraction, gate = self.evaluate(force, self.weight.to(dtype), self.height.to(dtype))
                self.assertTrue(bool(torch.isfinite(fraction).all()))
                self.assertEqual(penalty.dtype, dtype)
                self.assertEqual(gate.dtype, dtype)
                self.assertEqual(penalty.device, force.device)
                self.assertAlmostEqual(float(penalty), -.4, places=6)

    def test_gate_and_penalty_are_monotonic_without_modifying_inputs(self):
        height = torch.linspace(.05, .23, 101, dtype=torch.float64)
        force = self.force.expand(101).clone()
        weight = self.weight.expand(101).clone()
        before = tuple(value.clone() for value in (force, weight, height))
        penalty, _, gate = self.evaluate(force, weight, height)
        self.assertTrue(bool((gate[1:] >= gate[:-1]).all()))
        self.assertTrue(bool((penalty[1:] <= penalty[:-1]).all()))
        for actual, expected in zip((force, weight, height), before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_function_preserves_local_derivative_inside_gate_and_load(self):
        force = torch.tensor([52.5], dtype=torch.float64, requires_grad=True)
        height = torch.tensor([.14], dtype=torch.float64, requires_grad=True)
        penalty, _, _ = self.evaluate(force, self.weight, height)
        derivative_force, derivative_height = torch.autograd.grad(penalty.sum(), (force, height))
        self.assertAlmostEqual(float(derivative_force), -.4 * .5 / 95., places=14)
        self.assertAlmostEqual(float(derivative_height), -.4 * .5 * 1.5 / .08, places=12)

    def test_rejects_non_tensor_and_non_floating_inputs(self):
        for force in ([100.], torch.tensor([100]), torch.tensor([100. + 0.j]), torch.tensor([True])):
            with self.subTest(force=force), self.assertRaises(TypeError):
                self.evaluate(force=force)

    def test_rejects_broadcasting_and_mismatched_shapes(self):
        for force in (torch.tensor(100.), torch.ones(1, 1), torch.ones(2)):
            with self.subTest(shape=force.shape), self.assertRaises(ValueError):
                self.evaluate(force=force.to(torch.float64))

    def test_rejects_mixed_dtypes(self):
        with self.assertRaises(ValueError):
            self.evaluate(force=self.force.float())

    def test_rejects_nonfinite_tensor_inputs(self):
        for name in ("force", "weight", "height"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(name=name, value=value), self.assertRaises(FloatingPointError):
                    self.evaluate(**{name: torch.tensor([value], dtype=torch.float64)})

    def test_rejects_negative_force_and_nonpositive_weight(self):
        for key, value in (("force", -1.), ("weight", 0.), ("weight", -1.)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.evaluate(**{key: torch.tensor([value], dtype=torch.float64)})

    def test_rejects_nonfinite_or_nonreal_parameters(self):
        for name in self.parameters:
            for value in (math.nan, math.inf, -math.inf, True, "0.02", None, 1j):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.evaluate(**{name: value})

    def test_rejects_nonpositive_time_or_weight(self):
        for name in ("control_dt_s", "weight_per_second"):
            for value in (0., -1.):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.evaluate(**{name: value})

    def test_rejects_invalid_tolerance_and_gate_endpoints(self):
        for value in (-.001, 1., 1.001):
            with self.subTest(tolerance=value), self.assertRaises(ValueError):
                self.evaluate(support_fraction_tolerance=value)
        for value in (.10, .09):
            with self.subTest(endpoint=value), self.assertRaises(ValueError):
                self.evaluate(gate_full_height_m=value)

    def test_rejects_finite_inputs_whose_ratio_overflows(self):
        with self.assertRaises(FloatingPointError):
            self.evaluate(torch.tensor([torch.finfo(torch.float32).max]),
                          torch.tensor([torch.finfo(torch.float32).tiny]), self.height.float())

    def test_rejects_overflowing_time_weight_product(self):
        with self.assertRaises(ValueError):
            self.evaluate(control_dt_s=1e308, weight_per_second=1e308)


if __name__ == "__main__":
    unittest.main()
