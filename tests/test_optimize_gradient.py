"""Unit tests for optimize/gradient.py (2026-08-09 audit items):
the adam_maximize return contract (best-tracking, history) and the
bounded/bounded_inv round trip -- previously exercised only indirectly."""

import jax.numpy as jnp
import pytest

from diffthg.optimize.gradient import adam_maximize, bounded, bounded_inv


def test_adam_return_contract_and_best_tracking():
    """Sharp-peak objective makes Adam overshoot, so the best iterate is NOT
    the final one -- kills the return-last-iterate mutant.  Also pins
    history length (steps + 1) and the u_best <-> f_best correspondence."""
    f = lambda u: -jnp.abs(u - 1.0) ** 0.5
    u_best, f_best, hist = adam_maximize(f, jnp.asarray(0.0), lr=0.5, steps=40)
    assert len(hist) == 41
    assert f_best == max(hist)
    assert float(f(u_best)) == pytest.approx(f_best, abs=1e-12)
    assert f_best > hist[-1] + 0.1, "best-tracking dead: best == final iterate"


def test_adam_return_times():
    f = lambda u: -(u**2)
    _, _, hist, times = adam_maximize(f, jnp.asarray(2.0), lr=0.2, steps=10,
                                      return_times=True)
    assert len(times) == len(hist) == 11
    assert all(b >= a for a, b in zip(times, times[1:]))


@pytest.mark.parametrize("hi", [0.005, 0.030])
def test_bounded_round_trip(hi):
    for frac in (1e-6, 0.1, 0.5, 0.9, 1 - 1e-6):
        x = hi * frac
        x_rt = float(bounded(bounded_inv(jnp.asarray(x), hi), hi))
        assert abs(x_rt - x) < 1e-9 * hi
    # ordering: larger x -> larger logit (kills a negated-inverse mutant)
    assert float(bounded_inv(jnp.asarray(0.9 * hi), hi)) > \
           float(bounded_inv(jnp.asarray(0.1 * hi), hi))
