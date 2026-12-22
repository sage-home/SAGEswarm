#!/usr/bin/env python3
"""
A mass function is not scored where the box cannot measure it.

An observed density phi means phi * dm * V objects per bin in the simulated
volume.  Below MIN_OBJECTS_PER_BIN (5) the model bin is empty or one object,
so the point compares the data with a floor, not with the physics.  On
mini-Millennium that was 72-80% of the BHMF chi2.  The cut uses the box's own
volume, so it relaxes by itself on a larger box (miniUchuu).

SMD is scored only up to z = 8, where output snapshots exist; beyond that the
model was held flat.

Usage:
    python3 tests/test_box_limit.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src import constraints as C

MINI = dict(sim=1, boxsize=62.5, vol_frac=1.0, h0=0.73, Omega0=0.25,
            age_alist_file=None)
BIG = dict(MINI, boxsize=400.0)


def _scored_x(cls, sim, x_obs, y_obs):
    """x of the observed points get_data keeps, with the model stubbed out."""
    c = cls(snapshot=[63], **sim)
    c.domain = (x_obs.min(), x_obs.max())
    n = np.ones_like(x_obs) * 0.1
    c._load_model_data = lambda *a: (sim['h0'], sim['Omega0']) + (None,) * 30
    c.get_obs_x_y_err = lambda: (x_obs, y_obs, n, n)
    c.get_sage_x_y = lambda: (np.zeros(1), np.zeros(1))
    c.get_model_x_y = lambda *a: (x_obs, y_obs - 0.1, np.zeros_like(x_obs))
    c.output_dir = None
    y_obs_sel, _, _ = c.get_data(None, [0])
    return x_obs[np.isin(y_obs, y_obs_sel)]


def test_drops_points_below_five_per_bin():
    vol = (62.5 / 0.73) ** 3
    floor = np.log10(C.MIN_OBJECTS_PER_BIN / (C.BHMF_z0.bin_width * vol))
    x = np.array([8.0, 9.0, 9.5, 10.0])
    y = np.array([floor + 1.0, floor + 0.01, floor - 0.01, floor - 2.0])
    kept = _scored_x(C.BHMF_z0, MINI, x, y)
    assert list(kept) == [8.0, 9.0], kept
    return 'kept %s of %s (floor log phi = %.2f)' % (list(kept), list(x), floor)


def test_larger_box_keeps_more():
    vol = (62.5 / 0.73) ** 3
    floor = np.log10(C.MIN_OBJECTS_PER_BIN / (C.BHMF_z0.bin_width * vol))
    x = np.array([8.0, 9.5])
    y = np.array([floor + 1.0, floor - 0.5])
    assert len(_scored_x(C.BHMF_z0, MINI, x, y)) == 1
    assert len(_scored_x(C.BHMF_z0, BIG, x, y)) == 2
    return 'a 400 Mpc/h box keeps the point a 62.5 Mpc/h box drops'


def test_not_a_mass_function_is_untouched():
    x = np.array([9.5, 10.5, 11.5])
    y = np.array([7.0, 8.0, 9.0])
    assert len(_scored_x(C.BHBM, MINI, x, y)) == 3
    return 'BHBM (no bin width): all points kept'


def test_smd_domain_capped_at_z8():
    assert C.SMD.domain == (0.0, 8.0), C.SMD.domain
    return 'SMD domain %s' % (C.SMD.domain,)


TESTS = [
    ('drops points below 5 objects per bin', test_drops_points_below_five_per_bin),
    ('larger box keeps more',                test_larger_box_keeps_more),
    ('non mass functions untouched',         test_not_a_mass_function_is_untouched),
    ('SMD scored to z=8 only',               test_smd_domain_capped_at_z8),
]


def run_all():
    passed = failed = 0
    for label, fn in TESTS:
        try:
            print('  PASS  %s\n        %s' % (label, fn()))
            passed += 1
        except BaseException as e:
            print('  FAIL  %s\n        %s: %s' % (label, type(e).__name__, e))
            failed += 1
    print('Results: %d passed, %d failed' % (passed, failed))
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if run_all() else 1)
