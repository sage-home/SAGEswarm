#!/usr/bin/env python3
"""
Each calibration constraint fits the dataset chosen for it in
HISTORY_MATCHING_PLAN.md (most recent, one survey per bin):

    SMF_z0                      Driver+22 GAMA
    SMF_z05 ... SMF_z40         COSMOS-Web, one redshift bin each
    SMF_Red_z035, SMF_Blue_z035 COSMOS2020 quiescent / star-forming, 0.2<z<0.5
    CSFRDH                      D'Silva+23 (direct, not inferred from the SMD)

and is compared with the snapshot nearest its data's redshift.

Usage:
    python3 tests/test_calibration_data.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src import constraints as C
from src import routines as r
from src.simulation_config import CONSTRAINT_TARGET_REDSHIFT

H0 = 0.73
SIM = dict(sim=1, boxsize=62.5, vol_frac=1.0, h0=H0, Omega0=0.25,
           age_alist_file=None)
DATA = os.path.join(os.path.dirname(__file__), '..', 'data')

COSMOSWEB_BINS = {
    'SMF_z05': (0.5, 0.8),
    'SMF_z10': (0.8, 1.1),
    'SMF_z20': (2.0, 2.5),
    'SMF_z30': (3.0, 3.5),
    'SMF_z40': (3.5, 4.5),
}


def _same(a, b):
    return all(np.allclose(x, y) for x, y in zip(a, b))


def test_smf_z0_is_driver22():
    got = C.SMF_z0(snapshot=63, **SIM).get_obs_x_y_err()
    assert _same(got, C._load_gama_driver2022(H0)), 'SMF_z0 is not Driver+22'
    return 'Driver+22, %d points' % len(got[0])


def test_smf_high_z_is_cosmosweb_one_bin():
    for name, (lo, hi) in COSMOSWEB_BINS.items():
        got = getattr(C, name)(snapshot=63, **SIM).get_obs_x_y_err()
        want = C._load_cosmosweb_smf('%.1f < z < %.1f' % (lo, hi), H0)
        assert _same(got, want), '%s is not COSMOS-Web %g<z<%g' % (name, lo, hi)
        zt = CONSTRAINT_TARGET_REDSHIFT[name]
        assert lo <= zt <= hi, '%s target z=%g outside its bin' % (name, zt)
    return 'COSMOS-Web, targets inside bins'


def _cosmos2020(kind):
    q = np.loadtxt(os.path.join(DATA, 'COSMOS2020',
                                'SMF_Farmer_v2.1_0.2z0.5_%s.txt' % kind))
    return q[:, 0], q[:, 2]


def test_red_blue_are_cosmos2020_at_z035():
    for name, kind in (('SMF_Red_z035', 'qg'), ('SMF_Blue_z035', 'sfg')):
        cls = getattr(C, name)
        x, y, dn, up = cls(snapshot=51, **SIM).get_obs_x_y_err()
        m, phi = _cosmos2020(kind)
        ok = phi > 0
        assert np.allclose(x, m[ok] + 2 * np.log10(0.7 / H0)), name + ' masses'
        assert np.allclose(y, np.log10(phi[ok]) + 3 * np.log10(H0 / 0.7)), name + ' phi'
        assert np.all(dn > 0) and np.all(up > 0), name + ' errors'
        assert CONSTRAINT_TARGET_REDSHIFT[name] == 0.35, name + ' target z'
    return 'COSMOS2020 qg/sfg, z=0.35'


def test_old_red_blue_names_still_parse():
    got = C.parse('SMF_Red_z0,SMF_Blue_z0', **SIM)
    assert isinstance(got[0], C.SMF_Red_z035), type(got[0])
    assert isinstance(got[1], C.SMF_Blue_z035), type(got[1])
    return 'SMF_Red_z0 / SMF_Blue_z0 are aliases'


def test_csfrdh_is_dsilva23():
    x, y, dn, up = C.CSFRDH(snapshot=[63], **SIM).get_obs_x_y_err()
    d = np.loadtxt(os.path.join(DATA, 'CSFH_DSILVA+23_Ver_Final.csv'))
    tL = np.array([r.z2tL(z, H0, 0.25, 0.75) for z in d[:, 3]])
    assert len(x) == len(d), '%d points, D\'Silva has %d' % (len(x), len(d))
    assert np.allclose(np.sort(x), np.sort(tL)), 'look-back times'
    # SFR density goes as h (L ~ h^-2, V ~ h^-3)
    assert np.allclose(y[np.argsort(x)], (d[:, 0] + np.log10(H0 / 0.7))[np.argsort(tL)])
    return "D'Silva+23, %d points" % len(x)


TESTS = [
    ('SMF_z0 = Driver+22',                 test_smf_z0_is_driver22),
    ('SMF_z05-z40 = COSMOS-Web',           test_smf_high_z_is_cosmosweb_one_bin),
    ('red/blue = COSMOS2020 at z=0.35',    test_red_blue_are_cosmos2020_at_z035),
    ('old red/blue names parse',           test_old_red_blue_names_still_parse),
    ("CSFRDH = D'Silva+23",                test_csfrdh_is_dsilva23),
]


def run_all():
    passed = failed = 0
    for label, fn in TESTS:
        try:
            print('  PASS  %s\n        %s' % (label, fn()))
            passed += 1
        except Exception as e:
            print('  FAIL  %s\n        %s: %s' % (label, type(e).__name__, e))
            failed += 1
    print('Results: %d passed, %d failed' % (passed, failed))
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if run_all() else 1)
