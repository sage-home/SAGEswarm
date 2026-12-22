#!/usr/bin/env python3
"""
PSO diagnostic plots use plasma/magma colours only.

Usage:
    python3 tests/test_plot_colours.py
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _in_plasma_or_magma(rgb, tol=0.02):
    rgb = np.asarray(rgb)[:3]
    for name in ('plasma', 'magma'):
        ref = plt.get_cmap(name)(np.linspace(0, 1, 1001))[:, :3]
        if np.min(np.abs(ref - rgb).max(axis=1)) < tol:
            return True
    return False


def test_constraint_diagnostic_in_plasma():
    import tempfile
    from src import constraints as C
    c = C.SMF_z0(snapshot=63, sim=1, boxsize=62.5, vol_frac=1.0, h0=0.73,
                 Omega0=0.25, age_alist_file=None)
    x = np.linspace(9, 11.5, 6); y = -2 - (x - 9)
    seen = []
    real_savefig = plt.savefig

    def grab(*a, **k):
        for ax in plt.gcf().axes:
            for ln in ax.get_lines():
                for col in (ln.get_color(), ln.get_markerfacecolor()):
                    if col not in ('none', None):
                        seen.append(matplotlib.colors.to_rgb(col))
            for coll in ax.collections:
                seen.extend(map(tuple, coll.get_edgecolor()[:, :3]))
    plt.savefig = grab
    try:
        with tempfile.TemporaryDirectory() as d:
            c.plot_diagnostic(x, y, y * 0 + .1, y * 0 + .1, x, y - .1, y - .1,
                              x, y, y - .1, y * 0 + .1, d)
    finally:
        plt.savefig = real_savefig
    bad = {tuple(np.round(s, 2)) for s in seen if not _in_plasma_or_magma(s)}
    assert not bad, 'non-plasma/magma colours: %s' % sorted(bad)
    return '%d colours checked, all plasma/magma' % len(seen)


def test_no_other_colours_in_plotting_source():
    """Plotting code names no colormap but plasma/magma and no named colour
    (white allowed for edges on a white background)."""
    import re
    root = os.path.join(os.path.dirname(__file__), '..', 'src')
    allowed_cmaps = {'plasma', 'plasma_r', 'magma', 'magma_r'}
    named = re.compile(r"""\b(?:color|c|colors|facecolor|edgecolor|edgecolors|mec|mfc|hist_edgecolor)\s*=\s*['"]([^'"]+)['"]""")
    cmaps = re.compile(r"""(?:cmap\s*=\s*['"]([A-Za-z_]+)['"]|get_cmap\(\s*['"]([A-Za-z_]+)['"]|plt\.cm\.(?!ScalarMappable)([A-Za-z_]+)|\bcm\.(?!ScalarMappable|get_cmap)([A-Za-z_]+))""")
    hexes = re.compile(r"""['"]#[0-9a-fA-F]{6}['"]""")
    bad = []
    for f in ('diagnostics.py', 'constraints.py'):
        for n, line in enumerate(open(os.path.join(root, f)), 1):
            if line.lstrip().startswith('#'):
                continue
            for v in named.findall(line):
                if v not in ('white', 'w', 'none'):
                    bad.append('%s:%d %s' % (f, n, v))
            for g in cmaps.findall(line):
                v = next(x for x in g if x)
                if v not in allowed_cmaps:
                    bad.append('%s:%d cmap %s' % (f, n, v))
            for v in hexes.findall(line):
                bad.append('%s:%d %s' % (f, n, v))
    assert not bad, '%d non-plasma/magma colours:\n  %s' % (len(bad), '\n  '.join(bad))
    return 'diagnostics.py, constraints.py: plasma/magma only'



TESTS = [
    ('no other colours in plotting source', test_no_other_colours_in_plotting_source),
    ('constraint diagnostic plot', test_constraint_diagnostic_in_plasma),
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
