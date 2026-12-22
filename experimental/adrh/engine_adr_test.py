"""engine_adr.py and adrh_adr against proteus's kernels on recorded calls (no proteus build needed): the arguments of one residual call and the
Jacobian call after it, and proteus's outputs, captured from a run in check mode (engine_adr.py, ENGINE_ADR_CAPTURE=FILE.npz:N):

  richards_gl6_3d.npz     test/griffiths_lane_6 (3D, seepage faces, weak Dirichlet), the 5th residual call
  richards_celia_1d.npz   test/richards/test_1 (1D column, STABILIZATION_TYPE=0), the 41st or 42nd residual call
  adr_fitted_2d.npz       test/ci/ladr_fitted_2d (ADR's plain path, test=2.0, weak Dirichlet with the adjoint term), the 4th call
(the fixtures hold only the arrays the engine reads)

Every output the engine writes must agree with proteus's to 1e-11 of its largest entry (the gate, E2); and what the engine does not cover
is refused by name. Run: python engine_adr_test.py (adrh_adr built by adr_build.sh; skipped without it), or under pytest."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine_adr  # noqa: E402

TOL = 1.0e-11
FIXTURES = ('richards_gl6_3d.npz', 'richards_celia_1d.npz')


def module():
    try:
        return engine_adr.load_module()
    except ImportError:
        return None


def load(path):
    z = np.load(os.path.join(HERE, path))
    r_in = {k[5:]: _value(z[k]) for k in z.files if k.startswith('r_in/')}
    r_out = {k[6:]: z[k] for k in z.files if k.startswith('r_out/')}
    j_in = {k[5:]: _value(z[k]) for k in z.files if k.startswith('j_in/')}
    j_out = {k[6:]: z[k] for k in z.files if k.startswith('j_out/')}
    return r_in, r_out, j_in, j_out


def _value(a):
    """0-d arrays back to Python scalars (the kernel's scalar arguments), arrays as writable copies."""
    if a.ndim == 0:
        return a.item()
    return np.array(a, copy=True)


def relative(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


class Refusals(unittest.TestCase):
    """What the engine does not answer is refused by name (no module needed)."""

    def base(self):
        nS = 2
        return {'mesh_l2g': np.zeros((4, nS + 1), 'i'), 'u_l2g': np.zeros((4, nS + 1), 'i'), 'STABILIZATION_TYPE': 0, 'Theta': 1.0,
                'VMS': 0.0, 'MOVING_DOMAIN': 0.0, 'PSK_TYPE': 0, 'a_rowptr': np.arange(nS + 1, dtype='i'),
                'a_colind': np.arange(nS, dtype='i'), 'KWs': np.ones(2 * nS), 'alpha': np.ones(2)}

    def test_plain_is_supported(self):
        self.assertEqual(engine_adr.richards_supported(self.base()), (True, ''))

    def test_refusals(self):
        cases = {'STABILIZATION_TYPE': (2, 'STABILIZATION_TYPE'), 'Theta': (0.5, 'Theta'), 'VMS': (1.0, 'VMS'),
                 'MOVING_DOMAIN': (1.0, 'moving'), 'PSK_TYPE': (3, 'PSK_TYPE')}
        for key, (value, word) in cases.items():
            d = self.base()
            d[key] = value
            ok, why = engine_adr.richards_supported(d)
            self.assertFalse(ok, key)
            self.assertIn(word, why)
        d = self.base()
        d['a_colind'] = np.array([1, 0], 'i')
        self.assertFalse(engine_adr.richards_supported(d)[0])
        d = self.base()
        d['u_l2g'] = np.zeros((4, 6), 'i')
        self.assertEqual(engine_adr.richards_supported(d), (False, 'not P1'))

    def test_adr_refusals(self):
        d = {'mesh_l2g': np.zeros((4, 3), 'i'), 'u_l2g': np.zeros((4, 3), 'i')}
        self.assertEqual(engine_adr.adr_supported(d), (True, ''))
        for key in ('embeddedBoundary', 'immersedBoundary', 'PG'):
            self.assertFalse(engine_adr.adr_supported(dict(d, **{key: 1}))[0], key)
        self.assertEqual(engine_adr.adr_supported(dict(d, u_l2g=np.zeros((4, 6), 'i'))), (False, 'not P1'))

    def test_unglued_families_refuse(self):
        for name in ('tadr',):
            residual, _ = engine_adr.make(None, name)
            self.assertFalse(residual.supported({})[0])
        with self.assertRaises(ValueError):
            engine_adr.make(None, 'vof')

    def test_parse(self):
        self.assertEqual(engine_adr._parse('richards=check'), {'richards': 'check'})
        self.assertEqual(set(engine_adr._parse('on')), set(engine_adr.FAMILIES))


class Reports(unittest.TestCase):
    """The two measures (run-relative and per call) and the report file a run leaves (written whole or not at all)."""

    def test_per_call(self):
        b = np.array([1.0e-3, -2.0e-3])
        self.assertAlmostEqual(engine_adr._per_call(b + np.array([0.0, 2.0e-15]), b), 1.0e-12)
        self.assertEqual(engine_adr._per_call(np.zeros(2), np.zeros(2)), 0.0)
        self.assertEqual(engine_adr._per_call(np.zeros(0), np.zeros(0)), 0.0)

    def test_report_written_whole(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            prefix = os.path.join(d, 'r')
            old = os.environ.get('ENGINE_ADR_REPORT')
            os.environ['ENGINE_ADR_REPORT'] = prefix
            try:
                engine_adr._write_report(quiet=True)
            finally:
                if old is None:
                    del os.environ['ENGINE_ADR_REPORT']
                else:
                    os.environ['ENGINE_ADR_REPORT'] = old
            self.assertEqual(sorted(os.listdir(d)), ['r.0.json'])
            with open(prefix + '.0.json') as f:
                self.assertIsInstance(json.load(f), dict)


@unittest.skipIf(module() is None, 'adrh_adr is not built (sh adr_build.sh)')
class Fixtures(unittest.TestCase):
    def check(self, path):
        adrh = module()
        r_in, r_out, j_in, j_out = load(path)
        residual, jacobian = engine_adr.make(adrh, str(np.load(os.path.join(HERE, path))['family']))
        self.assertEqual(residual.supported(r_in), (True, ''))
        d = dict(r_in)
        residual(d)
        worst = {k: relative(d[k], v) for k, v in r_out.items() if v.size and np.abs(v).max() > 0}
        for k, err in worst.items():
            self.assertLess(err, TOL, '%s: %s %.2e' % (path, k, err))
        dj = dict(r_in)
        dj.update({k: r_out[k] for k in r_out})      # the residual's outputs as the Jacobian call sees them
        dj.update(j_in)
        jacobian(dj)
        ej = relative(dj['globalJacobian'], j_out['globalJacobian'])
        self.assertLess(ej, TOL, '%s: Jacobian %.2e' % (path, ej))
        return worst.get('globalResidual', 0.0), ej

    def test_griffiths_lane_3d_seepage(self):
        self.check('richards_gl6_3d.npz')

    def test_celia_1d(self):
        self.check('richards_celia_1d.npz')

    def test_adr_fitted_2d(self):
        self.check('adr_fitted_2d.npz')


if __name__ == '__main__':
    unittest.main()
