"""C50 capture (tcb): the groundwater transport classes against library/legacy/groundwater_*.

The legacy classes read a Darcy velocity field from another model; the spec takes it as the vector coefficient v with
component formulas in x, y, z, and the test evaluates the same formulas at the test points. The legacy classes are
imported inside the pointwise tests only.
"""
import numpy
import pytest

from capture_harness import ND, SHAPE, generated, legacy, load_spec, state
from capture_tcb_helpers import Legacy, assert_equivalent_da, generated_da, legacy_da


def velocity(rng):
    """Random polynomial velocity: ({component: formula text}, evaluator on points x (…, 3))."""
    coeff = rng.uniform(-1.0, 1.0, (3, 4))
    texts, comps = {}, []
    for i, name in enumerate(("vx", "vy", "vz")):
        a = coeff[i]
        texts[name] = {"formula": "%r + %r x + %r y + %r x z" % tuple(float(v) for v in (a[0] + 2.0, a[1], a[2], a[3]))}
        comps.append((float(a[0] + 2.0), float(a[1]), float(a[2]), float(a[3])))

    def at(x):
        out = numpy.zeros(x.shape)
        for i, (c0, c1, c2, c3) in enumerate(comps):
            out[..., i] = c0 + c1 * x[..., 0] + c2 * x[..., 1] + c3 * x[..., 0] * x[..., 2]
        return out
    return texts, at


def constant_velocity(rng):
    """A constant random velocity: ({vx, vy, vz}, evaluator). The ion exchange spec needs it constant: with x-dependent
    tensors ymf does not see that the two flux terms of the acidity potential are multiples of one another."""
    v = rng.uniform(0.2, 2.0, 3) * rng.choice([-1.0, 1.0], 3)
    return {"vx": float(v[0]), "vy": float(v[1]), "vz": float(v[2])}, (lambda x: numpy.broadcast_to(v, x.shape).copy())


def attach(tc, v):
    tc.q_v = v
    other = numpy.zeros((1, 1, 1))
    tc.ebq_v = other
    tc.ebqe_v = other
    tc.ebq_global_v = other


def ion_params(rng):
    # K_w is a power of two: ymf recognizes the acidity potential by the exact ratio of two tensors, and a power of two scales exactly
    return dict(omega=float(rng.uniform(0.2, 0.5)), alpha_L=float(rng.uniform(0.5, 2.0)), alpha_T=float(rng.uniform(0.05, 0.4)),
                d_m=float(rng.uniform(1e-3, 1e-1)), d_h=float(rng.uniform(1e-3, 1e-1)), K_m=float(rng.uniform(0.5, 3.0)),
                K_h=float(rng.uniform(0.5, 3.0)), K_w=float(rng.choice([0.25, 0.5, 1.0, 2.0])), Z_tot=float(rng.uniform(10.0, 100.0)))


def ion_spec(p, texts):
    return load_spec("groundwater_ion_exchange", ω=p["omega"], αL=p["alpha_L"], αT=p["alpha_T"], dm=p["d_m"], dh=p["d_h"],
                     Km=p["K_m"], Kh=p["K_h"], Kw=p["K_w"], Ztot=p["Z_tot"], **texts)


def _ion_case(seed, h_lo, h_hi):
    from proteus.TransportCoefficients import GroundwaterBryantDawsonIonExCoefficients
    rng = numpy.random.default_rng(seed)
    p = ion_params(rng)
    texts, at = constant_velocity(rng)
    tc = GroundwaterBryantDawsonIonExCoefficients(**p)
    s = state(rng, 2)
    s[("u", 1)] = rng.uniform(h_lo, h_hi, SHAPE)
    attach(tc, at(s["x"]))
    return p, tc, s, ion_spec(p, texts)


def _fd_mass(tc, s, i, step=1e-6):
    """d m_i / d u_j of the legacy class by central differences of its own m."""
    out = {}
    for j in range(2):
        up, dn = dict(s), dict(s)
        up[("u", j)] = s[("u", j)] + step
        dn[("u", j)] = s[("u", j)] - step
        out[j] = (legacy(Legacy(tc), up)[("m", i)] - legacy(Legacy(tc), dn)[("m", i)]) / (2 * step)
    return out


# ------------------------------------------------------------------------------------------------------------------
# solves (no legacy imports)
# ------------------------------------------------------------------------------------------------------------------

V2D = {"vx": 1.0, "vy": 0.5, "v": {"formula": "(vx, vy)"}}


def _xy():
    import sympy
    return sympy.symbols("x y", real=True)


def test_groundwater_dispersion_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _xy()
    exact = {"C": 1 + sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y) / 2}
    errors = mms_solve("groundwater_dispersion", exact, coefficients=dict(V2D, d=0.1), dt=0.1, steps=2)
    assert_converges(errors)


def test_groundwater_biodegradation01_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _xy()
    bump = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y)
    exact = {"C": 1 + bump / 2, "E": 1 + bump / 4, "X": sympy.Rational(1, 2) + bump / 4}
    errors = mms_solve("groundwater_biodegradation01", exact, coefficients=dict(V2D, dc=0.1, de=0.1), dt=0.1, steps=2)
    assert_converges(errors)


def test_groundwater_ion_exchange_solves_a_manufactured_solution():
    import sympy
    from capture_solve import assert_converges, mms_solve
    x, y = _xy()
    bump = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y)
    exact = {"M": 1 + bump / 2, "H": 1 + bump / 4}
    errors = mms_solve("groundwater_ion_exchange", exact, coefficients=dict(V2D, dm=0.1, dh=0.1), dt=0.1, steps=2,
                       eps=0.0)       # the helper's added viscosity would break the single acidity potential of H
    assert_converges(errors)
