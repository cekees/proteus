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


@pytest.mark.parametrize("seed", range(4))
def test_groundwater_dispersion_equivalent(seed):
    from proteus.TransportCoefficients import GroundwaterTransportCoefficients
    rng = numpy.random.default_rng(seed)
    omega, aL, aT, d = (float(rng.uniform(0.2, 0.5)), float(rng.uniform(0.5, 2.0)), float(rng.uniform(0.05, 0.4)),
                        float(rng.uniform(1e-3, 1e-1)))
    texts, at = velocity(rng)
    tc = GroundwaterTransportCoefficients(omega=omega, alpha_L=aL, alpha_T=aT, d=d)
    s = state(rng, 1)
    attach(tc, at(s["x"]))
    adr = load_spec("groundwater_dispersion", ω=omega, αL=aL, αT=aT, d=d, **texts)
    assert_equivalent_da(Legacy(tc), adr, s)


def test_groundwater_dispersion_at_zero_velocity():
    """Finding (a limit, not a bug): at v = 0 the legacy code takes D = omega d I; the spec's v⊗v/|v| is 0/0 there."""
    from proteus.TransportCoefficients import GroundwaterTransportCoefficients
    rng = numpy.random.default_rng(0)
    omega, d = 0.3, 0.07
    tc = GroundwaterTransportCoefficients(omega=omega, alpha_L=1.0, alpha_T=0.2, d=d)
    s = state(rng, 1)
    attach(tc, numpy.zeros(SHAPE + (ND,)))
    old = legacy(Legacy(tc), s)
    assert numpy.allclose(old[("a", 0, 0)], omega * d * numpy.eye(ND))
    # a constant zero velocity simplifies the spec to the same tensor; a velocity formula that vanishes at a point leaves 0/0 there
    adr = load_spec("groundwater_dispersion", ω=omega, αL=1.0, αT=0.2, d=d, vx=0.0, vy=0.0, vz=0.0)
    assert_equivalent_da(Legacy(tc), adr, s)


@pytest.mark.parametrize("seed", range(4))
def test_groundwater_biodegradation01_equivalent(seed):
    from proteus.TransportCoefficients import GroundwaterBiodegradation01Coefficients
    rng = numpy.random.default_rng(seed)
    p = dict(omega=float(rng.uniform(0.2, 0.5)), alpha_L=float(rng.uniform(0.5, 2.0)), alpha_T=float(rng.uniform(0.05, 0.4)),
             d_c=float(rng.uniform(1e-3, 1e-1)), d_e=float(rng.uniform(1e-3, 1e-1)), Kox_max=float(rng.uniform(1, 100)),
             Kox_C=float(rng.uniform(0.05, 0.5)), Kox_E=float(rng.uniform(0.05, 0.5)), Kox_X=float(rng.uniform(1e-3, 0.5)),
             Yield=float(rng.uniform(0.01, 0.3)), k_d=float(rng.uniform(0.0, 0.2)))
    texts, at = velocity(rng)
    tc = GroundwaterBiodegradation01Coefficients(**p)
    s = state(rng, 3)
    attach(tc, at(s["x"]))
    adr = load_spec("groundwater_biodegradation01", ω=p["omega"], αL=p["alpha_L"], αT=p["alpha_T"], dc=p["d_c"],
                    de=p["d_e"], Kmax=p["Kox_max"], KC=p["Kox_C"], KE=p["Kox_E"], KX=p["Kox_X"], Yld=p["Yield"],
                    kd=p["k_d"], **texts)
    assert_equivalent_da(Legacy(tc), adr, s)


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


@pytest.mark.parametrize("seed", range(4))
def test_groundwater_ion_exchange_equivalent(seed):
    """Protons H >= 0.5, where the legacy derivative of the acidity (eps/H^2 off) agrees with the exact one to 4e-12.

    Two things differ in representation or value and are compared as such:
    * the acidity potential: ymf writes the proton flux with the potential 1/(H + eps) - H/Kw and the tensor -Kw D, the legacy
      code with phi = C_a and D: the same flux, so phi_legacy = -Kw phi_spec and a_legacy dphi_legacy = a_spec dphi_spec;
    * the mass derivative dm (next test): the legacy dm has an extra factor of the concentration in its second-order terms."""
    p, tc, s, adr = _ion_case(seed, 0.5, 0.95)
    lw = Legacy(tc)
    old = legacy(lw, s)
    new, _ = generated(adr, s)
    kw = p["K_w"]
    for key in sorted(old, key=repr):
        if key[0] in ("dm", "phi", "dphi") or key == ("a", 1, 1):
            continue
        if key[0] in ("m", "f"):
            continue
        assert numpy.allclose(old[key], new[key], rtol=1e-11, atol=1e-12), key
    assert numpy.allclose(old[("phi", 1)], -kw * new[("phi", 1)], rtol=1e-11)
    assert numpy.allclose(old[("a", 1, 1)] * old[("dphi", 1, 1)][..., None, None],
                          new[("a", 1, 1)] * new[("dphi", 1, 1)][..., None, None], rtol=1e-11)
    assert numpy.allclose(old[("a", 0, 0)], new[("a", 0, 0)], rtol=1e-11)
    for key in (("m", 0), ("m", 1)):
        offset = old[key] - new[key]
        assert numpy.ptp(offset) < 1e-10, key            # equal up to the constant ymf drops
    assert numpy.allclose(old[("f", 0)], new[("f", 0)], rtol=1e-11)
    assert numpy.allclose(old[("f", 1)], new[("f", 1)], rtol=1e-11)
    assert numpy.allclose(legacy_da(lw)[(0, 0, 0)], 0.0)
    assert numpy.allclose(generated_da(adr, s)[(0, 0, 0)], 0.0)


@pytest.mark.parametrize("seed", range(2))
def test_groundwater_ion_exchange_mass_derivative_is_inconsistent(seed):
    """Finding: the legacy dm of the sorption terms is not the derivative of its own m. d/dC_m of K_m C_m Z_tot/denom is
    K_m Z_tot/denom - K_m C_m Z_tot K_m/denom^2; the code (dm_m_m, dm_m_h, dm_h_m, dm_h_h) multiplies the second term by one more
    concentration (K_m C_m resp. K_h C_h where K_m resp. K_h is meant). The spec's dm agrees with central differences of the
    legacy m; the legacy dm does not."""
    p, tc, s, adr = _ion_case(seed, 0.5, 0.95)
    old = legacy(Legacy(tc), s)
    new, _ = generated(adr, s)
    for i in range(2):
        fd = _fd_mass(tc, s, i)
        for j in range(2):
            assert numpy.allclose(new[("dm", i, j)], fd[j], rtol=1e-6, atol=1e-6), (i, j)
            assert not numpy.allclose(old[("dm", i, j)], fd[j], rtol=1e-3, atol=1e-3), (i, j)


def test_groundwater_ion_exchange_derivative_of_acidity_is_inconsistent_at_small_h():
    """Finding: the legacy dC_a/dC_h = 1 + Kw/(H^2 + eps) is not the derivative 1 + Kw/(H + eps)^2 of its own acidity
    C_a = H - Kw/(H + eps); the relative error is eps/H^2 (1e-6 at H = 1e-3). The values agree."""
    p, tc, s, adr = _ion_case(5, 1e-3, 1e-2)
    old = legacy(Legacy(tc), s)
    new, _ = generated(adr, s)
    H, eps, kw = s[("u", 1)], 1.0e-12, p["K_w"]
    exact = 1.0 + kw / (H + eps) ** 2
    assert numpy.allclose(old[("phi", 1)], H - kw / (H + eps), rtol=1e-12)
    assert numpy.allclose(old[("dphi", 1, 1)], 1.0 + kw / (H * H + eps), rtol=1e-12)
    assert numpy.allclose(-kw * new[("dphi", 1, 1)], exact, rtol=1e-12)        # the spec's potential is -C_a/Kw
    assert not numpy.allclose(old[("dphi", 1, 1)], exact, rtol=1e-9)
    assert numpy.allclose(old[("dphi", 1, 1)], exact, rtol=1e-4)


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
