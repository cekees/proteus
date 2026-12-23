"""Helpers for the model-family capture tests (tag fam). Nothing here imports proteus legacy modules at top level."""
import numpy

from capture_harness import SHAPE, ND, generated, library_path, yaml  # noqa: F401

from ymf.symbolic.adr import adr_form  # noqa: E402
from ymf.symbolic.problem import strong_form_equations  # noqa: E402


def load(name, hamiltonian_gradients=(), **coefficients):
    """Like capture_harness.load_spec, plus ``hamiltonian_gradients`` (unknowns whose bare gradient is a Hamiltonian)."""
    with open(library_path(name)) as handle:
        doc = yaml.safe_load(handle)
    table = doc["model"]["strong_form"]["coefficients"]
    for key, value in coefficients.items():
        if key not in table:
            raise KeyError("%s has no coefficient %s (it has %s)" % (name, key, sorted(table)))
        table[key] = value
    space, equations = strong_form_equations(doc)
    return adr_form(equations, space, hamiltonian_gradients=tuple(hamiltonian_gradients))


def broadcast(values):
    """Constant vector ``values`` at every (element, quadrature point): shape SHAPE + (len,)."""
    return numpy.tile(numpy.asarray(values, dtype=float), SHAPE + (1,))


def keep_c(cls, extra=None):
    """Subclass of the legacy class ``cls`` whose ``evaluate`` (a) adds the storage ``extra(c)`` the harness does not
    allocate (``da``, ``abs(det(J))``, ...) and (b) keeps the dictionary it filled in ``self.last_c``."""
    class Kept(cls):
        def evaluate(self, t, c):
            if extra is not None:
                extra(self, c)
            self.last_c = c
            return cls.evaluate(self, t, c)
    Kept.__name__ = cls.__name__
    return Kept


def add_da(tc, c):
    """The ``da`` storage (derivative of each diffusion entry with respect to each unknown) for sparse diffusion."""
    for ci, ckdict in tc.diffusion.items():
        for ck in ckdict:
            nnz = tc.sdInfo[(ci, ck)][0][ND]
            for cj in range(tc.nc):
                c[("da", ci, ck, cj)] = numpy.zeros(SHAPE + (nnz,))


def scope(adr, s):
    comps = adr["components"]
    sc = {"numpy": numpy, "x": s["x"][..., 0], "y": s["x"][..., 1], "z": s["x"][..., 2], "t": s["t"]}
    for i, name in enumerate(comps):
        sc[name] = s[("u", i)]
        for k in range(ND):
            sc["grad_%s_%d" % (name, k)] = s[("grad(u)", i)][..., k]
    return sc


def assert_da_equivalent(tc, adr, s, rtol=1e-9, atol=1e-12):
    """The derivative of every sparse diffusion entry (legacy ``da``, stored by ``keep_c(..., add_da)``) equals the
    spec's. Call after ``assert_equivalent`` (which evaluated ``tc``)."""
    comps = adr["components"]
    sc = scope(adr, s)
    c = tc.last_c
    bad = []
    for (key, ci, ck, cj), legacy_da in [(k, v) for k, v in c.items() if k[0] == "da"]:
        spec = adr["equations"][ci].get("diffusion", {}).get(comps[ck], {}).get("da", {}).get(comps[cj])
        if spec is None:
            new = numpy.zeros_like(legacy_da)
        else:
            new = numpy.stack([numpy.broadcast_to(eval(code, {"__builtins__": {}}, sc), SHAPE) for code in spec], axis=-1)
        if not numpy.allclose(legacy_da, new, rtol=rtol, atol=atol):
            bad.append(((ci, ck, cj), float(numpy.max(numpy.abs(legacy_da - new) / (numpy.abs(new) + atol)))))
    assert not bad, "legacy and spec disagree in da (index, max relative): %s" % bad
