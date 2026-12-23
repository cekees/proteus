"""Pointwise equivalence of a legacy ``TC_base`` coefficient class and its ymf library spec (C50 capture round).

``DESIGN_2026-12-16_legacy-kernel-inventory.md`` § 8: a hand-written coefficient class is captured as a ymf spec in
``ymf/library/legacy/*.ymf`` before it is deleted. The spec is a strong form; ymf turns it into the ADR form
(``m, dm, f, df, a, da, phi, dphi, r, dr, H, dH`` as numpy code strings). This module evaluates both on the same random
states, mesh-free:

* the legacy class through its own ``evaluate(t, c)`` on a dictionary ``c`` allocated the way ``Transport`` allocates
  the element quadrature arrays,
* the spec through ``ymf.symbolic`` (the code strings, ``numpy`` only in scope),

and requires every coefficient and every derivative the class writes to agree to round-off.
"""
import os

import numpy

yaml = __import__("pytest").importorskip("yaml")
pytest = __import__("pytest")
pytest.importorskip("sympy")

from ymf.symbolic.adr import adr_form  # noqa: E402
from ymf.symbolic.problem import strong_form_equations  # noqa: E402

LIBRARY_ENV = "YMF_LEGACY_LIBRARY"
SHAPE = (3, 4)          # elements x quadrature points
ND = 3


def library_path(name):
    """The spec ``name`` (no extension) of ymf's legacy library, or skip when this ymf does not carry it."""
    candidates = []
    if os.environ.get(LIBRARY_ENV):
        candidates.append(os.path.join(os.environ[LIBRARY_ENV], name + ".ymf"))
    try:
        import ymf
        candidates.append(os.path.join(os.path.dirname(ymf.__file__), "library", "legacy", name + ".ymf"))
    except ImportError:
        pass
    for path in candidates:
        if os.path.exists(path):
            return path
    pytest.skip("ymf has no library/legacy/%s.ymf (a ymf older than the capture round)" % name)


def load_spec(name, **coefficients):
    """The ADR form of library spec ``name``, with the given coefficients overriding the spec's own values."""
    with open(library_path(name)) as handle:
        doc = yaml.safe_load(handle)
    table = doc["model"]["strong_form"]["coefficients"]
    for key, value in coefficients.items():
        if key not in table:
            raise KeyError("%s has no coefficient %s (it has %s)" % (name, key, sorted(table)))
        table[key] = value
    space, equations = strong_form_equations(doc)
    return adr_form(equations, space)


def state(rng, nc, lo=0.05, hi=0.95, grad=True):
    """Random points: x (inside the unit cube), t, u_i in (lo, hi) and grad(u_i)."""
    s = {"x": rng.uniform(0.05, 0.95, SHAPE + (3,)), "t": float(rng.uniform(0.1, 2.0))}
    for i in range(nc):
        s[("u", i)] = rng.uniform(lo, hi, SHAPE)
        s[("grad(u)", i)] = rng.uniform(-1.0, 1.0, SHAPE + (ND,))
    return s


def allocate(tc, s, nd=ND):
    """The coefficient storage ``Transport`` gives ``tc.evaluate``: every key the term dictionaries can name."""
    c = {"x": s["x"].copy()}
    for i in range(tc.nc):
        c[("u", i)] = s[("u", i)].copy()
        c[("grad(u)", i)] = s[("grad(u)", i)].copy()
    for ci in range(tc.nc):
        c[("m", ci)] = numpy.zeros(SHAPE)
        c[("f", ci)] = numpy.zeros(SHAPE + (nd,))
        c[("r", ci)] = numpy.zeros(SHAPE)
        c[("H", ci)] = numpy.zeros(SHAPE)
        c[("phi", ci)] = numpy.zeros(SHAPE)
        for cj in range(tc.nc):
            c[("dm", ci, cj)] = numpy.zeros(SHAPE)
            c[("df", ci, cj)] = numpy.zeros(SHAPE + (nd,))
            c[("dr", ci, cj)] = numpy.zeros(SHAPE)
            c[("dH", ci, cj)] = numpy.zeros(SHAPE + (nd,))
            c[("dphi", ci, cj)] = numpy.zeros(SHAPE)
    for ci, ckdict in tc.diffusion.items():
        for ck in ckdict:
            if (ci, ck) not in tc.sdInfo:
                tc.sdInfo[(ci, ck)] = (numpy.arange(0, nd * nd + 1, nd, dtype="i"),
                                       numpy.array(list(range(nd)) * nd, dtype="i"))
            nnz = tc.sdInfo[(ci, ck)][0][nd]
            c[("a", ci, ck)] = numpy.zeros(SHAPE + (nnz,))
    return c


def legacy(tc, s, nd=ND):
    """Evaluate ``tc`` on the state ``s`` and return dense, spec-shaped arrays keyed like :func:`generated`."""
    c = allocate(tc, s, nd)
    tc.evaluate(s["t"], c)
    out = {}
    for ci in range(tc.nc):
        for key in ("m", "r", "H"):
            out[(key, ci)] = c[(key, ci)]
        out[("f", ci)] = c[("f", ci)]
        out[("phi", ci)] = c[("phi", ci)]
        for cj in range(tc.nc):
            for key in ("dm", "dr", "dH", "df", "dphi"):
                out[(key, ci, cj)] = c[(key, ci, cj)]
    for (key, ci, ck), value in [(k, v) for k, v in c.items() if k[0] == "a"]:
        rowptr, colind = tc.sdInfo[(ci, ck)]
        dense = numpy.zeros(SHAPE + (nd, nd))
        for row in range(nd):
            for p in range(rowptr[row], rowptr[row + 1]):
                dense[..., row, colind[p]] = value[..., p]
        out[("a", ci, ck)] = dense
    return out


def generated(adr, s, nd=ND):
    """Evaluate the code strings of ``adr`` on ``s``; same keys as :func:`legacy`."""
    comps = adr["components"]
    scope = {"numpy": numpy, "x": s["x"][..., 0], "y": s["x"][..., 1], "z": s["x"][..., 2], "t": s["t"]}
    for i, name in enumerate(comps):
        scope[name] = s[("u", i)]
        for k in range(nd):
            scope["grad_%s_%d" % (name, k)] = s[("grad(u)", i)][..., k]
    nc = len(comps)

    def ev(code):
        return numpy.broadcast_to(eval(code, {"__builtins__": {}}, scope), SHAPE).astype(float)

    def vec(codes):
        return numpy.stack([ev(code) for code in codes], axis=-1)

    out = {}
    identity = set()          # components whose potential is the unknown itself (the spec writes no phi)
    zeros, zeros3 = numpy.zeros(SHAPE), numpy.zeros(SHAPE + (nd,))
    for ci in range(nc):
        for key in ("m", "r", "H", "phi"):
            out[(key, ci)] = zeros
        out[("f", ci)] = zeros3
        for cj in range(nc):
            for key in ("dm", "dr", "dphi"):
                out[(key, ci, cj)] = zeros
            for key in ("dH", "df"):
                out[(key, ci, cj)] = zeros3
    for ci, eq in enumerate(adr["equations"]):
        if "mass" in eq:
            out[("m", ci)] = ev(eq["mass"]["m"])
            for name, code in eq["mass"]["dm"].items():
                out[("dm", ci, comps.index(name))] = ev(code)
        if "advection" in eq:
            out[("f", ci)] = vec(eq["advection"]["f"])
            for name, codes in eq["advection"]["df"].items():
                out[("df", ci, comps.index(name))] = vec(codes)
        if "reaction" in eq:
            out[("r", ci)] = ev(eq["reaction"]["r"])
            for name, code in eq["reaction"]["dr"].items():
                out[("dr", ci, comps.index(name))] = ev(code)
        if "hamiltonian" in eq:
            out[("H", ci)] = ev(eq["hamiltonian"]["H"])
            for name, codes in eq["hamiltonian"]["dH"].items():
                out[("dH", ci, comps.index(name))] = vec(codes)
        for name, d in eq.get("diffusion", {}).items():
            ck = comps.index(name)
            dense = numpy.zeros(SHAPE + (nd, nd))
            for row in range(nd):
                for p in range(d["rowptr"][row], d["rowptr"][row + 1]):
                    dense[..., row, d["colind"][p]] = ev(d["a"][p])
            out[("a", ci, ck)] = dense
            if "potential" not in d:
                identity.add(ck)
            if "potential" in d:
                out[("phi", ck)] = ev(d["potential"]["phi"])
                for cname, code in d["potential"]["dphi"].items():
                    out[("dphi", ck, comps.index(cname))] = ev(code)
    return out, identity


def assert_equivalent(tc, adr, s, rtol=1e-11, atol=1e-12, skip=()):
    """Every coefficient ``tc`` writes equals the spec's, and the spec writes nothing ``tc`` does not.

    The legacy storage starts at zero, so a term the class does not write compares as zero: a spec term the class
    lacks fails. Keys named in ``skip`` (``"phi"``) are left out. A potential that is the unknown itself is the
    identity in the spec (no ``phi`` written); the legacy class may write ``phi = u``, ``dphi = 1`` or nothing, and
    what it writes is compared with the identity.
    """
    old = legacy(tc, s)
    new, identity = generated(adr, s)
    for ck in identity:
        new[("phi", ck)] = s[("u", ck)]
        for cj in range(len(adr["components"])):
            new[("dphi", ck, cj)] = numpy.full(SHAPE, 1.0 if cj == ck else 0.0)
            if not numpy.any(old[("dphi", ck, cj)]):
                new[("dphi", ck, cj)] = numpy.zeros(SHAPE)
        if not numpy.any(old[("phi", ck)]):
            new[("phi", ck)] = numpy.zeros(SHAPE)
    bad = []
    for key in sorted(old, key=repr):
        if key[0] in skip:
            continue
        other = new.get(key, numpy.zeros_like(old[key]))
        if not numpy.allclose(old[key], other, rtol=rtol, atol=atol):
            bad.append((key, float(numpy.max(numpy.abs(old[key] - other)))))
    extra = [k for k in new if k not in old and numpy.any(new[k])]
    assert not extra, "the spec writes terms the legacy class has no storage for: %s" % extra
    assert not bad, "legacy and spec disagree: %s" % bad
