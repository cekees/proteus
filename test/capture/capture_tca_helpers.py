"""Additive helpers for the TransportCoefficients capture tests (tag tca): the harness itself is not touched.

* ``load_spec_nd``      a library spec read at dimension ``nd`` (the spec's domain string is replaced, so a dimension-free
                        formula serves the 1D, 2D and 3D legacy classes alike),
* ``state_nd``          :func:`capture_harness.state` with the gradients cut to ``nd`` components,
* ``assert_equivalent_nd``  :func:`capture_harness.assert_equivalent` at dimension ``nd``, with an optional check of the
                        diffusion-coefficient derivative ``da`` (the harness compares ``a`` but not ``da``),
* ``add_da``            gives a legacy class the ``('da', ci, ck, cj)`` storage the harness does not allocate.
"""
import copy

import numpy

import capture_harness as H
from capture_harness import SHAPE, generated, legacy, library_path, yaml

from ymf.symbolic.adr import adr_form
from ymf.symbolic.problem import strong_form_equations

DOMAINS = {1: "Ω = [0, 1]", 2: "Ω = [0, 1] × [0, 1]", 3: "Ω = [0, 1] × [0, 1] × [0, 1]"}


def load_spec_nd(name, nd, **coefficients):
    """ADR form of library spec ``name`` on the unit interval/square/cube of dimension ``nd``."""
    with open(library_path(name)) as handle:
        doc = yaml.safe_load(handle)
    strong = doc["model"]["strong_form"]
    strong["domain"] = DOMAINS[nd]
    for key, value in coefficients.items():
        if key not in strong["coefficients"]:
            raise KeyError("%s has no coefficient %s (it has %s)" % (name, key, sorted(strong["coefficients"])))
        strong["coefficients"][key] = value
    space, equations = strong_form_equations(doc)
    return adr_form(equations, space)


def state_nd(rng, nc, nd, lo=0.05, hi=0.95):
    s = H.state(rng, nc, lo=lo, hi=hi)
    for i in range(nc):
        s[("grad(u)", i)] = numpy.ascontiguousarray(s[("grad(u)", i)][..., :nd])
    return s


def add_da(tc, nd=3):
    """Wrap ``tc.evaluate`` so that ('da', ci, ck, cj) exists (zeros) in the dictionary the harness hands it."""
    original = tc.evaluate

    def evaluate(t, c):
        for ci, ckdict in tc.diffusion.items():
            for ck in ckdict:
                nnz = tc.sdInfo[(ci, ck)][0][nd] if (ci, ck) in tc.sdInfo else nd * nd
                for cj in range(tc.nc):
                    c.setdefault(("da", ci, ck, cj), numpy.zeros(SHAPE + (nnz,)))
        original(t, c)
        tc._last_c = c

    tc.evaluate = evaluate
    return tc


def _dense_da(arr, nd):
    """Legacy dense da storage (..., nd*nd) -> (..., nd, nd)."""
    return arr.reshape(arr.shape[:-1] + (nd, nd))


def assert_equivalent_nd(tc, adr, s, nd=3, rtol=1e-11, atol=1e-12, skip=(), check_da=False):
    """:func:`capture_harness.assert_equivalent` at dimension ``nd``; ``check_da`` also compares ``da``.

    ``tc`` must have been through :func:`add_da` for ``check_da``.
    """
    old = legacy(tc, s, nd)
    new, identity = generated(adr, s, nd)
    ncomp = len(adr["components"])
    for ck in identity:
        new[("phi", ck)] = s[("u", ck)]
        for cj in range(ncomp):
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
    if check_da:
        _assert_da(tc, adr, s, nd, rtol, atol)


def _assert_da(tc, adr, s, nd, rtol, atol):
    c = tc._last_c
    comps = adr["components"]
    scope = {"numpy": numpy, "x": s["x"][..., 0], "y": s["x"][..., 1], "z": s["x"][..., 2], "t": s["t"]}
    for i, name in enumerate(comps):
        scope[name] = s[("u", i)]
        for k in range(nd):
            scope["grad_%s_%d" % (name, k)] = s[("grad(u)", i)][..., k]
    bad = []
    for ci, eq in enumerate(adr["equations"]):
        for ck_name, d in eq.get("diffusion", {}).items():
            ck = comps.index(ck_name)
            for cj in range(len(comps)):
                dense_old = _dense_da(c[("da", ci, ck, cj)], nd)
                dense_new = numpy.zeros(SHAPE + (nd, nd))
                codes = d["da"].get(comps[cj])
                if codes is not None:
                    for row in range(nd):
                        for p in range(d["rowptr"][row], d["rowptr"][row + 1]):
                            dense_new[..., row, d["colind"][p]] = numpy.broadcast_to(
                                eval(codes[p], {"__builtins__": {}}, scope), SHAPE)
                if not numpy.allclose(dense_old, dense_new, rtol=rtol, atol=atol):
                    bad.append((("da", ci, ck, cj), float(numpy.max(numpy.abs(dense_old - dense_new)))))
    assert not bad, "legacy and spec disagree on da: %s" % bad


def random_tensor(rng, scale=1.0):
    return rng.uniform(-scale, scale, (3, 3))


def tensor_coefficients(prefix, tensor):
    """{A0xx: ..., ...} for ``tensor`` (3x3), in the names the generated specs use."""
    return {"%s%s%s" % (prefix, "xyz"[i], "xyz"[j]): float(tensor[i, j]) for i in range(3) for j in range(3)}


def vector_coefficients(prefix, vec):
    return {"%s%s" % (prefix, "xyz"[i]): float(vec[i]) for i in range(3)}
