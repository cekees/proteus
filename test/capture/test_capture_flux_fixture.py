"""Mesh-free fixture of the C50 numerical-flux capture tests: the arrays a flux routine reads, without a mesh.

Two elements (4 faces each, 3 quadrature points per face, 3 space dimensions) share the interior face ``ebN = 0``
(local face 1 of element 0, local face 2 of element 1); faces ``ebN = 1`` (element 0, local face 0) and ``ebN = 2``
(element 1, local face 3) are exterior. Arrays are shaped as ``Transport`` shapes them: ``(nE, nEb, nQp[, ...])`` for
element-boundary quadrature values, ``(nFacesGlobal, nQp)`` for fluxes. No test lives here.
"""
import numpy

NE, NEB, NQP, ND = 2, 4, 3, 3
INTERIOR = numpy.array([0], dtype="i")
EXTERIOR = numpy.array([1, 2], dtype="i")
EB_ELEMENTS = numpy.array([[0, 1], [0, -1], [1, -1]], dtype="i")
EB_LOCAL = numpy.array([[1, 2], [0, 0], [3, 0]], dtype="i")
LEFT = (0, 1)           # element, local face: the left side of the interior face
RIGHT = (1, 2)
EXT = ((0, 0), (1, 3))  # (element, local face) of the two exterior faces
FULL_ROWPTR = numpy.array([0, 3, 6, 9], dtype="i")
FULL_COLIND = numpy.array([0, 1, 2] * 3, dtype="i")


def unit_normals(rng):
    """``n[e, f, k, :]`` unit vectors; the right side of the interior face carries the opposite normal."""
    n = rng.normal(size=(NE, NEB, NQP, ND))
    n /= numpy.linalg.norm(n, axis=-1, keepdims=True)
    n[RIGHT] = -n[LEFT]
    return n


def at(array, side, k=None):
    """The values of ``array`` on one side of the interior face (all quadrature points, or point ``k``)."""
    e, f = side
    return array[e, f] if k is None else array[e, f, k]
