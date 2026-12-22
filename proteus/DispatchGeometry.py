"""The geometry of a run dispatched from a spec (C5 R3): the domain a model is posed on, as the decks build it.

:mod:`proteus.DispatchRun` realizes a split discretization through the machinery a deck uses. A deck builds its
domain one of four ways, and so does this module, from ymf's plain data of the split (``split["domain"]``: the box
``lower``/``upper`` and, for any other domain, the ymf block it came from as ``region``):

* **a box, meshed** by triangle (2-D) or TetGen (3-D) at an element size ``h``, or **by cells** (a structured
  triangle mesh of a rectangle, ``mesh: {cells: ...}``: the decks' ``RectangularDomain`` with ``nnx``, ``nny`` and
  ``structured``): :func:`structured_options`. The tank of the box and its sides are DispatchRun's (``tank_sides``).
* **a stored mesh** (``kind: file, format: tetgen``: ``<prefix>.node``, ``.ele``, and ``.edge`` or ``.face``), read as
  the decks read theirs with ``genMesh=False``, 2-D or 3-D (:func:`stored_prefix`, :func:`stored_element_size`).
* **a hand-built boundary representation** (``kind: piecewise_linear``: vertices, segments or facets, their flags,
  holes and regions), a PSLG or PLC the decks write out by hand or assemble from SpatialTools shapes
  (``TankWithObstacles2D``, ``Rectangle`` and ``Circle`` holes, ``CustomShape``): :func:`polygon_domain`. It is meshed
  by triangle or TetGen at ``h`` (Proteus's convention, ``ADRProblem.mesh_constraint``), and its boundary keeps the
  flags the data states, so that a condition names them (``boundary_tags``).

A spec states what the deck states; the deck's own ``SpatialTools`` objects are not data, so a shape's polygon is
written as the vertices, segments and flags it assembles to (:func:`proteus.DomainYMF.to_ymf` writes a deck's domain
that way). Nothing here is a second mesh path: :func:`polygon_domain` makes the ``PlanarStraightLineGraphDomain`` or
``PiecewiseLinearComplexDomain`` of :func:`proteus.DomainYMF.from_ymf`, and the mesh is made by ``MeshTools`` as for
any deck.

Refused by name, with what to do instead: gmsh meshes and ``.geo`` geometries (``py2gmsh``'s decks are rotted, see
AWVV_DECK_ROT), PUMI adaptive meshes (``pro run MODEL.py --pumi``), STL surfaces and the other mesh formats.
"""
import os

from proteus.Dispatch import DispatchError

__all__ = ["GeometryError", "region_kind", "stored_prefix", "stored_element_size", "cells_of", "structured_spacing", "structured_options",
           "polygon_domain", "stored_domain", "stored_files", "stored_dimension", "polygon_flags", "DROPPED_FORMATS"]


class GeometryError(DispatchError):
    """A domain the realizer does not build, named. (DispatchRun re-raises it as its ``RealizeError`` where it
    refuses a run, with the same text.)"""


#: formats of a ``kind: file`` domain that are dropped, by name, and the way each is run instead
DROPPED_FORMATS = {
    "gmsh_geo": "gmsh meshes a .geo geometry (py2gmsh); the decks that need it are rotted (AWVV_DECK_ROT) and the "
                "realizer builds no gmsh domain: run the deck with pro run MODEL.py, or state the geometry as "
                "kind: piecewise_linear",
    "gmsh": "gmsh meshes are not read by the realizer: convert to a ymf mesh (kind: discrete) or a tetgen mesh",
    "msh": "gmsh meshes are not read by the realizer: convert to a ymf mesh (kind: discrete) or a tetgen mesh",
    "stl": "an STL surface (TetGen's -Y mesh of a surface) is a later round of C5; mesh it with TetGen and read the "
           "result as format: tetgen",
    "hex": "a hexahedral mesh has no dispatched cell",
    "ymf": "a mesh in ymf's own format is a kind: discrete domain, which the realizer does not read yet",
    "2dm": "SMS meshes are converted to ymf with proteustoolkit/ymf-import-sms first",
    "3dm": "SMS meshes are converted to ymf with proteustoolkit/ymf-import-sms first",
    "adh": "an AdH mesh file is retired with the apps (C5 R7)",
}

#: what the realizer builds, as every refusal says it
BUILDS = ("the realizer builds a box domain, a hand-built boundary representation (kind: piecewise_linear), or reads a "
          "stored triangle/tetgen mesh (kind: file, format: tetgen)")

#: what a PUMI adaptive mesh asks for, named when a spec's domain or mesh says it
PUMI = ("a PUMI adaptive mesh is not dispatched: it is run from the deck with pro run MODEL.py --pumi (C5 R7 decides "
        "whether it ever is)")


def region_kind(split):
    """``"box"`` (a box, meshed), ``"stored"`` (a ``kind: file, format: tetgen`` mesh to read) or ``"polygon"`` (a
    hand-built ``kind: piecewise_linear`` PSLG or PLC) of the split's domain; any other region is refused
    (:class:`GeometryError`), by name where it is one the realizer drops."""
    region = split["domain"].get("region")
    if region is None:
        return "box"
    kind = region.get("kind")
    if kind == "piecewise_linear":
        return "polygon"
    if kind == "file":
        fmt = region.get("format")
        if fmt == "tetgen":
            return "stored"
        if str(fmt).lower() == "pumi":
            raise GeometryError(PUMI)
        raise GeometryError("%s; this one is a file region in format %s%s"
                            % (BUILDS, fmt, ": " + DROPPED_FORMATS[fmt] if fmt in DROPPED_FORMATS else ""))
    if kind == "discrete":
        raise GeometryError("%s; this one is a discrete domain (a mesh held in the spec): state its boundary "
                            "representation or write it as a tetgen mesh" % BUILDS)
    raise GeometryError("%s; this domain is kind %r" % (BUILDS, kind))


def stored_prefix(split):
    """The prefix of the stored mesh the domain names, or None unless the domain is one (:func:`region_kind`)."""
    if region_kind(split) != "stored":
        return None
    region = split["domain"]["region"]
    prefix = region["path"]
    if prefix.endswith((".node", ".ele")):
        prefix = os.path.splitext(prefix)[0]
    if split["domain"].get("lower") is None:
        raise GeometryError("a stored mesh is realized as the tank of its box: state the file domain's bounds "
                            "(bounds: {lower, upper})")
    return prefix


def stored_files(prefix, dim):
    """The files of a stored mesh the run reads: ``.node`` and ``.ele`` always, and the boundary entities'
    (``.edge`` of a triangle mesh, ``.face`` of a TetGen one), which carry the flags. The missing ones, by name."""
    needed = [".node", ".ele"] + [".edge" if dim == 2 else ".face"]
    return [prefix + s for s in needed if not os.path.exists(prefix + s)]


def stored_dimension(prefix):
    """The space dimension of a stored mesh, from its ``.node`` header."""
    with open(prefix + ".node") as f:
        for line in f:
            words = line.split("#")[0].split()
            if words:
                return int(words[1])
    raise GeometryError("%s.node is empty" % (prefix,))


def stored_element_size(prefix):
    """The element size of a stored mesh: the longest edge of its elements, which is what Proteus's ``mesh.h`` is.
    (A mesh that is already made has no h to state; the run's tolerances and regularization widths read the size, so
    it is measured.)"""
    import numpy

    def rows(suffix):
        with open(prefix + suffix) as f:
            lines = [l.split("#")[0].split() for l in f]
        lines = [l for l in lines if l]
        return lines[0], lines[1:]
    head, nodes = rows(".node")
    dim = int(head[1])
    x = numpy.array([[float(v) for v in l[1:1 + dim]] for l in nodes[:int(head[0])]])
    first = int(nodes[0][0])
    head, elements = rows(".ele")
    cells = numpy.array([[int(v) - first for v in l[1:1 + int(head[1])]] for l in elements[:int(head[0])]])
    longest = 0.0
    for a in range(cells.shape[1]):
        for b in range(a + 1, cells.shape[1]):
            longest = max(longest, float(numpy.linalg.norm(x[cells[:, a]] - x[cells[:, b]], axis=1).max()))
    return longest


def cells_of(realization, dim):
    """The cells per axis a realization states (``{"cells": n}`` or ``{"cells": {"x": n, "y": m}}``), as a list."""
    from ymf.discretizations import cells_per_axis
    return [int(c) for c in cells_per_axis(realization["cells"], dim)]


def structured_spacing(lower, upper, cells):
    """The node spacing along x of a structured mesh of ``cells`` per axis (the decks' ``L[0]/(nnx - 1)``), the
    element size ``he`` the run's tolerances and regularization widths read; 2-D only (see :func:`structured_options`)."""
    if len(cells) != 2:
        raise GeometryError("a structured two-phase mesh is a 2-D rectangle's (mesh: {cells: ...}); this domain is "
                            "%d-D: mesh it by element size (mesh: {h: ...})" % len(cells))
    return (upper[0] - lower[0]) / float(cells[0])


def structured_options(domain, lower, upper, cells):
    """Make a ``RectangularDomain``'s mesh the structured triangle mesh of ``cells`` per axis: the decks'
    ``MeshOptions.nnx/nny`` (nodes, one more than the cells), ``structured = True``, ``triangleFlag = 1`` (the diagonal
    the decks cut by), and ``he`` the node spacing along x (the deck's ``L[0]/(nnx - 1)``). Returns ``he``. Two-phase
    flow takes a 2-D rectangle (the decks that mesh one by nodes are all 2-D)."""
    he = structured_spacing(lower, upper, cells)
    options = domain.MeshOptions
    options.nnx, options.nny = [c + 1 for c in cells]
    options.structured = True
    options.triangleFlag = 1
    options.he = he
    return he


def stored_domain(prefix, dim):
    """The domain of a stored mesh: a PSLG (2-D) or PLC (3-D) domain whose ``polyfile`` is the mesh's prefix and whose
    ``genMesh`` is off, so that ``MeshTools`` reads ``<prefix>.node``, ``.ele`` and the boundary entities' flags as the
    decks do (``domain.MeshOptions.genMesh = False``). It holds no geometry: the mesh is the geometry, and its flags
    are what a condition's tags name. A missing file is refused by name."""
    from proteus import Domain
    missing = stored_files(prefix, dim)
    if missing:
        raise GeometryError("the stored mesh %s does not exist" % (missing[0],))
    domain = (Domain.PlanarStraightLineGraphDomain if dim == 2 else Domain.PiecewiseLinearComplexDomain)()
    domain.MeshOptions.genMesh = False
    domain.MeshOptions.he = stored_element_size(prefix)
    domain.polyfile = os.path.abspath(prefix)
    return domain


def polygon_flags(region):
    """The boundary flags a ``piecewise_linear`` region states: ``{"vertices": set, "segments": set, "facets": set}``
    of the non-zero ones (a flag of 0 is no boundary condition's)."""
    def flags(key, facets=False):
        values = region.get(key) or []
        out = set()
        for v in values:
            if isinstance(v, (list, tuple)):
                out.update(int(w) for w in v)
            else:
                out.add(int(v))
        return out - {0}
    return {"vertices": flags("vertex_flags"), "segments": flags("segment_flags"), "facets": flags("facet_flags")}


def _typed(value, where):
    """``facets`` and ``volumes`` are untyped in ymf's schema (``Any``), so a spec read from a file holds their numbers as
    text; the numbers, as integers (indices and flags), recursively. A number that is not one is refused by name."""
    if isinstance(value, (list, tuple)):
        return [_typed(v, where) for v in value]
    if isinstance(value, bool):
        raise GeometryError("%s: %r is not an index" % (where, value))
    if isinstance(value, (int, float)):
        if value != int(value):
            raise GeometryError("%s: %r is not an integer" % (where, value))
        return int(value)
    try:
        return int(str(value))
    except ValueError:
        raise GeometryError("%s: %r is not an integer" % (where, value)) from None


def polygon_domain(region, he, name, outdir, comm):
    """The Proteus domain of a hand-built ``kind: piecewise_linear`` region, meshed at element size ``he``: a
    ``PlanarStraightLineGraphDomain`` (2-D) or ``PiecewiseLinearComplexDomain`` (3-D) of its vertices, segments or
    facets, their flags, its holes and regions (:func:`proteus.DomainYMF.from_ymf`), its boundary tags named when the
    region names them. The PSLG/PLC is written to ``<outdir>/<name>.poly`` (rank 0) and meshed from it, by triangle
    or TetGen with Proteus's options for ``he`` (``ADRProblem.mesh_constraint``: the deck's ``VApq30Dena`` and
    ``VApq1.35q12feena``). ``domain.polyfile`` is that prefix."""
    from proteus import DomainYMF
    from proteus.ADRProblem import mesh_constraint
    dim = int(region.get("dimension") or (2 if region.get("segments") else 3))
    if dim == 2 and not region.get("segments"):
        raise GeometryError("a 2-D piecewise_linear region states its segments (a PSLG)")
    if dim == 3 and not region.get("facets"):
        raise GeometryError("a 3-D piecewise_linear region states its facets (a PLC)")
    block = dict(region, dimension=dim)
    for key in ("facets", "volumes"):
        if block.get(key) is not None:
            block[key] = _typed(block[key], "domain.%s" % key)
    domain = DomainYMF.from_ymf(block)
    domain.name = name
    domain.MeshOptions.he = float(he)
    domain.MeshOptions.triangleOptions = mesh_constraint(float(he), dim)
    domain.MeshOptions.triangleFlag = 0
    domain.MeshOptions.genMesh = True
    domain.polyfile = os.path.join(outdir, name)
    if comm.isMaster():
        cwd = os.getcwd()
        os.chdir(outdir)
        try:
            domain.writePoly(name)
        finally:
            os.chdir(cwd)
    comm.barrier()
    return domain
