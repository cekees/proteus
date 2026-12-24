"""C5 R3: the geometry of a dispatched run is the deck's, on one rank and on two.

Each case makes the mesh two ways, each in a directory of its own (``geometry_probe.py``, one process under
``mpiexec``, the partition pinned by ``-mat_partitioning_type current``):

* the deck's domain (or the SpatialTools shapes the deck assembles), meshed as the deck meshes it;
* the spec's domain, as ``proteus.DispatchRun`` and ``proteus.DispatchGeometry`` build it from ymf's plain data.

The two meshes must be bitwise equal on every rank: the nodes and their coordinates, the elements, the flags of the nodes,
elements and boundaries, the global counts. The boundary conditions are not part of these cases (a hand-built domain's
conditions by mesh tag are C5 R2's); what is compared is what the deck builds and the spec says.

=================  ========================================================  =================================
deck class         deck                                                      spec
=================  ========================================================  =================================
structured cells   risingBubble.py (RectangularDomain, nnx, nny)              box, ``mesh: {cells: {x, y}}``
stored 3-D         marin.py, moses.py (meshMarin, genMesh off)               ``kind: file, format: tetgen``
stored 3-D tank    damBreakLevelSet3D.py's own mesh, read back               ``kind: file`` with the tank's flags
hand-built PSLG    TwoDimBucklingFlow.py, fillingTank.py (flags, regions)    ``kind: piecewise_linear``
hand-built PLC     marin.py, moses.py (facets, holes, regions)               ``kind: piecewise_linear``
holes, obstacles   TankWithObstacles2D, Rectangle, Circle holes, CustomShape  ``kind: piecewise_linear`` + holes
SWFlow             obstacle_flow.py (CustomShape, Circle hole), mach_flow.py ``piecewise_linear`` + inflow part
=================  ========================================================  =================================
"""
import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("ymf.symbolic.split")
numpy = pytest.importorskip("numpy")
yaml = pytest.importorskip("yaml")

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.dirname(HERE)
TWO_PHASE = os.path.join(TEST, "TwoPhaseFlow")
SW = os.path.join(TEST, "SWFlow")
PROBE = os.path.join(HERE, "geometry_probe.py")
TIMEOUT = 600


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _mpiexec()


def _env(**extra):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")       # triangle, tetgen
    # the test process's own sys.path (the installed proteus in CI, the worktree with PYTHONPATH on a workstation):
    # never the checkout, whose extensions are not built where proteus is installed
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env.update(extra)
    return env


def _probe(arguments, cwd, ranks, **env):
    command = [sys.executable, PROBE] + [str(a) for a in arguments]
    if ranks > 1:
        command = [MPIEXEC, "-n", str(ranks)] + command
    ran = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=TIMEOUT, env=_env(**env))
    assert ran.returncode == 0, "%s\n%s\n%s" % (" ".join(command), ran.stdout[-3000:], ran.stderr[-3000:])


def _mesh(out, ranks):
    return [dict(numpy.load("%s.%d.npz" % (out, r))) for r in range(ranks)]


def _same_mesh(deck, spec, ranks):
    """The two probes' per-rank arrays, equal bitwise; returns the global counts (nodes, elements, boundaries)."""
    ours, theirs = _mesh(deck, ranks), _mesh(spec, ranks)
    for rank, (a, b) in enumerate(zip(ours, theirs)):
        assert sorted(a) == sorted(b)
        different = [k for k in a if not numpy.array_equal(a[k], b[k])]
        assert not different, "rank %d: %s differ" % (rank, different)
    counts = [int(v) for v in ours[0]["counts"][[0, 1, 5]]]
    print("%s nodes, elements, boundary facets: %s; %d rank(s), every array bitwise equal"
          % ("global" if ranks == 1 else "rank 0's", counts, ranks))
    return counts


def _write(tmp, name, text):
    path = tmp / name
    path.write_text(text)
    return str(path)


def _spec(tmp, name, base, domain, mesh, entry="level_set_five", time="[0, 0.03]", strong_form=None, remove=()):
    """``<name>.ymf``: ``base`` (one of this directory's specs) with its domain replaced by ``domain`` (a ymf domain
    block) and its mesh by ``mesh`` (flow YAML). The base's own mesh is removed first: a file can remove only what it
    composes, so the removal is a file of its own."""
    for f in os.listdir(HERE):
        if f.endswith(".ymf"):
            shutil.copy(os.path.join(HERE, f), str(tmp / f))
    _write(tmp, name + "_nomesh.ymf", 'extends: %s\nremove:\n  - "solution_paths.discretizations[%s].mesh"\n%s'
           % (base, entry, "".join('  - "%s"\n' % r for r in remove)))
    block = dict(domain, time=[float(v) for v in time.strip("[]").split(",")])
    more = textwrap.indent(yaml.safe_dump(strong_form, sort_keys=False), " " * 4) if strong_form else ""
    text = ("extends: %s_nomesh.ymf\n\nmodel:\n  strong_form:\n%s    domain:\n%s\nsolution_paths:\n  discretizations:\n"
            "    - name: %s\n      mesh: %s\n") % (name, more, textwrap.indent(yaml.safe_dump(block, sort_keys=False),
                                                                               " " * 6), entry, mesh)
    return _write(tmp, name + ".ymf", text)


def _skip_without_mpi(ranks):
    if ranks > 1 and MPIEXEC is None:
        pytest.skip("mpiexec not available")


RANKS = pytest.mark.parametrize("ranks", (1, 2))


# --------------------------------------------------------------------------------------------------------------------
# two-phase flow: structured cells, stored meshes (2-D and 3-D), hand-built PSLG and PLC, holes and obstacles
# --------------------------------------------------------------------------------------------------------------------

@RANKS
def test_a_structured_two_phase_mesh_is_the_decks_nnx_nny(tmp_path, ranks):
    """risingBubble.py meshes its 1 x 2 tank by nodes (nnx = 5 * 2**refinement + 1, nny = 2 nnx; here refinement 1:
    11 x 22 nodes); the spec states the cells (10 x 21)."""
    _skip_without_mpi(ranks)
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    _probe(["tp-deck", os.path.join(TWO_PHASE, "risingBubble.py"), "out", "-C", "refinement=1"], deck, ranks)
    path = _spec(spec, "bubble_cells", "dambreak_short.ymf", {"kind": "box", "lower": [0.0, 0.0], "upper": [1.0, 2.0]},
                 "{cells: {x: 10, y: 21}}",
                 strong_form={"boundary_regions": [{"name": "walls", "where": "x = 0 or x = 1 or y = 0"},
                                                   {"name": "top", "where": "y = 2"}]})
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"cells": {"x": 10, "y": 21}})], spec, ranks)
    nodes, elements, boundary = _same_mesh(deck / "out", spec / "out", ranks)
    if ranks == 1:
        assert (nodes, elements) == (11 * 22, 2 * 10 * 21)
        assert boundary == 2 * (10 + 21)


@RANKS
@pytest.mark.parametrize("deck", ["marin.py", "moses.py"])
def test_a_stored_3d_mesh_is_read_as_the_deck_reads_it(tmp_path, ranks, deck):
    """marin.py and moses.py read the stored TetGen mesh meshMarin (genMesh off, node partition) with flags of their
    own; ``kind: file, format: tetgen`` reads the same files: 193 nodes, 477 tetrahedra, 1135 faces."""
    _skip_without_mpi(ranks)
    stem = tmp_path / "deck"
    stem.mkdir()
    spec = tmp_path / "spec"
    spec.mkdir()
    _probe(["tp-deck", os.path.join(TWO_PHASE, deck), "out"], stem, ranks)
    prefix = os.path.join(TWO_PHASE, "meshMarin")
    path = _spec(spec, "stored3d", "dambreak3d_short.ymf",
                 {"kind": "file", "format": "tetgen", "path": prefix,
                  "bounds": {"lower": [0.0, 0.0, 0.0], "upper": [3.22, 1.0, 2.0]}}, "{levels: 1}")
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"levels": 1})], spec, ranks)
    nodes, elements, _ = _same_mesh(stem / "out", spec / "out", ranks)
    if ranks == 1:
        assert (nodes, elements) == (193, 477)


@RANKS
def test_a_stored_3d_tank_mesh_is_read_back_as_made(tmp_path, ranks):
    """damBreakLevelSet3D.py's tank, meshed by TetGen (he = 0.4), then read from its files by the spec as a stored mesh
    (the tank's flags: z- 1, x- 2, y+ 3, x+ 4, y- 5, z+ 6)."""
    _skip_without_mpi(ranks)
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    shutil.copy(os.path.join(TWO_PHASE, "damBreakLevelSet3D.py"), str(deck))
    _probe(["tp-deck", "damBreakLevelSet3D.py", "out", "-C", "he=0.4"], deck, ranks)
    assert (deck / "meshDamBreak3D.face").exists()
    path = _spec(spec, "stored3d_tank", "dambreak3d_short.ymf",
                 {"kind": "file", "format": "tetgen", "path": str(deck / "meshDamBreak3D"),
                  "bounds": {"lower": [0.0, 0.0, 0.0], "upper": [3.22, 1.0, 1.8]}}, "{levels: 1}")
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"levels": 1})], spec, ranks)
    _same_mesh(deck / "out", spec / "out", ranks)


def test_the_conditions_of_a_stored_3d_tank_are_set_from_the_flags_it_stores(tmp_path):
    """A stored mesh of the 3-D tank: each face's setter is chosen from the flag the mesh stores for it, as for the 2-D
    tank (before R3 a stored mesh was refused in 3-D)."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    from proteus.DispatchRun import tank_sides
    stored = tmp_path / "tank3d"
    for suffix in (".node", ".ele", ".face", ".edge"):
        (tmp_path / ("tank3d" + suffix)).write_text("0 3 0 0\n")
    path = _spec(tmp_path, "tags3d", "dambreak3d_short.ymf",
                 {"kind": "file", "format": "tetgen", "path": str(stored),
                  "bounds": {"lower": [0.0, 0.0, 0.0], "upper": [3.22, 1.0, 1.8]},
                  "boundary_tags": {"bottom": 1, "left": 2, "front": 3, "right": 4, "back": 5, "top": 6}},
                 "{levels: 1}")
    text = open(path).read() + textwrap.dedent("""
    """)
    doc, _, _ = load(path)
    doc = plain(doc)
    doc["model"]["strong_form"]["boundary_regions"] = [{"name": "walls", "tags": ["bottom", "left", "front", "right",
                                                                                   "back"]},
                                                       {"name": "top", "tags": ["top"]}]
    split = split_problem(doc, "level_set_five")
    sides = tank_sides(split)
    assert {s: v[1] for s, v in sides.items()} == {"z+": "setAtmosphere", "z-": "setFreeSlip", "x-": "setFreeSlip",
                                                    "x+": "setFreeSlip", "y-": "setFreeSlip", "y+": "setFreeSlip"}
    assert {s: v[0] for s, v in sides.items()}["z+"] == "top"


def _deck_block(deck, tmp, *context):
    """The deck's domain as a ymf block (``DomainYMF.to_ymf``: the vertices, segments or facets, flags, holes and
    regions the deck assembled), and its element size."""
    out = tmp / "block.json"
    _probe(["block", deck, out] + (["-C", context[0]] if context else []), tmp, 1)
    data = json.loads(out.read_text())
    return data["block"], data["he"]


def _hand_built(tmp_path, ranks, deck, context, base="dambreak_short.ymf"):
    """Mesh the deck's hand-built domain from its own PSLG (regenerated, whatever mesh the deck reads) and the
    spec's ``piecewise_linear`` block of it at the same element size; returns the global counts."""
    _skip_without_mpi(ranks)
    work, spec = tmp_path / "deck", tmp_path / "spec"
    work.mkdir()
    spec.mkdir()
    block, he = _deck_block(deck, work, context)
    _probe(["tp-deck", deck, "out", "--regenerate", "-C", context], work, ranks)
    block = {k: v for k, v in block.items() if k not in ("name", "units")}
    path = _spec(spec, "hand_built", base, block, "{h: %r}" % he)
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"h": he})], spec, ranks)
    return _same_mesh(work / "out", spec / "out", ranks)


@RANKS
@pytest.mark.parametrize("deck, context", [("TwoDimBucklingFlow.py", "he=0.1"), ("fillingTank.py", "he=0.1")])
def test_a_hand_built_pslg_with_flags_and_regions_is_the_decks(tmp_path, ranks, deck, context):
    """TwoDimBucklingFlow and fillingTank write their tank as vertices, segments, vertex and segment flags and a
    region (the decks that read a stored mesh made from it): the spec states the PSLG, and triangle meshes both."""
    nodes, elements, boundary = _hand_built(tmp_path, ranks, os.path.join(TWO_PHASE, deck), context)
    print("%s: %d nodes, %d elements, %d boundary facets" % (deck, nodes, elements, boundary))
    assert nodes > 30 and elements > nodes


@RANKS
@pytest.mark.parametrize("deck", ["marin.py", "moses.py"])
def test_a_hand_built_plc_with_holes_is_the_decks(tmp_path, ranks, deck):
    """marin.py's and moses.py's PLC (the tank's facets, the box-shaped holes, a region), meshed by TetGen at Proteus's
    options for he (``--constraint``: the dispatch's, not the deck's q1.25)."""
    _skip_without_mpi(ranks)
    work, spec = tmp_path / "deck", tmp_path / "spec"
    work.mkdir()
    spec.mkdir()
    deck = os.path.join(TWO_PHASE, deck)
    block, he = _deck_block(deck, work, "he=0.4")
    assert block["kind"] == "piecewise_linear" and block["holes"] and block["facets"]
    _probe(["tp-deck", deck, "out", "--constraint", "-C", "he=0.4"], work, ranks)
    block = {k: v for k, v in block.items() if k not in ("name", "units")}
    path = _spec(spec, "hand_built_plc", "dambreak3d_short.ymf", block, "{h: %r}" % he)
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"h": he})], spec, ranks)
    nodes, elements, _ = _same_mesh(work / "out", spec / "out", ranks)
    assert elements > 100


@RANKS
@pytest.mark.parametrize("shape", ["tank_obstacles", "rectangle_hole", "circle_hole", "custom_shape"])
def test_obstacles_holes_and_custom_shapes_are_the_decks(tmp_path, ranks, shape):
    """A TankWithObstacles2D (a sill and a ramp), a Tank2D with a Rectangle hole, a CustomShape with a Circle hole
    (obstacle_flow's) and a CustomShape (mach_flow's): the polygon SpatialTools assembles is the spec's vertices,
    segments, flags and holes, and the mesh is the same."""
    _skip_without_mpi(ranks)
    work, spec = tmp_path / "deck", tmp_path / "spec"
    work.mkdir()
    spec.mkdir()
    _probe(["block", "shape:" + shape, work / "block.json"], work, 1)
    data = json.loads((work / "block.json").read_text())
    block = {k: v for k, v in data["block"].items() if k not in ("name", "units")}
    he = data["he"]
    _probe(["tp-shape", shape, "out", "--constraint"], work, ranks)
    path = _spec(spec, "shape", "dambreak_short.ymf", block, "{h: %r}" % he)
    _probe(["tp-spec", path, "level_set_five", spec / "out", json.dumps({"h": he})], spec, ranks)
    nodes, elements, _ = _same_mesh(work / "out", spec / "out", ranks)
    assert elements > 50
    if shape.endswith("hole"):
        # the hole is a hole: no element has its centre inside it
        mesh = _mesh(spec / "out", 1)[0]
        centre = {"rectangle_hole": (3.0, 1.5), "circle_hole": (10.0, 5.0)}[shape]
        x = mesh["nodeArray"][mesh["elementNodesArray"]][:, :, :2].mean(axis=1)
        nearest = numpy.hypot(x[:, 0] - centre[0], x[:, 1] - centre[1]).min()
        assert nearest > 0.1


# --------------------------------------------------------------------------------------------------------------------
# shallow water: the obstacle and the custom shape of SWFlow's decks
# --------------------------------------------------------------------------------------------------------------------

def _sw_spec(tmp, name, block, h):
    return _spec(tmp, name, "box_inflow.ymf", block, "{h: %r}" % h, entry="convex_limited", time="[0, 1]")


@RANKS
@pytest.mark.parametrize("deck, shape, he", [("obstacle_flow.py", "circle_hole", 2.0),
                                              ("mach_flow.py", "custom_shape", 1.0)])
def test_the_shallow_water_decks_with_a_hole_or_a_custom_shape_mesh_as_dispatched(tmp_path, ranks, deck, shape, he):
    """obstacle_flow.py (a rectangle with a cylinder cut out) and mach_flow.py (a pentagon): SWFlow's p and n modules
    mesh the deck's domain (its genMesh=False is the stored-mesh hack of its test, set True here) and the dispatch's."""
    _skip_without_mpi(ranks)
    work, spec = tmp_path / "deck", tmp_path / "spec"
    work.mkdir()
    spec.mkdir()
    _probe(["block", "shape:" + shape, work / "block.json"], work, 1)
    block = {k: v for k, v in json.loads((work / "block.json").read_text())["block"].items()
             if k not in ("name", "units")}
    _probe(["sw-deck", os.path.join(SW, deck), "out", "-C", "he=%r" % he], work, ranks, GEOMETRY_PROBE_GENMESH="1")
    path = _sw_spec(spec, "sw_hand_built", block, he)
    _probe(["sw-spec", path, "convex_limited", spec / "out", json.dumps({"h": he})], spec, ranks)
    nodes, elements, _ = _same_mesh(work / "out", spec / "out", ranks)
    assert elements > 50


# --------------------------------------------------------------------------------------------------------------------
# what is refused, by name
# --------------------------------------------------------------------------------------------------------------------

def _split(tmp_path, domain, mesh="{h: 0.4}", base="dambreak_short.ymf"):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    path = _spec(tmp_path, "refused", base, domain, mesh)
    doc, _, _ = load(path)
    doc = plain(doc)
    return doc, split_problem(doc, "level_set_five")


@pytest.mark.parametrize("fmt, words", [
    ("gmsh_geo", "py2gmsh"),
    ("msh", "gmsh meshes are not read"),
    ("stl", "STL"),
    ("hex", "hexahedral"),
])
def test_gmsh_and_the_other_formats_are_refused_by_name(tmp_path, fmt, words):
    from proteus.DispatchRun import RealizeError, _stored
    _, split = _split(tmp_path, {"kind": "file", "format": fmt, "path": "x.geo",
                                 "bounds": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]}}, "{levels: 1}")
    with pytest.raises(RealizeError, match=words):
        _stored(split)


def test_a_pumi_mesh_is_refused_by_name(tmp_path):
    from proteus.DispatchGeometry import GeometryError, region_kind
    with pytest.raises(GeometryError, match="PUMI.*pro run MODEL.py --pumi"):
        region_kind({"domain": {"region": {"kind": "file", "format": "pumi", "path": "x"}}})


def test_a_hand_built_two_phase_domain_names_what_it_lacks(tmp_path):
    """The two-phase realizer sets BC_RANS setters on a box tank's sides: a hand-built domain's conditions by mesh tag are
    C5 R2's, said by name before anything runs."""
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, precheck
    block = {"kind": "piecewise_linear", "vertices": [[0.0, 0.0], [3.22, 0.0], [3.22, 1.8], [0.0, 1.8]],
             "segments": [[0, 1], [1, 2], [2, 3], [3, 0]], "segment_flags": [1, 2, 3, 4], "vertex_flags": [1, 1, 3, 3]}
    doc, split = _split(tmp_path, block)
    with pytest.raises(RealizeError, match="hand-built.*boundary conditions by mesh tag"):
        precheck(doc, dispatch(doc, "level_set_five"), split, ranks=1)


def test_a_structured_two_phase_mesh_is_2d_only(tmp_path):
    from proteus.DispatchGeometry import GeometryError, structured_spacing
    with pytest.raises(GeometryError, match="2-D rectangle"):
        structured_spacing([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [4, 4, 4])
    assert structured_spacing([0.0, 0.0], [3.0, 1.0], [30, 10]) == 3.0 / 30


def test_a_stored_mesh_whose_boundary_file_is_missing_is_refused_by_name(tmp_path):
    from proteus.DispatchGeometry import GeometryError, stored_domain
    for suffix in (".node", ".ele"):
        (tmp_path / ("m" + suffix)).write_text("0 3 0 0\n")
    with pytest.raises(GeometryError, match=r"m\.face does not exist"):
        stored_domain(str(tmp_path / "m"), 3)
    with pytest.raises(GeometryError, match=r"m\.edge does not exist"):
        stored_domain(str(tmp_path / "m"), 2)


def test_a_piecewise_linear_region_states_its_segments_or_facets():
    from proteus.DispatchGeometry import GeometryError, polygon_domain

    class Comm(object):
        def isMaster(self):
            raise AssertionError("nothing is written")
    with pytest.raises(GeometryError, match="segments"):
        polygon_domain({"kind": "piecewise_linear", "dimension": 2, "vertices": [[0.0, 0.0]]}, 0.1, "x", "/", Comm())
    with pytest.raises(GeometryError, match="facets"):
        polygon_domain({"kind": "piecewise_linear", "dimension": 3, "vertices": [[0.0, 0.0, 0.0]]}, 0.1, "x", "/",
                       Comm())


def _found(doc, split):
    from proteus.Dispatch import dispatch
    return dispatch(doc, "level_set_five")


@pytest.mark.parametrize("realization, words", [
    ({}, "give mesh: \\{h: \\.\\.\\.\\} or mesh: \\{cells"),
    ({"h": 0.4, "cells": 10}, "give mesh: \\{h: \\.\\.\\.\\} or mesh: \\{cells"),
    ({"h": 0.4, "levels": 2}, "levels > 1"),
])
def test_the_two_phase_realizer_says_how_a_box_is_meshed(tmp_path, realization, words):
    from proteus.DispatchRun import RealizeError, two_phase
    doc, split = _split(tmp_path, {"kind": "box", "lower": [0.0, 0.0], "upper": [3.22, 1.8]})
    with pytest.raises(RealizeError, match=words):
        two_phase(doc, _found(doc, split), split, realization, "x", str(tmp_path))


def test_a_structured_two_phase_mesh_of_a_3d_box_is_refused_by_name(tmp_path):
    from proteus.DispatchRun import RealizeError, two_phase
    doc, split = _split(tmp_path, {"kind": "box", "lower": [0.0, 0.0, 0.0], "upper": [3.22, 1.0, 1.8]},
                        "{cells: 10}", base="dambreak3d_short.ymf")
    with pytest.raises(RealizeError, match="2-D rectangle"):
        two_phase(doc, _found(doc, split), split, {"cells": 10}, "x", str(tmp_path))


def test_a_stored_mesh_is_read_as_it_is_not_meshed_again(tmp_path):
    from proteus.DispatchRun import RealizeError, two_phase
    doc, split = _split(tmp_path, {"kind": "file", "format": "tetgen", "path": str(tmp_path / "m"),
                                   "bounds": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]}}, "{levels: 1}")
    with pytest.raises(RealizeError, match="read as it is"):
        two_phase(doc, _found(doc, split), split, {"h": 0.1}, "x", str(tmp_path))


def _sw_split(tmp_path, domain, mesh="{h: 2.0}"):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    path = _sw_spec(tmp_path, "sw_refused", domain, 2.0) if mesh == "{h: 2.0}" else _spec(
        tmp_path, "sw_refused", "box_inflow.ymf", domain, mesh, entry="convex_limited", time="[0, 1]")
    doc, _, _ = load(path)
    doc = plain(doc)
    return doc, split_problem(doc, "convex_limited")


@pytest.mark.parametrize("realization, words", [
    ({"cells": 20}, "meshed by triangle at element size h"),
    ({"h": 2.0, "levels": 2}, "meshed by triangle at element size h"),
])
def test_a_hand_built_shallow_water_domain_is_meshed_by_element_size(tmp_path, realization, words):
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, shallow_water
    block = {"kind": "piecewise_linear", "vertices": [[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [0.0, 10.0]],
             "segments": [[0, 1], [1, 2], [2, 3], [3, 0]]}
    doc, split = _sw_split(tmp_path, block)
    with pytest.raises(RealizeError, match=words):
        shallow_water(doc, dispatch(doc, "convex_limited"), split, realization, "x", str(tmp_path))


# --------------------------------------------------------------------------------------------------------------------
# the readers' own words, in process
# --------------------------------------------------------------------------------------------------------------------

def test_a_discrete_domain_or_an_unknown_kind_is_refused_by_name():
    from proteus.DispatchGeometry import GeometryError, region_kind
    with pytest.raises(GeometryError, match="discrete domain"):
        region_kind({"domain": {"region": {"kind": "discrete"}}})
    with pytest.raises(GeometryError, match="kind 'sphere'"):
        region_kind({"domain": {"region": {"kind": "sphere"}}})
    assert region_kind({"domain": {"lower": [0, 0], "upper": [1, 1]}}) == "box"
    assert region_kind({"domain": {"region": {"kind": "file", "format": "tetgen", "path": "m"}}}) == "stored"
    assert region_kind({"domain": {"region": {"kind": "piecewise_linear"}}}) == "polygon"


def test_a_stored_mesh_is_named_with_or_without_its_extension_and_needs_its_bounds():
    from proteus.DispatchGeometry import GeometryError, stored_prefix
    domain = {"lower": [0, 0, 0], "upper": [1, 1, 1], "region": {"kind": "file", "format": "tetgen", "path": "a/m.node"}}
    assert stored_prefix({"domain": domain}) == "a/m"
    domain["region"]["path"] = "a/m.ele"
    assert stored_prefix({"domain": domain}) == "a/m"
    domain["region"]["path"] = "a/m"
    assert stored_prefix({"domain": domain}) == "a/m"
    assert stored_prefix({"domain": {"lower": [0, 0], "upper": [1, 1]}}) is None
    del domain["lower"]
    with pytest.raises(GeometryError, match="state the file domain's bounds"):
        stored_prefix({"domain": domain})


def test_the_dimension_of_a_stored_mesh_is_its_node_header(tmp_path):
    from proteus.DispatchGeometry import GeometryError, stored_dimension
    (tmp_path / "a.node").write_text("# a comment\n\n  4 3 0 1\n")
    assert stored_dimension(str(tmp_path / "a")) == 3
    (tmp_path / "b.node").write_text("# nothing here\n\n")
    with pytest.raises(GeometryError, match=r"b\.node is empty"):
        stored_dimension(str(tmp_path / "b"))


def test_a_stored_domain_is_the_meshs_box_not_a_geometry(tmp_path):
    from proteus.DispatchGeometry import stored_domain
    (tmp_path / "m.node").write_text("3 2 0 1\n0 0 0 1\n1 1 0 1\n2 0 1 1\n")
    (tmp_path / "m.ele").write_text("1 3 0\n0 0 1 2\n")
    (tmp_path / "m.edge").write_text("0 0\n")
    domain = stored_domain(str(tmp_path / "m"), 2)
    assert domain.MeshOptions.genMesh is False
    assert domain.polyfile == str(tmp_path / "m")


def test_the_numbers_of_a_spec_read_from_a_file_are_made_integers_or_refused_by_name():
    from proteus.DispatchGeometry import GeometryError, _typed
    assert _typed([["0", "1", 2.0], ("3",)], "facets") == [[0, 1, 2], [3]]
    for bad, words in ((True, "not an index"), (1.5, "not an integer"), ("x", "not an integer")):
        with pytest.raises(GeometryError, match=words):
            _typed([bad], "facets")


def test_a_hand_built_domain_is_refused_where_the_tank_is_built(tmp_path):
    """:func:`precheck` says it first; the tank builder says it too, for a caller that did not check."""
    from proteus.DispatchRun import POLYGON_BOUNDARY, RealizeError, _tank
    block = {"kind": "piecewise_linear", "vertices": [[0.0, 0.0], [3.22, 0.0], [3.22, 1.8], [0.0, 1.8]],
             "segments": [[0, 1], [1, 2], [2, 3], [3, 0]], "segment_flags": [1, 2, 3, 4], "vertex_flags": [1, 1, 3, 3]}
    _, split = _split(tmp_path, block)
    with pytest.raises(RealizeError, match="hand-built"):
        _tank(split, 0.4, "x", str(tmp_path), None)
    assert "hand-built" in POLYGON_BOUNDARY


def test_a_structured_tank_with_cells_that_do_not_fit_the_box_is_refused_where_it_is_built(tmp_path):
    from proteus.DispatchRun import RealizeError, _tank
    _, split = _split(tmp_path, {"kind": "box", "lower": [0.0, 0.0], "upper": [3.22, 1.8]})
    with pytest.raises(RealizeError):
        _tank(split, 0.4, "x", str(tmp_path), None, cells=[4, 4, 4])


def test_a_shallow_water_run_of_a_3d_split_or_a_missing_stored_mesh_is_refused_by_name(tmp_path):
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, shallow_water
    doc, split = _sw_split(tmp_path, {"kind": "box", "lower": [0.0, 0.0], "upper": [40.0, 10.0]})
    split = dict(split, dim=3)
    with pytest.raises(RealizeError, match="builds a 2-D box"):
        shallow_water(doc, dispatch(doc, "convex_limited"), split, {"h": 2.0}, "x", str(tmp_path))
    stored = {"kind": "file", "format": "tetgen", "path": str(tmp_path / "gone"),
              "bounds": {"lower": [0.0, 0.0], "upper": [40.0, 10.0]}}
    doc, split = _sw_split(tmp_path, stored, "{levels: 1}")
    with pytest.raises(RealizeError, match=r"gone\.node does not exist"):
        shallow_water(doc, dispatch(doc, "convex_limited"), split, {"levels": 1}, "x", str(tmp_path))
