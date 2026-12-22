"""C5 R2: the two-phase tank's boundary setters and value forms through the ymf dispatch path.

``pro run SPEC.ymf`` imposes, per side of the tank, what a region's closed conditions say: ``no_slip`` (setNoSlip),
a velocity inlet (setConstantInletVelocity), a pressure outlet (setConstantOutletPressure), a hydrostatic outlet
(setHydrostaticPressureOutletWithDepth). Each run is compared with the hand-written deck's (``bc_dambreak.py``, the
dam break of damBreakLevelSet.py with the sides set by option, and damBreakLevelSet3D.py ``noSlip=True``) on one rank and
on two (the partition pinned): bitwise where the spec's arithmetic is the setter's, by an error norm where the setter's
smoothed profile is not the spec's sharp one.
"""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
h5py = pytest.importorskip("h5py")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.join(os.path.dirname(HERE), "TwoPhaseFlow")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _mpiexec()


def _run(command, cwd, ranks):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    if ranks > 1:
        command = [MPIEXEC, "-n", str(ranks)] + command
    return subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=900, env=env)


def _parun():
    found = shutil.which("parun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    return [found] if found else [sys.executable, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts",
                                                               "parun")]


def _arrays(path, stem):
    out = {}
    with h5py.File(str(path), "r") as f:
        def visit(key, item):
            if not isinstance(item, h5py.Dataset):
                return
            value = item[()]
            if isinstance(value, numpy.ndarray) and value.dtype.kind in "SOU":
                value = numpy.array([v.replace(stem.encode() + b".h5", b"<archive>.h5") for v in value])
            elif isinstance(value, bytes):
                value = value.replace(stem.encode() + b".h5", b"<archive>.h5")
            out[key] = value
        f.visititems(visit)
    return out


#: case -> (the deck's folder, the deck, its parun options, the spec, bitwise? else the largest relative difference
#: allowed of a field)
CASES = {
    "no_slip": (HERE, "bc_dambreak.py", "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True left='no_slip' "
                "right='no_slip' bottom='no_slip'", "bc_no_slip.ymf", None),
    "inlet": (HERE, "bc_dambreak.py", "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True left='inlet'",
              "bc_inlet.ymf", None),
    "outlet": (HERE, "bc_dambreak.py", "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True right='pressure_outlet'",
               "bc_outlet.ymf", None),
    "hydrostatic": (HERE, "bc_dambreak.py", "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True right='hydrostatic'",
                    "bc_hydrostatic.ymf", 1e-10),
    # the 3-D tank: damBreakLevelSet3D.py's noSlip walls
    "no_slip_3d": (DECKS, "damBreakLevelSet3D.py", "final_time=0.03 dt_output=0.01 he=0.4 noSlip=True",
                   "bc_no_slip3d.ymf", None),
}


@pytest.fixture(scope="module")
def free_slip_run(tmp_path_factory):
    """The deck with every side free slip: what a run is when the boundary setters do nothing."""
    folder = tmp_path_factory.mktemp("free")
    shutil.copy(os.path.join(HERE, "bc_dambreak.py"), str(folder))
    ran = _run(_parun() + ["--TwoPhaseFlow", "bc_dambreak.py", "-l1", "-C",
                           "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True"], folder, 1)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    return _arrays(folder / "bc_dambreak.h5", "bc_dambreak")


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_spec_runs_the_deck(tmp_path, case, ranks, free_slip_run):
    if ranks > 1 and MPIEXEC is None:
        pytest.skip("mpiexec not available")
    folder, script, options, spec_file, tolerance = CASES[case]
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    shutil.copy(os.path.join(folder, script), str(deck))
    ran = _run(_parun() + ["--TwoPhaseFlow", script, "-l1", "-C", options], deck, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    ran = _run([sys.executable, "-m", "proteus.cli", "run", os.path.join(HERE, spec_file), "--outdir", str(spec)],
               spec, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    assert "level_set_five -- split, dispatched to flow RANS2P" in ran.stdout
    (archive,) = [f for f in os.listdir(str(spec)) if f.endswith(".h5")]
    expected = _arrays(deck / (script[:-3] + ".h5"), script[:-3])
    found = _arrays(spec / archive, archive[:-3])
    assert sorted(found) == sorted(expected)
    assert float(numpy.abs(found["velocity_t4"]).max()) > 0.0
    # the boundary was imposed: the run is not the one with free-slip sides
    if case != "no_slip_3d":
        assert not numpy.array_equal(found["velocity_t4"], free_slip_run["velocity_t4"])
    if tolerance is None:
        different = [key for key in expected if not numpy.array_equal(found[key], expected[key])]
        assert not different, "%d of %d datasets differ: %s" % (len(different), len(expected), different[:10])
        return
    worst = 0.0
    for key, want in expected.items():
        got = found[key]
        if want.dtype.kind != "f" or key.startswith("solver_state/"):
            continue
        scale = max(float(numpy.abs(want).max()), 1e-300)
        worst = max(worst, float(numpy.abs(got - want).max()) / scale)
    assert worst <= tolerance, "the largest relative difference of a field is %g (allowed %g)" % (worst, tolerance)
