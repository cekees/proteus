"""damBreak 2D and 3D with the level-set four on the engine (C18 Phase 2 gate), serial and on 2 ranks.

test/TwoPhaseFlow/damBreakLevelSet.py (2D: RANS2P, VOF, NCLS, RDLS, MCorr) and damBreakLevelSet3D.py (3D) run by
twophaseflow_partition_mpi.py with ``PROTEUS_ENGINE=on`` and with the engine off, on 1 and on 2 ranks (partition pinned with
``-mat_partitioning_type current``). Three things are asserted:
  * the engine answered every call of VOF, NCLS, RDLS and MCorr on every rank (what each process reports through
    test/engine_site: EngineSwitch.totals()): the branch under test executes, and nothing was left to proteus;
  * the final dofs of every model component agree with the same run on proteus's kernels: the largest relative difference over a
    component's dofs is below ``ENGINE_TOLERANCE`` (measured below);
  * in 2D the engine's run on 2 ranks agrees with its serial run.

The engine module is found or built by engine_module.py (built when ``CI`` is set: about 2 minutes once per machine); without it the
tests skip. Each launch has a timeout (launch_output.run).

Measured on macOS arm64 (2026-12-22, engine module at -O1, ATOL 1e-10), the largest relative difference of the final dofs over the model
components: engine on against off, 2D (he 0.1, t = 0.3) 5.8e-12 on 1 rank and 5.7e-12 on 2; 3D (he 0.4, t = 0.1) 1.6e-12 on 1 rank and on 2.
The engine's serial run against its 2-rank run: 2D 1.1e-13 (with proteus's kernels 4.6e-14). 3D: 2.2e-3, and the same 2.2e-3 with
proteus's own kernels, so the 3D deck is not partition independent at he 0.4 with or without the engine (not compared here; a C0
question). Engine calls per run: 2D 98 VOF, 126 NCLS, 2760 RDLS, 100 MCorr; 3D 56, 72, 998, 52, all answered by the engine.
"""
import importlib.util
import json
import os
import shutil
import sys

import numpy
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch_output = _load("launch_output")
engine_module = _load("engine_module")
HELPER = os.path.join(HERE, "twophaseflow_partition_mpi.py")
ENGINE_TOLERANCE = 1e-9
MODELS = ("vof", "ncls", "rdls", "mcorr")


def _mpiexec():
    bindir = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpirun"):
        candidate = os.path.join(bindir, name)
        if os.path.exists(candidate):
            return candidate
    return shutil.which("mpiexec") or shutil.which("mpirun")


MPIEXEC = _mpiexec()
CASES = {
    "2d": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1", FT=0.3, ATOL=1e-10, MAXITS=1000),
    "3d": dict(DECK="damBreakLevelSet3D.py", OPTS="he=0.4", FT=0.1, ATOL=1e-10, MAXITS=1000),
}


def _field(ranks, cwd, engine, **overrides):
    """(u, names, totals): the dofs of the run, the model names, and EngineSwitch.totals() summed over the ranks."""
    os.makedirs(str(cwd), exist_ok=True)
    totals_dir = os.path.join(str(cwd), "totals")
    os.makedirs(totals_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PETSC_OPTIONS"] = (env.get("PETSC_OPTIONS", "") + " -mat_partitioning_type current").strip()
    env["PROTEUS_ENGINE"] = engine
    env.pop("PROTEUS_ENGINE_TOLERANCE", None)
    env = engine_module.engine_environment(env)
    if engine != "off":
        # every process also reports what the engine answered (the sitecustomize of test/engine_site)
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "engine_site"), env["PYTHONPATH"]])
        env.update(PROTEUS_ENGINE_SITE="1", PROTEUS_ENGINE_TOTALS=totals_dir)
    env.update({k: str(v) for k, v in overrides.items()})
    argv = [sys.executable, HELPER] if ranks == 1 else [MPIEXEC, "-n", str(ranks), sys.executable, HELPER]
    launch_output.run(argv, cwd=cwd, env=env, timeout=1800)
    names = dict(line.strip().split(",") for line in open(os.path.join(str(cwd), "models.csv")))
    u = numpy.loadtxt(os.path.join(str(cwd), "u.csv"), delimiter=",", skiprows=1)
    totals = {}
    files = sorted(os.listdir(totals_dir))
    for name in files:
        with open(os.path.join(totals_dir, name)) as fh:
            for model, h in json.load(fh).items():
                t = totals.setdefault(model, dict(calls=0, engine_calls=0, fallback={}))
                t["calls"] += h["calls"]
                t["engine_calls"] += h["engine_calls"]
                t["fallback"].update(h["fallback"])
    return u, {int(k): v for k, v in names.items()}, totals, len(files)


def _differences(a, b, names):
    assert a.shape == b.shape and numpy.abs(a[:, :4] - b[:, :4]).max() < 1e-10
    out = {}
    for key in numpy.unique(a[:, 0]):
        k = a[:, 0] == key
        name = names[int(key)] if int(key) % 100 == 0 else "%s[%d]" % (names[int(key)], int(key) % 100)
        out[name] = numpy.abs(a[k, 4] - b[k, 4]).max() / (numpy.abs(a[k, 4]).max() + 1e-300)
    return out


def _answered_everything(totals, processes, ranks):
    assert set(totals) >= set(MODELS), totals
    for name in MODELS:
        t = totals[name]
        assert t["calls"] > 0, (name, totals)
        assert t["engine_calls"] == t["calls"] and not t["fallback"], (name, t)
    assert processes >= ranks            # every rank reported (and the step helper has no others)


@pytest.mark.parametrize("case", sorted(CASES))
def test_dambreak_level_set_four_on_the_engine_serial(tmp_path, case):
    options = CASES[case]
    legacy, names, none, _ = _field(1, tmp_path / "off", "off", **options)
    assert none == {}
    engine, _, totals, processes = _field(1, tmp_path / "on", "on", **options)
    _answered_everything(totals, processes, 1)
    worst = _differences(legacy, engine, names)
    assert max(worst.values()) < ENGINE_TOLERANCE, worst


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.parametrize("case", sorted(CASES))
def test_dambreak_level_set_four_on_the_engine_two_ranks(tmp_path, case):
    options = CASES[case]
    legacy, names, _, _ = _field(2, tmp_path / "off2", "off", **options)
    engine, _, totals, processes = _field(2, tmp_path / "on2", "on", **options)
    _answered_everything(totals, processes, 2)
    worst = _differences(legacy, engine, names)
    assert max(worst.values()) < ENGINE_TOLERANCE, worst
    if case == "2d":      # the engine's serial run is its 2-rank run (the 3D deck's serial and 2-rank runs differ by 2e-3 with proteus's kernels too)
        serial, _, _, _ = _field(1, tmp_path / "on1", "on", **options)
        worst = _differences(serial, engine, names)
        assert max(worst.values()) < ENGINE_TOLERANCE, worst


# ---------------------------------------------------------------------------------------------------------------------
# the flag itself: pro run MODEL.py --engine on|check|off

def _pro_run(cwd, *args):
    import subprocess
    env = engine_module.engine_environment()
    env.pop("PROTEUS_ENGINE", None)
    env["OMP_NUM_THREADS"] = "1"
    out = subprocess.run([sys.executable, "-m", "proteus.cli", "run"] + list(args), cwd=str(cwd), env=env, capture_output=True, text=True,
                         timeout=900)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    return out.stdout


def _report_lines(stdout):
    return {line.split()[1]: line for line in stdout.splitlines() if line.startswith("engine ") and " calls," in line}


def test_pro_run_engine_flag_on_a_two_phase_deck(tmp_path):
    deck = os.path.join(HERE, "TwoPhaseFlow", "damBreakLevelSet.py")
    shutil.copy(deck, str(tmp_path))
    context = "final_time=0.1 he=0.1 genMesh=True dt_output=0.05"
    on = _report_lines(_pro_run(tmp_path, "damBreakLevelSet.py", "--engine", "on", "-C", context))
    assert set(on) == set(MODELS)
    for name, line in on.items():
        calls, answered = [int(v) for v in line.replace(",", " ").split() if v.isdigit()][:2]
        assert calls > 0 and answered == calls, line               # every call answered by the engine
    check = _report_lines(_pro_run(tmp_path, "damBreakLevelSet.py", "--engine", "check", "-C", context))
    assert set(check) == set(MODELS) and all("worst relative difference" in line for line in check.values())
    one = _report_lines(_pro_run(tmp_path, "damBreakLevelSet.py", "--engine", "vof=on", "-C", context))
    assert set(one) == {"vof"}
    assert _report_lines(_pro_run(tmp_path, "damBreakLevelSet.py", "--engine", "off", "-C", context)) == {}
    assert _report_lines(_pro_run(tmp_path, "damBreakLevelSet.py", "-C", context)) == {}


def test_pro_run_engine_flag_on_an_so_module_says_what_it_leaves_to_proteus(tmp_path):
    """An so module has no TwoPhaseFlowProblem: the flag installs the switch before the models are built. This deck's coefficients are
    not the dam break spec's (sc_alpha, useMetrics, epsFact_redist...): those calls stay proteus's, and the report names why."""
    src = os.path.join(HERE, "levelset", "rotation")
    for name in os.listdir(src):
        path = os.path.join(src, name)
        if os.path.isfile(path):
            shutil.copy(path, str(tmp_path))
    report = _report_lines(_pro_run(tmp_path, "ls_rotation_2d_so.py", "--engine", "on"))
    assert set(report) == set(MODELS)
    assert "sc_alpha: the deck sets 1.0, the spec states 1.5" in report["vof"]
    assert "useMetrics 0" in report["ncls"]
    assert "epsFact_redist: the deck sets 0.33, the spec states 0.75" in report["rdls"]
    assert "left to proteus" not in report["mcorr"]


@pytest.mark.parametrize("engine", ["on", "check"])
def test_pro_run_engine_flag_on_a_two_phase_spec(tmp_path, engine):
    """pro run SPEC.ymf --engine: DispatchRun builds the TwoPhaseFlowProblem, which starts with the requested choices."""
    work = tmp_path / "dispatch"
    shutil.copytree(os.path.join(HERE, "dispatch"), str(work))
    report = _report_lines(_pro_run(work, "dambreak_short.ymf", "--engine", engine))
    assert set(report) == set(MODELS)
    for line in report.values():
        calls, answered = [int(v) for v in line.replace(",", " ").split() if v.isdigit()][:2]
        assert calls > 0 and answered == calls, line
        assert ("worst relative difference" in line) is (engine == "check"), line
