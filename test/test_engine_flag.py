"""``pro run --engine`` and ``pro run SPEC.ymf --engine`` (C18 Phase 2): the flag reaches proteus.EngineSwitch.

Nothing here needs the engine module: the flag's words and errors, the request that every problem built afterwards starts from, the
report at the end of a run, and what the switch's kernel proxy does around a kernel that keeps state between calls. The damBreak runs
through ``pro run --engine`` itself are in test_engine_dambreak.py (they need the module).
"""
import os

import numpy
import pytest

from proteus import EngineSwitch
from proteus.cli import build_parser


@pytest.fixture(autouse=True)
def _clean():
    EngineSwitch.request(None)
    EngineSwitch.reset()
    EngineSwitch.clear_totals()
    yield
    EngineSwitch.request(None)
    EngineSwitch.reset()
    EngineSwitch.clear_totals()


def test_the_words_of_the_flag():
    assert EngineSwitch.parse_request("on") == {"*": "on"}
    assert EngineSwitch.parse_request("vof=check, ncls=on") == {"vof": "check", "ncls": "on"}
    assert EngineSwitch.parse_request("") == {}
    for bad in ("sometimes", "vof=sometimes", "rans=on"):
        with pytest.raises(ValueError):
            EngineSwitch.parse_request(bad)


def test_pro_run_parses_the_flag():
    parser = build_parser()
    assert parser.parse_args(["run", "x.py"]).engine is None
    assert parser.parse_args(["run", "x.py", "--engine", "check"]).engine == "check"
    assert parser.parse_args(["run", "x.py", "--engine", "vof=on,ncls=check"]).engine == "vof=on,ncls=check"
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(["run", "x.py", "--engine", "bogus"])
    assert stop.value.code == 2


def test_the_request_is_what_problems_start_with_and_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("PROTEUS_ENGINE", "ncls=on")
    assert EngineSwitch.EngineChoices().active() == {"ncls": "on"}
    EngineSwitch.request("vof=check")
    assert EngineSwitch.requested() == "vof=check"
    assert EngineSwitch.EngineChoices().active() == {"vof": "check"}
    EngineSwitch.request("on")
    assert set(EngineSwitch.EngineChoices().active().values()) == {"on"} and len(EngineSwitch.EngineChoices().active()) == 4
    EngineSwitch.request("off")
    assert EngineSwitch.EngineChoices().active() == {}         # off beats the environment's on
    EngineSwitch.request(None)
    assert EngineSwitch.EngineChoices().active() == {"ncls": "on"}
    with pytest.raises(ValueError):
        EngineSwitch.request("bogus")
    assert EngineSwitch.requested() is None


def test_apply_requested_with_everything_off_installs_nothing(monkeypatch):
    monkeypatch.delenv("PROTEUS_ENGINE", raising=False)
    EngineSwitch.request("off")
    assert EngineSwitch.apply_requested() == {}
    assert EngineSwitch.installed() == {}


def test_the_report_is_silent_unless_the_engine_was_asked_for(monkeypatch, capsys):
    monkeypatch.delenv("PROTEUS_ENGINE", raising=False)
    lines = []
    assert EngineSwitch.log_report(lines.append) == ""
    EngineSwitch.request("off")
    assert EngineSwitch.log_report(lines.append) == ""
    assert lines == [] and capsys.readouterr().out == ""
    EngineSwitch.request("on")          # asked for, and no model of the run is one the engine covers: it says so
    text = EngineSwitch.log_report(lines.append)
    assert "engine on requested: no model of this run is one the engine covers" in text
    assert lines == [text] and text in capsys.readouterr().out


def test_the_report_names_what_stayed_proteus_s(capsys):
    EngineSwitch._STATE.stats = {"vof": EngineSwitch._new_stats("vof", "on", 1e-8)}
    s = EngineSwitch._STATE.stats["vof"]
    s["calls"], s["engine_calls"], s["fallback"] = 10, 7, {"useMetrics 0: the generated functors state the metric tau": 3}
    lines = []
    text = EngineSwitch.log_report(lines.append)
    assert "engine vof   on       10 calls,     7 answered by the engine; left to proteus: useMetrics 0" in text
    assert EngineSwitch.totals()["vof"] == dict(calls=10, engine_calls=7, fallback={"useMetrics 0: the generated functors state the metric tau": 3})
    EngineSwitch.clear_totals()
    EngineSwitch._STATE.stats = {}
    assert EngineSwitch.totals() == {}


def test_ymf_run_takes_the_flag_and_refuses_it_with_check(tmp_path):
    from proteus.cli import ymfrun
    spec = tmp_path / "x.ymf"
    spec.write_text("name: x\n")
    with pytest.raises(SystemExit) as stop:
        ymfrun.main([str(spec), "--engine", "bogus"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit) as stop:                                     # bitwise --check against the engine's rounding
        ymfrun.main([str(spec), "--engine", "vof=on", "--check"])
    assert stop.value.code == 2
    assert EngineSwitch.requested() is None                                     # nothing was requested by a refused command line


def test_an_adr_run_says_the_engine_does_not_answer_it_yet(monkeypatch, capsys, tmp_path):
    """ymfrun.solve is the ADR path: with the engine requested it prints one note and goes on as with --engine off."""
    from proteus import ADRProblem, runtime
    from proteus.cli import ymfrun

    class Reached(Exception):
        pass

    def stop(*args, **kwargs):
        raise Reached
    monkeypatch.setattr(runtime, "start", lambda *a, **k: None)
    monkeypatch.setattr(ymfrun, "run_arguments", lambda *a, **k: {"stabilization": "supg"})
    monkeypatch.setattr(ymfrun, "with_paths_from", lambda problem, base: problem)
    monkeypatch.setattr(ADRProblem, "run", stop)
    for words, noted in (("on", True), ("vof=check", True), ("off", False), (None, False)):
        EngineSwitch._REQUEST[0] = words
        with pytest.raises(Reached):
            ymfrun.solve({}, object(), "adr", {}, str(tmp_path), "x", False, {}, opts=object())
        out = capsys.readouterr().out
        assert ("an ADR run, which the engine does not answer yet" in out) is noted, (words, out)
    EngineSwitch._REQUEST[0] = None


# ---------------------------------------------------------------------------------------------------------------------
# the proxy around a kernel that keeps state between calls (MCorr.h's gf.useExact, set by its residual and read by elementSolve)

class _Kernel(object):
    """A stand-in for cMCorr_base: calculateResidual sets state that elementSolve reads (as MCorr.h's `gf.useExact = useExact` does)."""

    def __init__(self):
        self.useExact = None
        self.residuals = 0

    def calculateResidual(self, args, useExact):
        self.useExact = useExact
        self.residuals += 1
        args.seen["globalResidual"] += 100.0

    def calculateJacobian(self, args, useExact):
        pass

    def elementSolve(self, args):
        return self.useExact


class _Args(object):
    def __init__(self):
        outs = EngineSwitch.MODELS["mcorr"]["outputs"]
        self.seen = {k: numpy.zeros(3) for k in outs}


class _Backend(object):
    name = "fake"

    def make(self, name):
        def residual(d, *extra):
            d["globalResidual"] += 1.0
        return EngineSwitch._callables(residual, lambda d, *extra: None)


def test_the_kernel_state_a_skipped_residual_would_have_set_is_set_before_the_kernel_s_other_methods():
    stats = EngineSwitch._new_stats("mcorr", "on", 1e-8)
    proxy = EngineSwitch._proxy_class("mcorr", _Kernel, "on", _Backend(), stats)()
    args = _Args()
    proxy.calculateResidual(args, 1)                    # answered by the engine: the kernel did not run
    assert proxy.k.residuals == 0 and stats["engine_calls"] == 1
    assert args.seen["globalResidual"].tolist() == [1.0, 1.0, 1.0]
    assert proxy.elementSolve(args) == 1                # the kernel ran the residual's call once, so its state is the call's
    assert proxy.k.residuals == 1
    assert args.seen["globalResidual"].tolist() == [1.0, 1.0, 1.0]      # and what it wrote was put back
    proxy.elementSolve(args)
    assert proxy.k.residuals == 1                       # only once per engine-answered residual
    proxy.calculateResidual(args, 0)
    assert proxy.elementSolve(args) == 0 and proxy.k.residuals == 2
