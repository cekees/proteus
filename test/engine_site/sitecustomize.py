"""Run any Python process of the tests with the engine on: the level-set tests of the engine's Phase 2 gate (engine_levelset_gate.py).

Put this directory first on PYTHONPATH and set ``PROTEUS_ENGINE_SITE=1`` and ``PROTEUS_ENGINE=on|check|vof=on,...``: every process
(pytest and its xdist workers, ``mpiexec python helper.py``, ``python -m proteus.cli run``) then installs
``proteus.EngineSwitch`` when the first ``NumericalSolution.NS_base`` is built, which is after the helper's own ``Comm.init()``
and before any model is, so a p and n module deck or a helper that builds its models by hand reaches the engine as a
TwoPhaseFlowProblem does. At exit (also through ``os._exit``, which test/conftest.py ends a pytest run with) each process writes what the engine answered to
``$PROTEUS_ENGINE_TOTALS/<pid>.json`` ({model: {calls, engine_calls}}, EngineSwitch.totals()) when that variable names a directory.
Without PROTEUS_ENGINE_SITE this file does nothing.
"""
import os
import sys

if os.environ.get("PROTEUS_ENGINE_SITE"):
    import atexit
    import importlib.abc
    import importlib.machinery
    import json

    class _AfterNumericalSolution(importlib.abc.MetaPathFinder):
        done = False

        def find_spec(self, name, path, target=None):
            if name != "proteus.NumericalSolution" or self.done:
                return None
            self.done = True
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            loader = spec.loader
            exec_module = loader.exec_module

            def wrapped(module):
                exec_module(module)
                init = module.NS_base.__init__
                state = {"done": False}

                def install_first(self, *a, **k):
                    if not state["done"]:
                        state["done"] = True
                        from proteus import EngineSwitch
                        EngineSwitch.apply_requested()
                    init(self, *a, **k)
                module.NS_base.__init__ = install_first
            loader.exec_module = wrapped
            return spec

    sys.meta_path.insert(0, _AfterNumericalSolution())

    def _write_totals():
        directory = os.environ.get("PROTEUS_ENGINE_TOTALS")
        if not directory or "proteus.EngineSwitch" not in sys.modules:
            return
        totals = sys.modules["proteus.EngineSwitch"].totals()
        if totals:
            with open(os.path.join(directory, "%d.json" % os.getpid()), "w") as fh:
                json.dump(totals, fh)
    atexit.register(_write_totals)

    # test/conftest.py ends the process with os._exit from an atexit handler it registers later than this one, which runs before it
    _real_exit = os._exit

    def _exit_after_totals(status):
        try:
            _write_totals()
        finally:
            _real_exit(status)
    os._exit = _exit_after_totals
