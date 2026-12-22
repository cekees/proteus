"""The engine module (adrh_gen, experimental/adrh) for the tests: find it, or build it once and share it.

A test that needs the engine calls :func:`engine_environment` and launches its subprocesses with the environment it returns (it puts
``experimental/adrh`` and the directory of the built module on ``PROTEUS_ENGINE_PATH``); that call skips the test, saying why, when there is
no module. It decides once per process, at the first call and not at collection, since a build takes minutes.

Where the module comes from, in order:
 1. already importable from ``experimental/adrh`` (``sh build.sh gen``, CMake's adrh_gen next to the sources), from ``PROTEUS_ENGINE_PATH``
    or from ``PYTHONPATH``: used as it is;
 2. built here, when ``PROTEUS_ENGINE_BUILD=1`` (the default when the environment variable ``CI`` is set: the engine tests then run in CI
    instead of skipping; ``PROTEUS_ENGINE_BUILD=0`` turns it off): ``module.cpp`` and ``driver.cpp`` with ``-DADRH_GENERATED``, the
    command of ``build.sh gen``, with ``$CXX`` or ``c++`` and the pybind11 of the Python that runs the tests, into
    ``$PROTEUS_ENGINE_BUILD_DIR`` (default: a directory of the system's temp directory named by the Python version and a hash of
    the sources), under a file lock so that the workers of ``pytest -n`` build it once. About 2 minutes at -O1 (the build is for the
    tests: speed of the kernels is not what they check). It is built once per machine and source state.
 3. otherwise the tests skip, saying why (no compiler, no pybind11, building off).

Load it by path (``--import-mode=importlib`` does not put test/ on sys.path), as launch_output.py is.
"""
import hashlib
import os
import subprocess
import sys
import sysconfig
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ADRH = os.path.join(ROOT, "experimental", "adrh")
#: seconds for the build (the CI legs are slow machines)
BUILD_TIMEOUT = 1500
GLUE = ("engine_scalar", "engine_level", "engine_driver")


def _path_list(extra=()):
    return [p for p in (list(extra) + [ADRH] + os.environ.get("PROTEUS_ENGINE_PATH", "").split(os.pathsep)) if p]


def importable(extra=(), modules=GLUE):
    """The engine module and its glue import in a fresh interpreter with ``extra`` and the usual places on the path."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(_path_list(extra) + [p for p in sys.path if p] + [os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)
    code = "import importlib, os; [importlib.import_module(m) for m in (os.environ.get('ADRH_MODULE', 'adrh_gen'),) + %r]" % (tuple(modules),)
    try:
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, timeout=300).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _sources_hash():
    h = hashlib.sha256()
    names = sorted(n for n in os.listdir(ADRH) if n.endswith((".h", ".cpp")))
    for name in names:
        with open(os.path.join(ADRH, name), "rb") as fh:
            h.update(name.encode() + fh.read())
    for name in sorted(n for n in os.listdir(os.path.join(ROOT, "proteus")) if n.startswith("equivalent_polynomials") and n.endswith(".h")):
        with open(os.path.join(ROOT, "proteus", name), "rb") as fh:
            h.update(name.encode() + fh.read())
    return h.hexdigest()[:16]


def build_enabled():
    flag = os.environ.get("PROTEUS_ENGINE_BUILD")
    return flag == "1" if flag is not None else bool(os.environ.get("CI"))


def build_directory():
    return os.environ.get("PROTEUS_ENGINE_BUILD_DIR") or os.path.join(
        tempfile.gettempdir(), "proteus_adrh_gen_py%d%d_%s" % (sys.version_info[0], sys.version_info[1], _sources_hash()))


def build(directory):
    """Compile adrh_gen into ``directory`` (once; a lock file serializes the workers). Returns None, or why it could not."""
    import fcntl
    os.makedirs(directory, exist_ok=True)
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    target = os.path.join(directory, "adrh_gen" + ext)
    with open(os.path.join(directory, "build.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(target):
            return None
        try:
            import pybind11
        except ImportError:
            return "pybind11 is not installed"
        cxx = os.environ.get("CXX") or "c++"
        cmd = [cxx, "-O1", "-std=c++17", "-DADRH_GENERATED", "-shared", "-fPIC"]
        if sys.platform == "darwin":
            cmd += ["-undefined", "dynamic_lookup"]
        cmd += ["-I" + pybind11.get_include(), "-I" + sysconfig.get_paths()["include"], os.path.join(ADRH, "module.cpp"),
                os.path.join(ADRH, "driver.cpp"), "-o", target + ".part"]
        try:
            out = subprocess.run(cmd, cwd=ADRH, capture_output=True, text=True, timeout=BUILD_TIMEOUT)
        except FileNotFoundError:
            return "no C++ compiler (%s)" % cxx
        except subprocess.TimeoutExpired:
            return "the build of adrh_gen took more than %d s" % BUILD_TIMEOUT
        if out.returncode != 0:
            raise RuntimeError("building adrh_gen failed:\n" + out.stderr[-4000:])
        os.replace(target + ".part", target)
    return None


_CACHE = {}


def engine_path():
    """(directory to put on PROTEUS_ENGINE_PATH or '' when the module is importable as it is, None, why not)."""
    if "r" in _CACHE:
        return _CACHE["r"]
    if importable():
        result = ("", None)
    elif not build_enabled():
        result = (None, "the engine module adrh_gen is not built (sh experimental/adrh/build.sh gen; PROTEUS_ENGINE_BUILD=1 builds it here)")
    else:
        directory = build_directory()
        why = build(directory)
        if why:
            result = (None, "the engine module adrh_gen cannot be built: " + why)
        elif not importable([directory]):
            result = (None, "the engine module built in %s does not import" % directory)
        else:
            result = (directory, None)
    _CACHE["r"] = result
    return result


def engine_environment(base=None):
    """``base`` (default: the process's environment) with PROTEUS_ENGINE_PATH naming the built module's directory (when it had to be built),
    ``experimental/adrh`` and the process's own sys.path on PYTHONPATH."""
    env = dict(os.environ if base is None else base)
    directory, why = engine_path()
    if directory is None:
        pytest.skip(why)
    if directory:
        env["PROTEUS_ENGINE_PATH"] = os.pathsep.join([directory] + [p for p in env.get("PROTEUS_ENGINE_PATH", "").split(os.pathsep) if p])
    env["PYTHONPATH"] = os.pathsep.join(
        _path_list([directory] if directory else []) + [p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env.setdefault("FI_PROVIDER", "tcp")
    return env
