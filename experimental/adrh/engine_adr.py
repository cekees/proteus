"""The ADR family on the engine (C18 family 4, engine-2 row B3): proteus's Richards, ADR and TADR kernel calls answered by the engine's
element kernel through the pybind module `adrh_adr` (adr_module.cpp, adr_engine.h; `sh adr_build.sh`).

Contract (the same as engine_driver.make's, so that the engine switch can dispatch here once its owner adds the names):

  make(adrh_adr, name) -> (residual, jacobian)
      name   'richards', 'adr' (the plain path); 'tadr' refuses every call by name until its glue lands
      residual(d), jacobian(d): d the kernel's argument set of ONE call (a mapping of its names to numpy arrays and scalars, as the
             recording ArgumentsDict keeps it); the Jacobian's d is the residual's merged with its own. They do what the C++ kernel does to
             its output arrays (OUTPUTS[name]); nothing is returned.
      residual.supported(d) -> (True, '') | (False, reason): False leaves the call to proteus's kernel (the reason is counted).

  install({name: mode}, tolerance=1e-11) / reset() / report() / format_report()
      Replace the kernel class of proteus.kernels.<Module>.c<Module>_base before the model is built (as EngineSwitch.apply does for
      the level-set four): mode 'check' (proteus drives the run, the engine answers the same call on copies of the outputs, the
      largest difference relative to the run's largest entry of that output is kept), 'on' (the engine answers), 'off'.
      The kernel's other entry points (Richards's edge-based residual and mass matrix, FCT steps, inversion) stay proteus's and are
      counted by name in the report, so that a run never reads as covered when it was not.

  ENGINE_ADR=richards=check (a comma list; '*' for every family) installs from the environment: `python engine_adr.py run ...`
  runs `pro run ...` with it and writes the report (and RANK's JSON with ENGINE_ADR_REPORT=prefix).
"""
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

FAMILIES = {
    'richards': dict(module='proteus.kernels.Richards', base='cRichards_base',
                     methods=('calculateResidual', 'calculateJacobian'),
                     outputs=('globalResidual', 'q_m', 'q_u', 'q_theta', 'q_dV', 'cfl', 'velocity', 'q_velocity', 'ebqe_flux', 'ebqe_u',
                              'ebqe_theta', 'ebqe_velocity_ext', 'anb_seepage_flux_n', 'isDOFBoundary_u'),
                     others=('calculateResidual_entropy_viscosity', 'calculateMassMatrix', 'invert', 'FCTStep', 'ImplicitFCTStep',
                             'kth_FCT_step', 'calculateEdgeVelocity')),
    'adr': dict(module='proteus.kernels.ADR', base='cADR_base', methods=('calculateResidual', 'calculateJacobian'),
                outputs=('globalResidual', 'q_numDiff_u', 'cfl'), others=()),
    'tadr': dict(module='proteus.kernels.TADR', base='cTADR_base', methods=('calculateResidual', 'calculateJacobian'),
                 outputs=('globalResidual',),
                 others=('invert', 'FCTStep', 'calculateResidual_compatible', 'reconstructFlux_compatible', 'FCTStep_compatible')),
}
OTHER_REASON = {
    'calculateResidual_entropy_viscosity': 'edge-based scheme (STABILIZATION_TYPE > 0): residual not on the engine yet',
    'calculateMassMatrix': 'edge-based scheme (STABILIZATION_TYPE > 0): matrix not on the engine yet',
}
DEFAULT_TOLERANCE = 1.0e-11


def load_module():
    """The compiled module (adrh_adr), from this directory or ADRH_ADR_PATH."""
    for p in [q for q in os.environ.get('ADRH_ADR_PATH', '').split(os.pathsep) if q] + [HERE]:
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module('adrh_adr')


# ---------------------------------------------------------------------------------------------------------------------------------
# what the engine answers

def _scalar(d, key, default=None):
    v = d.get(key, default) if hasattr(d, 'get') else d[key]
    return v


def richards_supported(d):
    """(True, '') when the engine's Richards call (adr_engine.h richardsCall) is the kernel's; else (False, the reason)."""
    nS = d['mesh_l2g'].shape[1] - 1
    if d['u_l2g'].shape[1] != nS + 1:
        return False, 'not P1'
    if int(d.get('STABILIZATION_TYPE', 0)) != 0:
        return False, 'STABILIZATION_TYPE %d through calculateResidual' % int(d['STABILIZATION_TYPE'])
    if float(d.get('Theta', 1.0)) != 1.0:
        return False, 'Theta %g: the old-time flux terms are not on the engine yet' % float(d['Theta'])
    if float(d.get('VMS', 0.0)) != 0.0:
        return False, 'VMS %g: the subgrid term is not on the engine yet' % float(d['VMS'])
    if float(d.get('MOVING_DOMAIN', 0.0)) != 0.0:
        return False, 'moving domain'
    psk = int(d.get('PSK_TYPE', 0))
    if psk not in (0, 1, 2):
        return False, 'PSK_TYPE %d (Gardner / Hornung-Messing): no engine closure yet' % psk
    rowptr, colind = np.asarray(d['a_rowptr']), np.asarray(d['a_colind'])
    if not (np.array_equal(rowptr, np.arange(nS + 1)) and np.array_equal(colind, np.arange(nS))):
        return False, 'a non-diagonal conductivity'
    if np.asarray(d['KWs']).size != np.asarray(d['alpha']).size * nS:
        return False, 'KWs is not one diagonal per material'
    return True, ''


def adr_supported(d):
    """(True, '') for the plain ADR call (adr_engine.h adrCall); else (False, the reason)."""
    nS = d['mesh_l2g'].shape[1] - 1
    for key, what in (('embeddedBoundary', 'embedded boundary (cut cells, Nitsche)'), ('immersedBoundary', 'immersed interface (IFEM)'),
                      ('PG', 'Petrov-Galerkin IFEM test')):
        if int(d.get(key, 0)) != 0:
            return False, what + ': not on the engine yet'
    if d['u_l2g'].shape[1] != nS + 1:
        return False, 'not P1'
    return True, ''


def make(adrh, name):
    """(residual, jacobian) for the family `name`; see the module docstring."""
    if name not in FAMILIES:
        raise ValueError("no engine family '%s' (%s)" % (name, ', '.join(FAMILIES)))
    if name == 'richards':
        def residual(d):
            adrh.richards(d, False)

        def jacobian(d):
            adrh.richards(d, True)
        residual.supported = jacobian.supported = richards_supported
    elif name == 'adr':
        def residual(d):
            adrh.adr(d, False)

        def jacobian(d):
            adrh.adr(d, True)
        residual.supported = jacobian.supported = adr_supported
    else:
        def residual(d):
            raise NotImplementedError(name)
        jacobian = residual
        residual.supported = lambda d: (False, '%s: no engine glue yet' % name.upper())
    return residual, jacobian


# ---------------------------------------------------------------------------------------------------------------------------------
# the switch for the family (the level-set four's is proteus/EngineSwitch.py)

class _State(object):
    patched = []
    stats = {}


_STATE = _State()


def new_stats(mode, tolerance):
    return dict(mode=mode, tolerance=tolerance, calls=0, jac_calls=0, engine_calls=0, engine_jac_calls=0, fallback={}, others={},
                scale={}, worst={}, worst_j=0.0, worst_call_r=0.0, worst_call_j=0.0, time_engine=0.0, time_proteus=0.0)


def _relative(a, b, scale, key):
    """max |a - b| over the largest |b| of this output in the run so far (the gate's measure)."""
    scale[key] = max(scale.get(key, 0.0), float(np.abs(b).max()) if b.size else 0.0)
    return float(np.abs(a - b).max() / max(scale[key], 1e-300)) if b.size else 0.0


def _per_call(a, b):
    """max |a - b| over this call's own largest |b| (a run whose Newton solver visits a huge iterate sets the run's largest entry far
    above the converged calls': this measure is reported beside the gate's)."""
    m = float(np.abs(b).max()) if b.size else 0.0
    return float(np.abs(a - b).max() / m) if m > 0 else 0.0


class EngineCheckError(AssertionError):
    pass


def _recording(real_module):
    base = real_module.ArgumentsDict

    class Recording(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            object.__setattr__(self, 'seen', {})

        def __setitem__(self, key, value):
            self.seen[key] = value
            super().__setitem__(key, value)

    class Namespace(object):
        ArgumentsDict = Recording

        def __getattr__(self, attr):
            return getattr(real_module, attr)

    return Namespace()


# ENGINE_ADR_CAPTURE=FILE.npz:N writes the N-th residual call of the run (its arguments before the call and proteus's outputs after it)
# and the Jacobian call that follows it: the fixtures of engine_adr_test.py (in check mode, serial)
_CAPTURE = {}


def _capturing(name, call):
    spec = os.environ.get('ENGINE_ADR_CAPTURE')
    return bool(spec) and int(spec.rpartition(':')[2]) == call


def _snapshot(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.dtype != object:
            out[k] = np.array(v, copy=True)
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[k] = np.array(v)
    return out


def _save_capture(name):
    path = os.environ['ENGINE_ADR_CAPTURE'].rpartition(':')[0]
    (rin, rout), (jin, jout) = _CAPTURE['residual'], _CAPTURE['jacobian']
    arrays = {'family': np.array(name)}
    arrays.update({'r_in/' + k: v for k, v in rin.items()})
    arrays.update({'r_out/' + k: v for k, v in rout.items()})
    arrays.update({'j_in/' + k: v for k, v in jin.items() if k not in rin or not np.array_equal(v, rin[k])})
    arrays.update({'j_out/' + k: v for k, v in jout.items()})
    np.savez_compressed(path, **arrays)


def proxy_class(name, real, mode, engine, stats, raise_above=True):
    spec = FAMILIES[name]
    resid_name, jac_name = spec['methods']
    outs = spec['outputs']
    tol = stats['tolerance']

    class Proxy(object):
        def __init__(self, *a, **k):
            object.__setattr__(self, 'k', real(*a, **k))
            object.__setattr__(self, 'rseen', None)
            object.__setattr__(self, 'last', 'proteus')

        def __getattr__(self, attr):
            if attr == resid_name:
                return self.residual
            if attr == jac_name:
                return self.jacobian
            target = getattr(self.k, attr)
            if attr in spec['others']:
                why = OTHER_REASON.get(attr, attr + ': not on the engine yet')

                def counted(*a, **k):
                    stats['others'][why] = stats['others'].get(why, 0) + 1
                    if os.environ.get('ENGINE_ADR_REPORT') and sum(stats['others'].values()) % 25 == 0:
                        _write_report(quiet=True)
                    return target(*a, **k)
                return counted
            return target

        def _check(self, what, err):
            if raise_above and err > tol:
                raise EngineCheckError('engine check, %s %s: %.2e relative to the run\'s largest entry, above %.1e (call %d)'
                                       % (name, what, err, tol, stats['calls']))

        def residual(self, args, *extra):
            d = args.seen
            kernel = getattr(self.k, resid_name)
            ok, why = engine[0].supported(d)
            here = mode if ok else 'proteus'
            if not ok:
                stats['fallback'][why] = stats['fallback'].get(why, 0) + 1
            t0 = time.perf_counter()
            if here == 'check':
                pre = {k: np.array(d[k], copy=True) for k in outs if k in d}
                snap = _snapshot(d) if _capturing(name, stats['calls']) else None
                kernel(args, *extra)
                if snap is not None:
                    _CAPTURE['residual'] = (snap, {k: np.array(d[k], copy=True) for k in pre})
                post = {k: np.array(d[k], copy=True) for k in pre}
                for k in pre:
                    d[k][...] = pre[k]
                t1 = time.perf_counter()
                stats['time_proteus'] += t1 - t0
                engine[0](d)
                stats['time_engine'] += time.perf_counter() - t1
                stats['engine_calls'] += 1
                for k in pre:
                    err = _relative(d[k], post[k], stats['scale'], k)
                    stats['worst'][k] = max(err, stats['worst'].get(k, 0.0))
                    if k == 'globalResidual':
                        stats['worst_call_r'] = max(_per_call(d[k], post[k]), stats['worst_call_r'])
                    d[k][...] = post[k]
                self._check('residual', stats['worst'].get('globalResidual', 0.0))
            elif here == 'on':
                engine[0](d)
                stats['engine_calls'] += 1
                stats['time_engine'] += time.perf_counter() - t0
            else:
                kernel(args, *extra)
                stats['time_proteus'] += time.perf_counter() - t0
            stats['calls'] += 1
            if os.environ.get('ENGINE_ADR_REPORT') and stats['calls'] % 25 == 0:
                _write_report(quiet=True)          # a run stopped by its time limit still leaves its numbers
            object.__setattr__(self, 'last', here)
            object.__setattr__(self, 'rseen', d)

        def jacobian(self, args, *extra):
            kernel = getattr(self.k, jac_name)
            d = dict(self.rseen or {})
            d.update(args.seen)
            here = mode
            if self.rseen is None or self.last == 'proteus':
                ok, why = engine[1].supported(d)
                if not ok:
                    stats['fallback'][why] = stats['fallback'].get(why, 0) + 1
                    here = 'proteus'
            stats['jac_calls'] += 1
            t0 = time.perf_counter()
            if here == 'check':
                G = args.seen['globalJacobian']
                pre = np.array(G, copy=True)
                snap = _snapshot(d) if (_capturing(name, stats['calls'] - 1) and 'residual' in _CAPTURE
                                        and 'jacobian' not in _CAPTURE) else None
                kernel(args, *extra)
                post = np.array(G, copy=True)
                if snap is not None:
                    _CAPTURE['jacobian'] = (snap, {'globalJacobian': np.array(post, copy=True)})
                    _save_capture(name)
                G[:] = pre
                t1 = time.perf_counter()
                stats['time_proteus'] += t1 - t0
                engine[1](d)
                stats['time_engine'] += time.perf_counter() - t1
                stats['engine_jac_calls'] += 1
                err = _relative(G, post, stats['scale'], 'globalJacobian')
                stats['worst_j'] = max(err, stats['worst_j'])
                stats['worst_call_j'] = max(_per_call(G, post), stats['worst_call_j'])
                G[:] = post
                self._check('Jacobian', err)
            elif here == 'on':
                engine[1](d)
                stats['engine_jac_calls'] += 1
                stats['time_engine'] += time.perf_counter() - t0
            else:
                kernel(args, *extra)
                stats['time_proteus'] += time.perf_counter() - t0

    return Proxy


def reset():
    for module, attr, original in reversed(_STATE.patched):
        setattr(module, attr, original)
    _STATE.patched = []


def install(choices, tolerance=DEFAULT_TOLERANCE, adrh=None, raise_above=True):
    """choices {family: mode}; returns the stats dict ({family: stats})."""
    reset()
    _STATE.stats = {}
    from proteus import cArgumentsDict
    for name, mode in choices.items():
        if mode == 'off':
            continue
        if mode not in ('on', 'check'):
            raise ValueError('engine %s: %r is not on, check or off' % (name, mode))
        spec = FAMILIES[name]
        module = importlib.import_module(spec['module'])
        adrh = adrh or load_module()
        stats = _STATE.stats[name] = new_stats(mode, tolerance)
        real = getattr(module, spec['base'])
        _STATE.patched.append((module, spec['base'], real))
        _STATE.patched.append((module, 'cArgumentsDict', module.cArgumentsDict))
        module.cArgumentsDict = _recording(cArgumentsDict)
        setattr(module, spec['base'], proxy_class(name, real, mode, make(adrh, name), stats, raise_above))
    return _STATE.stats


def report():
    out = {}
    for name, s in _STATE.stats.items():
        out[name] = {k: v for k, v in s.items() if k != 'scale'}
    return out


def format_report():
    lines = []
    for name, s in report().items():
        line = 'engine %-8s %-5s R calls %d (engine %d), J calls %d (engine %d)' % (name, s['mode'], s['calls'], s['engine_calls'],
                                                                                     s['jac_calls'], s['engine_jac_calls'])
        if s['mode'] == 'check' and s['engine_calls']:
            line += '; worst relative: R %.1e, J %.1e (per call: R %.1e, J %.1e)' % (
                s['worst'].get('globalResidual', 0.0), s['worst_j'], s['worst_call_r'], s['worst_call_j'])
        if s['fallback']:
            line += '; left to proteus: ' + '; '.join('%s (%d)' % kv for kv in s['fallback'].items())
        if s['others']:
            line += '; other entry points (proteus): ' + '; '.join('%s (%d)' % kv for kv in s['others'].items())
        lines.append(line)
    return '\n'.join(lines)


def _parse(text):
    out = {}
    for item in [t.strip() for t in (text or '').split(',') if t.strip()]:
        key, _, mode = item.partition('=')
        if not _:
            key, mode = '*', key
        for k in (FAMILIES if key == '*' else [key]):
            out[k] = mode
    return out


def _write_report(quiet=False):
    prefix = os.environ.get('ENGINE_ADR_REPORT')
    rank = 0
    try:
        from proteus import Comm
        rank = Comm.get().rank()
    except Exception:
        pass
    if prefix:
        path = '%s.%d.json' % (prefix, rank)
        with open(path + '.tmp', 'w') as f:
            json.dump(report(), f, indent=1, default=float)
        os.replace(path + '.tmp', path)          # a run killed while writing leaves the last complete report
    if rank == 0 and not quiet:
        print(format_report(), flush=True)


def main(argv):
    """python engine_adr.py run MODEL.py ... : `pro run` with ENGINE_ADR installed (no exception on a difference: it is reported)."""
    import atexit
    install(_parse(os.environ.get('ENGINE_ADR', '*=check')), float(os.environ.get('ENGINE_ADR_TOLERANCE', DEFAULT_TOLERANCE)),
            raise_above=os.environ.get('ENGINE_ADR_RAISE', '0') == '1')
    atexit.register(_write_report)
    from proteus.cli import main as pro
    return pro(argv)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
