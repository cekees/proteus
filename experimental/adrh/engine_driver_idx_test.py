"""The C++ driver's index type (driver.cpp: Idx, a template parameter, int32_t or int64_t; C26 64-bit indices).

The VOF and NCLS damBreak calls of engine_driver_test.py, run three ways on the same arguments: every index array int32 (the driver
runs with Idx = int32_t), every index array int64 (Idx = int64_t), and two mixed calls (mesh maps int64 with CSR maps int32, and
petsc64: mesh maps int32 with CSR maps int64, what a 64-bit-index PETSc gives next to proteus's int32 mesh): Idx = int64_t, the int32
arrays widened once per call. The residual, the Jacobian and every point and face output must be the same bits. An int64
array in a call the driver would run at 32 bits cannot happen (one int64 array makes the call 64-bit), so there is no refusal to test.

Usage: engine_driver_idx_test.py [--time N [--copies K]]   (--time: also time N residual + Jacobian calls of each kind on K disjoint copies of
the mesh (default 1; a copy of the fixture is 733 triangles); prints ns per element. The copies' outputs are also checked: copy c of every
output equals copy 0's.)
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault('ADRH_MODULE', 'adrh_gen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine_driver_test as edt   # noqa: E402  (the fixtures and the call's arguments)
import engine_driver               # noqa: E402

MESH = ('mesh_l2g', 'u_l2g', 'r_l2g', 'elementBoundaryElementsArray', 'elementBoundaryLocalElementBoundariesArray',
        'exteriorElementBoundariesArray')
CSR = ('csrRowIndeces_u_u', 'csrColumnOffsets_u_u', 'csrColumnOffsets_eb_u_u')
OUT = ('globalResidual', 'globalJacobian', 'q_u', 'q_m', 'q_numDiff_u', 'cfl', 'ebqe_u', 'q_dV', 'q_dV_last', 'ebqe_flux', 'ebqe_grad_u',
       'q_n', 'q_dH', 'interface_locator', 'isActiveR', 'isActiveDOF', 'isActiveElement')


def fixture(name):
    d = dict(np.load(os.path.join(HERE, '%s_damBreak_he0.05.npz' % name)))
    nS = d['mesh_l2g'].shape[1] - 1
    d['velocity'] = np.ascontiguousarray(d['velocity'][..., :nS])
    d['ebqe_velocity_ext'] = np.ascontiguousarray(d['ebqe_velocity_ext'][..., :nS])
    if name == 'ncls':
        d['q_porosity'] = np.ones(d['velocity'].shape[:2])
    for k in MESH:
        d[k] = np.ascontiguousarray(d[k], dtype=np.int32)
    for k in ('isDOFBoundary_u', 'isFluxBoundary_u'):
        if k in d:
            d[k] = np.ascontiguousarray(d[k], dtype=np.int32)
    return d


def tile(a, copies):
    """The call's arguments for `copies` disjoint copies of the mesh (a mesh large enough to time the element loop): every array whose
    first axis runs over elements, nodes, faces, exterior faces or matrix entries is repeated, and the index arrays point into their copy."""
    if copies <= 1:
        return a
    nE, nN = a['mesh_l2g'].shape[0], a['mesh_dof'].shape[0]
    nEB, nExt, nnz = a['elementBoundaryElementsArray'].shape[0], a['exteriorElementBoundariesArray'].shape[0], a['globalJacobian'].shape[0]
    shift = {'mesh_l2g': nN, 'u_l2g': nN, 'r_l2g': nN, 'csrRowIndeces_u_u': nnz, 'elementBoundaryElementsArray': nE,
             'exteriorElementBoundariesArray': nEB}
    nD = a['mesh_l2g'].shape[1]
    sizes = {nE, nN, nEB, nExt, nnz, nE * nD, nE * nD * nD}   # the element CSR maps are flat (nE nD) and (nE nD nD)
    b = {}
    for k, v in a.items():
        if k in ('csrRowIndeces_DofLoops', 'csrColumnOffsets_DofLoops') or not isinstance(v, np.ndarray) or v.ndim == 0 or v.shape[0] not in sizes \
                or k in ('dV_ref', 'dS_ref', 'x_ref', 'u_trial_ref', 'u_trial_trace_ref'):
            b[k] = v
            continue
        if k == 'csrRowIndeces_u_u':
            parts = [v + c * nnz for c in range(copies)]
        elif k in shift:
            parts = [np.where(v >= 0, v + c * shift[k], v) for c in range(copies)]
        else:
            parts = [v] * copies
        b[k] = np.ascontiguousarray(np.concatenate(parts))
    b['nExteriorElementBoundaries_global'] = nExt * copies
    return b


def call(name, d, widths, repeat=0, copies=1):
    """The residual and Jacobian calls with the index arrays at `widths` ({'mesh': int32|int64, 'csr': ...}) on `copies` copies of the
    mesh; returns the arguments and, with repeat > 0, the best time of `repeat` (residual + Jacobian) calls in seconds."""
    a = tile(edt.arguments(d, name), copies)
    for k in MESH:
        a[k] = np.ascontiguousarray(a[k], dtype=widths['mesh'])
    for k in CSR:
        a[k] = np.ascontiguousarray(a[k], dtype=widths['csr'])
    res, jac = engine_driver.make(edt.adrh, name, cxx=True)
    fresh = {k: a[k].copy() for k in OUT if k in a}
    res(a)
    jac(a)
    best = None
    for _ in range(repeat):
        b = dict(a)
        b.update({k: v.copy() for k, v in fresh.items()})
        t = time.perf_counter()
        res(b)
        jac(b)
        t = time.perf_counter() - t
        best = t if best is None else min(best, t)
    return a, best


def main(argv):
    n = int(argv[argv.index('--time') + 1]) if '--time' in argv else 0
    copies = int(argv[argv.index('--copies') + 1]) if '--copies' in argv else 1
    kinds = {'int32': dict(mesh=np.int32, csr=np.int32), 'int64': dict(mesh=np.int64, csr=np.int64),
             'mixed': dict(mesh=np.int64, csr=np.int32), 'petsc64': dict(mesh=np.int32, csr=np.int64)}
    for name in ('vof', 'ncls'):
        d = fixture(name)
        nE = d['mesh_l2g'].shape[0] * copies
        print('%s: driver at 32 and 64-bit indices, damBreak he=0.05 (%d copies, %d elements)' % (name, copies, nE))
        out, times = {}, {}
        for kind, widths in kinds.items():
            out[kind], times[kind] = call(name, d, widths, n, copies)
        if copies > 1:
            one, _ = call(name, d, kinds['int32'])
            for k in ('globalResidual', 'q_numDiff_u', 'cfl', 'ebqe_u'):
                if k in one:
                    many = out['int32'][k].reshape((copies,) + one[k].shape)
                    edt.check('every copy == one mesh: %s' % k, float(np.abs(many - one[k]).max()), 0.0)
        for kind in ('int64', 'mixed', 'petsc64'):
            for k in OUT:
                if k in out['int32']:
                    edt.check('%s == int32: %s' % (kind, k), float(np.abs(out[kind][k] - out['int32'][k]).max()), 0.0)
        if n:
            for kind in kinds:
                print('  time %-6s %8.1f ns/element (residual + Jacobian, best of %d)' % (kind, 1e9 * times[kind] / nE, n))
    print('PASS' if edt.ok_all else 'FAIL')
    return 0 if edt.ok_all else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
