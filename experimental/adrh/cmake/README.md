# Building and packaging the ADRH kernel library

`package.cmake` adds install rules and an exported CMake package (`find_package(adrh)` gives `adrh::headers`, with `Kokkos::kokkos`
when the library was built with Kokkos) to `experimental/adrh/CMakeLists.txt`. It is a separate file so that `CMakeLists.txt` stays
the one description of the targets. Until `include(cmake/package.cmake)` is added to it, pass
`-DCMAKE_PROJECT_adrh_INCLUDE=<this directory>/package.cmake`.

Everything that builds the library calls the same two things, which is what the three build paths have in common:

| path | how | switch |
|---|---|---|
| `setup.py` | `python setup.py build_adrh` alone, or `PROTEUS_ADRH=1 pip install .` / `build_ext` (modules land in `proteus/adrh/`) | `PROTEUS_ADRH=1`, `ADRH_KOKKOS_PREFIX`, `ADRH_JOBS`, `ADRH_CMAKE_ARGS` |
| PETSc BuildSystem | `config/BuildSystem/config/packages/proteus.py` sets `PROTEUS_ADRH=1 ADRH_KOKKOS_PREFIX=<prefix>` for its `pip install .` when `--download-kokkos` is given (`petsc-proteus-adrh.patch`) | `--download-kokkos` |
| command line / CMake | `python cmake/build_kernels.py --prefix P [--kokkos K] [--test]`, or `cmake -S experimental/adrh -B build -DCMAKE_PROJECT_adrh_INCLUDE=...` | |

Kokkos is found through `ADRH_KOKKOS_PREFIX`, `CMAKE_PREFIX_PATH` or `$CONDA_PREFIX`. `kokkos` from conda-forge is a CUDA build on a machine
with a driver unless the solver is kept off the CUDA builds: `CONDA_OVERRIDE_CUDA=""` (an empty value hides the driver). Do not pin the CPU build
string in proteus's own environment: `kokkos=5.3.0=h36046c1_0` needs `libhwloc` 2.15 and PETSc 3.26 pins 2.13, so it does not solve there;
`CONDA_OVERRIDE_CUDA="" conda install --freeze-installed cmake ninja "kokkos >=5.2"` gives the CPU `kokkos 5.2.2 ha4dbd99_0` (2026-12-22).

In proteus's build: `PROTEUS_ADRH=1 pip install dist/py-proteus-*.tar.gz` (default build isolation) runs `build_adrh` after the extensions and
installs `proteus/adrh/{__init__.py, adrh_proto, adrh_gen, adrh_kokkos}`. The tests that use the engine (`test/test_engine_switch.py`) find the
installed modules and the glue modules of the checkout through `PROTEUS_ENGINE_PATH=<site-packages>/proteus/adrh:<checkout>/experimental/adrh`.

Cache variables of `package.cmake`: `ADRH_INSTALL_PYTHONDIR`, `ADRH_STAGE_DIR` (write the modules outside the source tree),
`ADRH_INSTALL_HEADERS`.

The library is self-contained: every quoted include of `experimental/adrh/*.{h,cpp}` names a file of that directory. `mcorr.h`'s moment fit
uses proteus's `equivalent_polynomials` headers; they are vendored as byte-for-byte copies (`experimental/adrh/equivalent_polynomials.h`,
`_coefficients.h`, `_coefficients_quad.h`, `_utils.h`), not moved, because proteus's own kernels (MCorr, RDLS, RANS2P, RANS3PF, the IFEM and
cut-cell code) include them and proteus is the oracle the engine is checked against. `python cmake/check_sources.py` (run by `adrh.yml`) fails
when a copy differs from proteus's or when a source includes a file outside the directory; `--sync` refreshes the copies. When the last
legacy kernel that includes them is deleted (Phase 4), the copies here become the only ones.
