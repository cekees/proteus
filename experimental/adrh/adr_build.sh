#!/bin/sh
# Build the ADR-family engine module adrh_adr next to this script (adr_module.cpp, adr_engine.h; not part of the proteus build).
# usage: sh adr_build.sh   (with a python that has pybind11 and numpy: PYTHON=... to choose it)
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
EXT=$($PY -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
${CXX:-c++} -O3 -std=c++17 -ffp-contract=off -shared -fPIC $([ "$(uname)" = Darwin ] && echo -undefined dynamic_lookup) \
  $($PY -m pybind11 --includes) adr_module.cpp -o adrh_adr$EXT
