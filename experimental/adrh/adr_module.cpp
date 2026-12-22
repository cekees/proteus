// The pybind module of the ADR family on the engine (adr_engine.h): `adrh_adr`, built by adr_build.sh (a CMake line for it is asked of
// the driver's owner; until then the tests skip without it). engine_adr.py is the user.
//
//   richards(d, jacobian)   one call of proteus's Richards kernel (calculateResidual / calculateJacobian), d its arguments
//   adr(d, jacobian)        one call of proteus's ADR kernel, the plain path (no embedded or immersed boundary)
//   info()                  what the module answers
#include "adr_engine.h"

namespace py = pybind11;

namespace
{
int dimension(const py::object &d)
{
  py::array l2g = py::reinterpret_borrow<py::array>(d[py::str("mesh_l2g")]);
  return (int)l2g.shape(1) - 1;
}
} // namespace

PYBIND11_MODULE(adrh_adr, m)
{
  m.def("richards", [](py::object d, bool jacobian) {
    const int nS = dimension(d);
    if (nS == 1) adrh::fam4::richardsCall<adrh::P1Simplex<1>>(d, jacobian);
    else if (nS == 2) adrh::fam4::richardsCall<adrh::P1Simplex<2>>(d, jacobian);
    else if (nS == 3) adrh::fam4::richardsCall<adrh::P1Simplex<3>>(d, jacobian);
    else throw std::invalid_argument("richards: P1 simplices in 1 to 3 dimensions");
  }, py::arg("d"), py::arg("jacobian"));
  m.def("adr", [](py::object d, bool jacobian) {
    const int nS = dimension(d);
    if (nS == 1) adrh::fam4::adrCall<adrh::P1Simplex<1>>(d, jacobian);
    else if (nS == 2) adrh::fam4::adrCall<adrh::P1Simplex<2>>(d, jacobian);
    else if (nS == 3) adrh::fam4::adrCall<adrh::P1Simplex<3>>(d, jacobian);
    else throw std::invalid_argument("adr: P1 simplices in 1 to 3 dimensions");
  }, py::arg("d"), py::arg("jacobian"));
  m.def("info", []() {
    py::dict r;
    r["models"] = py::make_tuple("richards", "adr");
    return r;
  });
}
