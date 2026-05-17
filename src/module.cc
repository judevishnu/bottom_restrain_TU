#include "BottomYRotationRestraint.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace bottom_restraint
{

namespace detail
{

void export_BottomYRotationRestraint(py::module& m)
    {
    py::class_<
        BottomYRotationRestraint,
        hoomd::ForceCompute,
        std::shared_ptr<BottomYRotationRestraint>>(m, "BottomYRotationRestraint")
        .def(py::init<
             std::shared_ptr<hoomd::SystemDefinition>,
             const std::vector<unsigned int>&,
             hoomd::Scalar,
             hoomd::Scalar>())
        .def("setParams", &BottomYRotationRestraint::setParams);
    }

} // namespace detail

} // namespace bottom_restraint

PYBIND11_MODULE(_bottom_restraint, m)
    {
    bottom_restraint::detail::export_BottomYRotationRestraint(m);
    }