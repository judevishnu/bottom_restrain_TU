#pragma once

#include "hoomd/HOOMDMath.h"

namespace bottom_restraint
{

void gpu_compute_bottom_y_rotation_restraint(
    hoomd::Scalar4* d_force,
    hoomd::Scalar4* d_torque,
    const hoomd::Scalar4* d_pos,
    const hoomd::Scalar4* d_orientation,
    const unsigned int* d_rtag,
    const unsigned int* d_tags,
    const hoomd::Scalar* d_y0,
    const hoomd::Scalar* d_q0w,
    const hoomd::Scalar* d_q0z,
    unsigned int N,
    unsigned int M,
    hoomd::Scalar k_y,
    hoomd::Scalar k_theta);

} // namespace bottom_restraint