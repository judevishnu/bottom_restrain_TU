#include "BottomYRotationRestraintGPU.cuh"

#include "hoomd/HOOMDMath.h"

namespace bottom_restraint
{

__global__ void zero_force_torque_kernel(
    hoomd::Scalar4* d_force,
    hoomd::Scalar4* d_torque,
    unsigned int N)
    {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N)
        return;

    d_force[idx] = hoomd::make_scalar4(0, 0, 0, 0);
    d_torque[idx] = hoomd::make_scalar4(0, 0, 0, 0);
    }


__global__ void bottom_y_rotation_restraint_kernel(
    hoomd::Scalar4* d_force,
    hoomd::Scalar4* d_torque,
    const hoomd::Scalar4* d_pos,
    const hoomd::Scalar4* d_orientation,
    const unsigned int* d_rtag,
    const unsigned int* d_tags,
    const hoomd::Scalar* d_y0,
    const hoomd::Scalar* d_q0w,
    const hoomd::Scalar* d_q0z,
    unsigned int M,
    hoomd::Scalar k_y,
    hoomd::Scalar k_theta)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= M)
        return;

    const unsigned int tag = d_tags[i];
    const unsigned int idx = d_rtag[tag];

    const hoomd::Scalar4 pos = d_pos[idx];
    const hoomd::Scalar4 q = d_orientation[idx];

    const hoomd::Scalar dy = pos.y - d_y0[i];

    // HOOMD orientation Scalar4 convention:
    // q.x = w, q.y = x, q.z = y, q.w = z
    const hoomd::Scalar qw = q.x;
    const hoomd::Scalar qz = q.w;

    const hoomd::Scalar q0w = d_q0w[i];
    const hoomd::Scalar q0z = d_q0z[i];

    const hoomd::Scalar delta_w = qw * q0w + qz * q0z;
    const hoomd::Scalar delta_z = qz * q0w - qw * q0z;

    const hoomd::Scalar dtheta =
        hoomd::Scalar(2.0) * atan2(delta_z, delta_w);

    const hoomd::Scalar fy = -k_y * dy;
    const hoomd::Scalar tz = -k_theta * dtheta;

    const hoomd::Scalar U =
        hoomd::Scalar(0.5) * k_y * dy * dy
        + hoomd::Scalar(0.5) * k_theta * dtheta * dtheta;

    d_force[idx] = hoomd::make_scalar4(0, fy, 0, U);
    d_torque[idx] = hoomd::make_scalar4(0, 0, tz, 0);
    }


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
    hoomd::Scalar k_theta)
    {
    const unsigned int block_size = 256;

    if (N > 0)
        {
        const unsigned int n_blocks_zero =
            (N + block_size - 1) / block_size;

        zero_force_torque_kernel<<<n_blocks_zero, block_size>>>(
            d_force,
            d_torque,
            N);
        }

    if (M > 0)
        {
        const unsigned int n_blocks_restraint =
            (M + block_size - 1) / block_size;

        bottom_y_rotation_restraint_kernel<<<n_blocks_restraint, block_size>>>(
            d_force,
            d_torque,
            d_pos,
            d_orientation,
            d_rtag,
            d_tags,
            d_y0,
            d_q0w,
            d_q0z,
            M,
            k_y,
            k_theta);
        }
    }

} // namespace bottom_restraint