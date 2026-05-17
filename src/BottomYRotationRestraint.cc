#include "BottomYRotationRestraint.h"

#ifdef ENABLE_HIP
#include "BottomYRotationRestraintGPU.cuh"
#endif

#include <iostream>

namespace bottom_restraint
{

BottomYRotationRestraint::BottomYRotationRestraint(
    std::shared_ptr<hoomd::SystemDefinition> sysdef,
    const std::vector<unsigned int>& bottom_tags,
    hoomd::Scalar k_y,
    hoomd::Scalar k_theta)
    : hoomd::ForceCompute(sysdef),
      m_k_y(k_y),
      m_k_theta(k_theta),
      m_initialized(false),
      m_num_restrained(0)
    {
    initializeReference(bottom_tags);
    }


void BottomYRotationRestraint::initializeReference(
    const std::vector<unsigned int>& bottom_tags)
    {
    m_num_restrained = static_cast<unsigned int>(bottom_tags.size());

    m_tags = std::make_unique<hoomd::GPUArray<unsigned int>>(
        m_num_restrained,
        m_exec_conf);

    m_y0 = std::make_unique<hoomd::GPUArray<hoomd::Scalar>>(
        m_num_restrained,
        m_exec_conf);

    m_q0w = std::make_unique<hoomd::GPUArray<hoomd::Scalar>>(
        m_num_restrained,
        m_exec_conf);

    m_q0z = std::make_unique<hoomd::GPUArray<hoomd::Scalar>>(
        m_num_restrained,
        m_exec_conf);

    if (m_num_restrained == 0)
        {
        m_exec_conf->msg->warning()
            << "BottomYRotationRestraint received 0 bottom tags."
            << std::endl;

        m_initialized = true;
        return;
        }

    {
    hoomd::ArrayHandle<hoomd::Scalar4> h_pos(
        m_pdata->getPositions(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<hoomd::Scalar4> h_orientation(
        m_pdata->getOrientationArray(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<unsigned int> h_rtag(
        m_pdata->getRTags(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<unsigned int> h_tags(
        *m_tags,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    hoomd::ArrayHandle<hoomd::Scalar> h_y0(
        *m_y0,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    hoomd::ArrayHandle<hoomd::Scalar> h_q0w(
        *m_q0w,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    hoomd::ArrayHandle<hoomd::Scalar> h_q0z(
        *m_q0z,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    for (unsigned int i = 0; i < m_num_restrained; i++)
        {
        const unsigned int tag = bottom_tags[i];
        const unsigned int idx = h_rtag.data[tag];

        const hoomd::Scalar4 pos = h_pos.data[idx];
        const hoomd::Scalar4 q = h_orientation.data[idx];

        h_tags.data[i] = tag;
        h_y0.data[i] = pos.y;

        // HOOMD orientation Scalar4 convention:
        // q.x = w, q.y = x, q.z = y, q.w = z
        h_q0w.data[i] = q.x;
        h_q0z.data[i] = q.w;
        }
    }

    m_initialized = true;

    m_exec_conf->msg->notice(2)
        << "BottomYRotationRestraint initialized for "
        << m_num_restrained
        << " bottom-tag particles."
        << std::endl;
    }


void BottomYRotationRestraint::computeForces(uint64_t timestep)
    {
    const unsigned int N = m_pdata->getN();

#ifdef ENABLE_HIP
    if (m_exec_conf->isCUDAEnabled())
        {
        hoomd::ArrayHandle<hoomd::Scalar4> d_force(
            m_force,
            hoomd::access_location::device,
            hoomd::access_mode::overwrite);

        hoomd::ArrayHandle<hoomd::Scalar4> d_torque(
            m_torque,
            hoomd::access_location::device,
            hoomd::access_mode::overwrite);

        hoomd::ArrayHandle<hoomd::Scalar4> d_pos(
            m_pdata->getPositions(),
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<hoomd::Scalar4> d_orientation(
            m_pdata->getOrientationArray(),
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<unsigned int> d_rtag(
            m_pdata->getRTags(),
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<unsigned int> d_tags(
            *m_tags,
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<hoomd::Scalar> d_y0(
            *m_y0,
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<hoomd::Scalar> d_q0w(
            *m_q0w,
            hoomd::access_location::device,
            hoomd::access_mode::read);

        hoomd::ArrayHandle<hoomd::Scalar> d_q0z(
            *m_q0z,
            hoomd::access_location::device,
            hoomd::access_mode::read);

        gpu_compute_bottom_y_rotation_restraint(
            d_force.data,
            d_torque.data,
            d_pos.data,
            d_orientation.data,
            d_rtag.data,
            d_tags.data,
            d_y0.data,
            d_q0w.data,
            d_q0z.data,
            N,
            m_num_restrained,
            m_k_y,
            m_k_theta);

        return;
        }
#endif

    // CPU fallback.
    {
    hoomd::ArrayHandle<hoomd::Scalar4> h_force(
        m_force,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    hoomd::ArrayHandle<hoomd::Scalar4> h_torque(
        m_torque,
        hoomd::access_location::host,
        hoomd::access_mode::overwrite);

    hoomd::ArrayHandle<hoomd::Scalar4> h_pos(
        m_pdata->getPositions(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<hoomd::Scalar4> h_orientation(
        m_pdata->getOrientationArray(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<unsigned int> h_rtag(
        m_pdata->getRTags(),
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<unsigned int> h_tags(
        *m_tags,
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<hoomd::Scalar> h_y0(
        *m_y0,
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<hoomd::Scalar> h_q0w(
        *m_q0w,
        hoomd::access_location::host,
        hoomd::access_mode::read);

    hoomd::ArrayHandle<hoomd::Scalar> h_q0z(
        *m_q0z,
        hoomd::access_location::host,
        hoomd::access_mode::read);

    for (unsigned int idx = 0; idx < N; idx++)
        {
        h_force.data[idx] = hoomd::make_scalar4(0, 0, 0, 0);
        h_torque.data[idx] = hoomd::make_scalar4(0, 0, 0, 0);
        }

    for (unsigned int i = 0; i < m_num_restrained; i++)
        {
        const unsigned int tag = h_tags.data[i];
        const unsigned int idx = h_rtag.data[tag];

        const hoomd::Scalar4 pos = h_pos.data[idx];
        const hoomd::Scalar4 q = h_orientation.data[idx];

        const hoomd::Scalar dy = pos.y - h_y0.data[i];

        const hoomd::Scalar qw = q.x;
        const hoomd::Scalar qz = q.w;

        const hoomd::Scalar q0w = h_q0w.data[i];
        const hoomd::Scalar q0z = h_q0z.data[i];

        const hoomd::Scalar delta_w = qw * q0w + qz * q0z;
        const hoomd::Scalar delta_z = qz * q0w - qw * q0z;

        const hoomd::Scalar dtheta =
            hoomd::Scalar(2.0) * atan2(delta_z, delta_w);

        const hoomd::Scalar fy = -m_k_y * dy;
        const hoomd::Scalar tz = -m_k_theta * dtheta;

        const hoomd::Scalar U =
            hoomd::Scalar(0.5) * m_k_y * dy * dy
            + hoomd::Scalar(0.5) * m_k_theta * dtheta * dtheta;

        h_force.data[idx] = hoomd::make_scalar4(0, fy, 0, U);
        h_torque.data[idx] = hoomd::make_scalar4(0, 0, tz, 0);
        }
    }
    }

} // namespace bottom_restraint