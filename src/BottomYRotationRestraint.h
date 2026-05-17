#pragma once

#include "hoomd/ForceCompute.h"
#include "hoomd/GPUArray.h"
#include "hoomd/HOOMDMath.h"

#include <memory>
#include <vector>

namespace bottom_restraint
{

class BottomYRotationRestraint : public hoomd::ForceCompute
    {
    public:
    BottomYRotationRestraint(
        std::shared_ptr<hoomd::SystemDefinition> sysdef,
        const std::vector<unsigned int>& bottom_tags,
        hoomd::Scalar k_y,
        hoomd::Scalar k_theta);

    virtual ~BottomYRotationRestraint() {}

    void setParams(hoomd::Scalar k_y, hoomd::Scalar k_theta)
        {
        m_k_y = k_y;
        m_k_theta = k_theta;
        }

    protected:
    virtual void computeForces(uint64_t timestep) override;

    void initializeReference(const std::vector<unsigned int>& bottom_tags);

    hoomd::Scalar m_k_y;
    hoomd::Scalar m_k_theta;

    bool m_initialized;

    unsigned int m_num_restrained;

    std::unique_ptr<hoomd::GPUArray<unsigned int>> m_tags;
    std::unique_ptr<hoomd::GPUArray<hoomd::Scalar>> m_y0;
    std::unique_ptr<hoomd::GPUArray<hoomd::Scalar>> m_q0w;
    std::unique_ptr<hoomd::GPUArray<hoomd::Scalar>> m_q0z;
    };

} // namespace bottom_restraint