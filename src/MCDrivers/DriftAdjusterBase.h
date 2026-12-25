

#ifndef SIMLIB_DRIFTADJUSTER_BASE_H
#define SIMLIB_DRIFTADJUSTER_BASE_H


#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCWaveFunctions/TrialWFGradients.hpp"
#include "TimeStepScales.hpp"

namespace simlib
{
class DriftAdjusterBase
{
public:
  using WorkFloatType    = MCTraits::WorkFloatType;
  using PointVec     = MCTraits::PointVec;
  using SpatialDeriv    = MCTraits::SpatialDeriv;
  using ComplexNum = MCTraits::ComplexNum;

  virtual void computeDrift(WorkFloatType tau, const SpatialDeriv& qf, PointVec& log_grad) const = 0;

  virtual void computeDrift(WorkFloatType tau, const ComplexNum& qf, ParticleSystem::ScalarReal& log_grad) const = 0;

  virtual void computeDrifts(WorkFloatType tau, const std::vector<SpatialDeriv>& qf, std::vector<PointVec>& log_grad) const = 0;

  virtual void computeDrifts(WorkFloatType tau,
                         const std::vector<ComplexNum>& qf,
                         std::vector<ParticleSystem::ScalarReal>& log_grad) const = 0;

  template<OffsetKind CT>
  void computeDrifts(const TimeStepScales<WorkFloatType, CT>& tau_params, const TrialWFGradients<CT>& qf, MoveOffsets<CT>& drift_vectors) const;

  virtual bool loadXmlParams(xmlNodePtr cur) { return true; }

  virtual ~DriftAdjusterBase() {}

protected:
  std::string HandlerName;
};

template<OffsetKind CT>
void DriftAdjusterBase::computeDrifts(const TimeStepScales<WorkFloatType, CT>& tau_params, const TrialWFGradients<CT>& qf, MoveOffsets<CT>& drift_vectors) const
{
  computeDrifts(tau_params.timestep_over_mass, qf.position_gradient_list, drift_vectors.position_keys);
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    computeDrifts(tau_params.spin_timestep_over_mass, qf.spin_gradient_list, drift_vectors.spin_moves);
}

}

#endif
