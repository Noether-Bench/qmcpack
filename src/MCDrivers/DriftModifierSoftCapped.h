

#ifndef SIMLIB_DRIFTMODIFIER_SOFTCAPPED_H
#define SIMLIB_DRIFTMODIFIER_SOFTCAPPED_H


#include "MCDrivers/DriftAdjusterBase.h"

namespace simlib
{
class DriftModifierSoftCapped : public DriftAdjusterBase
{
public:
  using WorkFloatType = MCTraits::WorkFloatType;
  using PointVec  = MCTraits::PointVec;

  void computeDrifts(WorkFloatType tau, const std::vector<SpatialDeriv>& qf, std::vector<PointVec>& log_grad) const final;

  void computeDrift(WorkFloatType tau, const SpatialDeriv& qf, PointVec& log_grad) const final;

  void computeDrifts(WorkFloatType tau,
                 const std::vector<ComplexNum>& qf,
                 std::vector<ParticleSystem::ScalarReal>& log_grad) const final;

  void computeDrift(WorkFloatType tau, const ComplexNum& qf, ParticleSystem::ScalarReal& log_grad) const final;

  bool loadXmlParams(xmlNodePtr cur) final;

  DriftModifierSoftCapped(WorkFloatType a = 1.0) : a_(a) {}

private:
  WorkFloatType a_;
};

}

#endif
