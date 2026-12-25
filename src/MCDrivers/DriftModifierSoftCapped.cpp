
#include <sstream>
#include "DriftModifierSoftCapped.h"
#include "CoreData/XmlParamTable.h"
#include "type_traits/CoerceToReal.h"

namespace simlib
{
void DriftModifierSoftCapped::computeDrift(WorkFloatType tau, const SpatialDeriv& qf, PointVec& log_grad) const
{
  coerceToReal(qf, log_grad);
  WorkFloatType vsq = dot(log_grad, log_grad);
  WorkFloatType sc  = vsq < std::numeric_limits<WorkFloatType>::epsilon()
      ? tau
      : ((-1.0 + std::sqrt(1.0 + 2.0 * a_ * tau * vsq)) / (a_ * vsq));
  log_grad *= sc;
}

void DriftModifierSoftCapped::computeDrift(WorkFloatType tau, const ComplexNum& qf, ParticleSystem::ScalarReal& log_grad) const
{
  coerceToReal(qf, log_grad);
  WorkFloatType vsq = log_grad * log_grad;
  WorkFloatType sc  = vsq < std::numeric_limits<WorkFloatType>::epsilon()
      ? tau
      : ((-1.0 + std::sqrt(1.0 + 2.0 * a_ * tau * vsq)) / (a_ * vsq));
  log_grad *= sc;
}

void DriftModifierSoftCapped::computeDrifts(WorkFloatType tau, const std::vector<SpatialDeriv>& qf, std::vector<PointVec>& log_grad) const
{
  for (int i = 0; i < qf.size(); ++i)
    computeDrift(tau, qf[i], log_grad[i]);
}

void DriftModifierSoftCapped::computeDrifts(WorkFloatType tau,
                                 const std::vector<ComplexNum>& qf,
                                 std::vector<ParticleSystem::ScalarReal>& log_grad) const
{
  for (int i = 0; i < qf.size(); ++i)
    computeDrift(tau, qf[i], log_grad[i]);
}

bool DriftModifierSoftCapped::loadXmlParams(xmlNodePtr cur)
{
  XmlParamTable m_input_set;
  m_input_set.add(a_, "drift_UNR_a");
  m_input_set.put(cur);
  run_log() << "  Set drift_adjuster UNR parameter a = " << a_ << std::endl;
  return true;
}

}
