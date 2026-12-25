
#include "ZeroVarianceStress.h"
#include "CoreData/AttributeCollection.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "CPU/PosArrayOps.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include <mutex>

namespace simlib
{
constexpr std::array<std::pair<int, int>, 6> symmetric_index_pairs = {{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}};

static MCTraits::WorkFloatType gradient_damping_factor(const ParticleSystem::ParticleDerivVec& G,
                                                       const MCTraits::WorkFloatType epsilon)
{
  if (std::abs(epsilon) < 1e-6)
    return 1.0;

  MCTraits::WorkFloatType gradient_dot_self = 0.0;
#if defined(MC_COMPLEX)
  gradient_dot_self = RealDotProd(G, G);
#else
  gradient_dot_self = Dot(G, G);
#endif

  MCTraits::WorkFloatType grad_magnitude   = std::sqrt(gradient_dot_self);
  double gradient_ratio = 1.0 / (epsilon * grad_magnitude);

  MCTraits::WorkFloatType regularizer_value = 0.0;
  if (gradient_ratio >= 1.0)
    regularizer_value = 1.0;
  else
    regularizer_value = 7.0 * std::pow(gradient_ratio, 6.0) - 15.0 * std::pow(gradient_ratio, 4.0) + 9.0 * std::pow(gradient_ratio, 2.0);

  return regularizer_value;
}

ZeroVarianceStress::ZeroVarianceStress(ParticleSystem& target, TrialWF& trial_wavefunction, MCHamiltonian& H)
    : hamiltonian_ref_(H), stress_slot_start_(-1), regularizer_scale_(0.0), regularizer_factor_(1.0)
{
  setLabel("ZeroVarianceStress");

  direct_stress_      = 0.0;
  basis_stress_   = 0.0;
  strain_deriv_ = 0.0;

  trial_wavefunction.getOrCreateTrialWFFastDerivWrapper(target);
}

std::unique_ptr<HamiltonianTerm> ZeroVarianceStress::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  RUN_ABORT("ZeroVarianceStress::makeReplica(ParticleSystem&,TrialWF&) shouldn't be called");
  return nullptr;
}

std::unique_ptr<HamiltonianTerm> ZeroVarianceStress::makeReplica(ParticleSystem& qp,
                                                  TrialWF& trial_wavefunction,
                                                  MCHamiltonian& owner_hamiltonian) const
{
  std::unique_ptr<ZeroVarianceStress> copied_instance = std::make_unique<ZeroVarianceStress>(qp, trial_wavefunction, owner_hamiltonian);
  copied_instance->stress_slot_start_      = stress_slot_start_;
  return copied_instance;
}

bool ZeroVarianceStress::put(xmlNodePtr cur)
{
  CoreAttributeSet attr;
  attr.add(regularizer_scale_, "epsilon");
  attr.put(cur);

  if (regularizer_scale_ < 0)
    throw std::runtime_error("ZeroVarianceStress::put(): epsilon<0 not permitted.");

  return true;
}

bool ZeroVarianceStress::get(std::ostream& os) const
{
  os << "ZeroVarianceStress (fast-derivative pathway only)";
  return true;
}

ZeroVarianceStress::Result_t ZeroVarianceStress::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  direct_stress_      = 0.0;
  basis_stress_   = 0.0;
  strain_deriv_ = 0.0;

  static std::once_flag fallback_reported;
  std::call_once(fallback_reported, [] {
    run_log() << "  ZeroVarianceStress: strain derivatives are evaluated per walker with the host single-walker "
                 "implementation (no multi-walker/offload kernels available)."
              << std::endl;
  });

  TrialWFDerivEvaluator& fast_deriv_adapter_ = psi.getOrCreateTrialWFFastDerivWrapper(P);

  hamiltonian_ref_.evaluateStrainDerivsViaWrapper(P, psi, fast_deriv_adapter_, direct_stress_, strain_deriv_, false);

  basis_stress_ = 0.0;

  regularizer_factor_ = gradient_damping_factor(psi.G, regularizer_scale_);
  return 0.0;
}

void ZeroVarianceStress::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  if (stress_slot_start_ < 0)
    stress_slot_start_ = plist.size();

  for (const auto& [mu, nu] : symmetric_index_pairs)
  {
    const std::string rowIndexText(std::to_string(mu));
    const std::string colIndexText(std::to_string(nu));

    const std::string direct_label("ACStress_hf_" + rowIndexText + "_" + colIndexText);
    const std::string basis_label("ACStress_pulay_" + rowIndexText + "_" + colIndexText);
    const std::string energy_deriv_label1("ACStress_Ewfgrad_" + rowIndexText + "_" + colIndexText);
    const std::string ion_deriv_label2("ACStress_wfgrad_" + rowIndexText + "_" + colIndexText);

    plist.add(direct_label);
    plist.add(basis_label);
    plist.add(energy_deriv_label1);
    plist.add(ion_deriv_label2);
  }
}

void ZeroVarianceStress::writeStressValues(PropertyRecord& plist, int leading_slot) const
{
  int property_cursor = leading_slot;

  for (const auto& [mu, nu] : symmetric_index_pairs)
  {
    WorkFloatType direct_val     = 0.0;
    WorkFloatType basis_val  = 0.0;
    WorkFloatType strain_deriv_val = 0.0;

    if (!(mu == nu)) {
      direct_val     = 0.5 * (direct_stress_(mu, nu) + direct_stress_(nu, mu));
      basis_val  = 0.5 * (basis_stress_(mu, nu) + basis_stress_(nu, mu));
      strain_deriv_val = 0.5 * (strain_deriv_(mu, nu) + strain_deriv_(nu, mu));
    } else {
      direct_val     = direct_stress_(mu, nu);
      basis_val  = basis_stress_(mu, nu);
      strain_deriv_val = strain_deriv_(mu, nu);
    }

    plist[property_cursor++] = direct_val * regularizer_factor_;
    plist[property_cursor++] = basis_val * regularizer_factor_;
    plist[property_cursor++] = hamiltonian_ref_.getCurrentEnergy() * strain_deriv_val * regularizer_factor_;
    plist[property_cursor++] = strain_deriv_val * regularizer_factor_;
  }
}

void ZeroVarianceStress::writeObservableValues(PropertyRecord& plist) { writeStressValues(plist, stress_slot_start_); }

void ZeroVarianceStress::writeParticleValues(PropertyRecord& plist, int offset)
{ writeStressValues(plist, stress_slot_start_ + offset); }

void ZeroVarianceStress::installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& target_hamiltonian) const
{
  std::unique_ptr<HamiltonianTerm> copied_instance = makeReplica(qp, psi, target_hamiltonian);
  if (copied_instance)
    target_hamiltonian.insertOperator(std::move(copied_instance), tally_label_, move_scheme_[OBSERVABLE]);
}

}
