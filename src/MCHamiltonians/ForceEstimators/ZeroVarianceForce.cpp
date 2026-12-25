

#include "ZeroVarianceForce.h"
#include "CoreData/AttributeCollection.h"
#include "CPU/PosArrayOps.h"

namespace simlib
{
namespace
{
MCTraits::WorkFloatType gradient_damping_factor(const ParticleSystem::ParticleDerivVec& G, const MCTraits::WorkFloatType epsilon)
{
  if (std::abs(epsilon) < 1e-6)
    return 1.0;

  MCTraits::WorkFloatType gradient_dot_self = 0.0;
#if defined(MC_COMPLEX)
  gradient_dot_self = RealDotProd(G, G);
#else
  gradient_dot_self = Dot(G, G);
#endif

  MCTraits::WorkFloatType grad_magnitude = std::sqrt(gradient_dot_self);
  MCTraits::WorkFloatType x;

  MCTraits::WorkFloatType regularizer_value = 0.0;
  double gradient_ratio = 1.0 / (epsilon * grad_magnitude);
  if (gradient_ratio >= 1.0)
    regularizer_value = 1.0;
  else
  {
    regularizer_value = 7.0 * std::pow(gradient_ratio, 6.0) - 15.0 * std::pow(gradient_ratio, 4.0) + 9.0 * std::pow(gradient_ratio, 2.0);
  }
  return regularizer_value;
}
} // namespace

ZeroVarianceForce::ZeroVarianceForce(ParticleSystem& emitter, ParticleSystem& target, TrialWF& trial_wavefunction, MCHamiltonian& H)
    : bin_width_(1e-4),
      ion_set_(emitter),
      hamiltonian_ref_(H),
      force_slot_start_(-1),
      useWarp_(false),
      useCachedDerivs_(false),
      warp_transform_(target, emitter),
      regularizer_scale_(0.0),
      regularizer_factor_(1.0)
{
  setLabel("ZeroVarianceForce");

  const std::size_t ionTotal = ion_set_.particleCount();
  direct_force_.resize(ionTotal);
  basis_force_.resize(ionTotal);
  ion_deriv_.resize(ionTotal);
  warp_basis_.resize(ionTotal);
  warp_deriv_.resize(ionTotal);
  trial_wavefunction.getOrCreateTrialWFFastDerivWrapper(target);
};

std::unique_ptr<HamiltonianTerm> ZeroVarianceForce::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  RUN_ABORT("ZeroVarianceForce::makeReplica(ParticleSystem&,TrialWF&) shouldn't be called");
  return nullptr;
}

std::unique_ptr<HamiltonianTerm> ZeroVarianceForce::makeReplica(ParticleSystem& qp, TrialWF& trial_wavefunction, MCHamiltonian& owner_hamiltonian) const
{
  std::unique_ptr<ZeroVarianceForce> copied_instance = std::make_unique<ZeroVarianceForce>(ion_set_, qp, trial_wavefunction, owner_hamiltonian);
  copied_instance->useCachedDerivs_        = useCachedDerivs_;
  copied_instance->useWarp_           = useWarp_;
  copied_instance->force_slot_start_      = force_slot_start_;
  copied_instance->regularizer_scale_            = regularizer_scale_;
  copied_instance->bin_width_                  = bin_width_;
  return copied_instance;
}

bool ZeroVarianceForce::put(xmlNodePtr cur)
{
  std::string ion_ion_term_flag("yes");
  WorkFloatType decay_pow(4);
  CoreAttributeSet attr;
  attr.add(useWarp_, "spacewarp", {false});
  attr.add(decay_pow, "decay_pow");
  attr.add(bin_width_, "delta");
  attr.add(regularizer_scale_, "epsilon");
  attr.add(useCachedDerivs_, "fast_derivatives", {false});
  attr.put(cur);
  if (regularizer_scale_ < 0)
    throw std::runtime_error("ZeroVarianceForce::put(): epsilon<0 not permitted.");
  if (useCachedDerivs_)
    run_log() << "ZeroVarianceForce is using the fast force algorithm\n";
  else
    run_log() << "ZeroVarianceForce is using the default algorithm\n";
  warp_transform_.setWarpExponent(decay_pow);

  if (useWarp_)
    run_log() << "ZeroVarianceForce is using space warp with radial_exponent=" << decay_pow << std::endl;
  else
    run_log() << "ZeroVarianceForce is not using space warp\n";

  return true;
}

bool ZeroVarianceForce::get(std::ostream& os) const { return true; }

void ZeroVarianceForce::installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& owner_hamiltonian) const
{
  std::unique_ptr<HamiltonianTerm> copied_instance = makeReplica(qp, psi, owner_hamiltonian);
  if (copied_instance)
  {
    owner_hamiltonian.insertOperator(std::move(copied_instance), tally_label_, move_scheme_[OBSERVABLE]);
  }
}
ZeroVarianceForce::Result_t ZeroVarianceForce::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  direct_force_    = 0;
  basis_force_ = 0;
  ion_deriv_     = 0;
  warp_basis_    = 0;
  warp_deriv_     = 0;

  if (useCachedDerivs_)
  {
    TrialWFDerivEvaluator& fast_deriv_adapter_ = psi.getOrCreateTrialWFFastDerivWrapper(P);
    hamiltonian_ref_.evaluateIonDerivsViaWrapper(P, ion_set_, psi, fast_deriv_adapter_, direct_force_, ion_deriv_);
  }
  else
    hamiltonian_ref_.accumulateIonForceTerms(P, ion_set_, psi, direct_force_, basis_force_, ion_deriv_);

  if (useWarp_)
  {
    ForceVector per_electron_grad;
    per_electron_grad.resize(P.particleCount());
    per_electron_grad = 0;

    hamiltonian_ref_.evaluateElectronGradient(psi, P, per_electron_grad, bin_width_);
    warp_transform_.computeWeightedForce(P, ion_set_, per_electron_grad, P.G, warp_basis_, warp_deriv_);
  }


  regularizer_factor_ = gradient_damping_factor(psi.G, regularizer_scale_);

  return 0.0;
};

void ZeroVarianceForce::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  if (force_slot_start_ < 0)
    force_slot_start_ = plist.size();
  for (int iat = 0; iat < ion_set_.particleCount(); iat++)
  {
    const std::string ionIndexText(std::to_string(iat));

    for (int x = 0; x < CORE_DIM; x++)
    {
      const std::string dimIndexText(std::to_string(x));

      const std::string direct_label("ACForce_hf_" + ionIndexText + "_" + dimIndexText);
      const std::string basis_label("ACForce_pulay_" + ionIndexText + "_" + dimIndexText);
      const std::string energy_deriv_label1("ACForce_Ewfgrad_" + ionIndexText + "_" + dimIndexText);
      const std::string ion_deriv_label2("ACForce_wfgrad_" + ionIndexText + "_" + dimIndexText);

      plist.add(direct_label);
      plist.add(basis_label);
      plist.add(energy_deriv_label1);
      plist.add(ion_deriv_label2);
    }
  }
};

void ZeroVarianceForce::writeObservableValues(PropertyRecord& plist)
{

  int property_cursor = force_slot_start_;
  for (int iat = 0; iat < ion_set_.particleCount(); iat++)
  {
    for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
    {
      plist[property_cursor++] = -direct_force_[iat][ion_axis] * regularizer_factor_;
      plist[property_cursor++] = -(basis_force_[iat][ion_axis] + warp_basis_[iat][ion_axis]) * regularizer_factor_;
      plist[property_cursor++] = -hamiltonian_ref_.getCurrentEnergy() * (ion_deriv_[iat][ion_axis] + warp_deriv_[iat][ion_axis]) * regularizer_factor_;
      plist[property_cursor++] = -(ion_deriv_[iat][ion_axis] + warp_deriv_[iat][ion_axis]) * regularizer_factor_;
    }
  }
};
void ZeroVarianceForce::writeParticleValues(PropertyRecord& plist, int offset)
{
  int property_cursor = force_slot_start_ + offset;
  for (int iat = 0; iat < ion_set_.particleCount(); iat++)
  {
    for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
    {
      plist[property_cursor++] = -direct_force_[iat][ion_axis] * regularizer_factor_;
      plist[property_cursor++] = -(basis_force_[iat][ion_axis] + warp_basis_[iat][ion_axis]) * regularizer_factor_;
      plist[property_cursor++] = -hamiltonian_ref_.getCurrentEnergy() * (ion_deriv_[iat][ion_axis] + warp_deriv_[iat][ion_axis]) * regularizer_factor_;
      plist[property_cursor++] = -(ion_deriv_[iat][ion_axis] + warp_deriv_[iat][ion_axis]) * regularizer_factor_;
    }
  }
};
}
