

#include "MCHamiltonians/HamiltonianBuilder.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCHamiltonians/Electrostatics/PairwiseCoulomb.h"
#include "MCHamiltonians/Electrostatics/PeriodicIntraCoulomb.h"
#include "MCHamiltonians/Electrostatics/PeriodicCrossCoulomb.h"
#include "MCHamiltonians/ForceEstimators/PeriodicBreakupForce.h"
#include "CoreData/AttributeCollection.h"
#include <PlatformChooser.hpp>
#include "Transport/UniformAbortError.h"

#include "MCHamiltonians/Pseudo/PseudoOperatorSetup.h"
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/ForceEstimators/DirectForce.h"
#include "MCHamiltonians/ForceEstimators/RadialBasisForce.h"
#include "MCHamiltonians/ForceEstimators/ZeroVarianceForce.h"
#include "MCHamiltonians/ForceEstimators/ZeroVarianceStress.h"

#include "MCHamiltonians/Electrostatics/MPC.h"

namespace simlib
{
void HamiltonianBuilder::addModelCoulombTerm(xmlNodePtr cur, bool is_physical)
{
  std::string a("e"), section_caption("MPC"), physical_flag("no");
  CoreAttributeSet xml_attributes;
  double min_spacing = 30.0;
  xml_attributes.add(section_caption, "id");
  xml_attributes.add(section_caption, "name");
  xml_attributes.add(min_spacing, "min_spacing");
  xml_attributes.add(physical_flag, "physical_flag");
  xml_attributes.put(cur);
  is_physical = (physical_flag == "yes" || physical_flag == "true");

  run_summary() << std::endl;
  run_summary() << "   MPC Potential" << std::endl;
  run_summary() << "   -------------" << std::endl;
  run_summary() << "    Name: " << section_caption << "   Physical : " << physical_flag << std::endl;
  run_summary() << std::endl;

  if (targetParticle.Density_Fourier.size() == 0)
    throw UniformAbortError("HamiltonianBuilder::addModelCoulombTerm\n"
                                  "************************\n"
                                  "** Error in MPC setup **\n"
                                  "************************\n"
                                  "    The electron density was not setup by the "
                                  "wave function builder.\n");

  auto mpc = std::make_unique<MPC>(targetParticle, min_spacing);
  target_hamiltonian->insertOperator(std::move(mpc), "MPC", is_physical);
}


void HamiltonianBuilder::addPairwiseCoulomb(xmlNodePtr cur)
{
  using Result_t = MCHamiltonian::FullReal;
  std::string targetLabel(targetParticle.displayName());
  std::string sourceLabel(targetParticle.displayName());
  std::string section_caption("ElectronRepulsion"), pbc("yes");
  auto physical_flag = true;
  CoreAttributeSet xml_attributes;
  xml_attributes.add(section_caption, "id");
  xml_attributes.add(section_caption, "name");
  xml_attributes.add(targetLabel, "target");
  xml_attributes.add(sourceLabel, "emitter");
  xml_attributes.add(pbc, "pbc");
  xml_attributes.add(physical_flag, "physical_flag");
  xml_attributes.put(cur);
  const bool usePeriodic = (LatticeKind && pbc == "yes");

  run_summary() << std::endl;
  run_summary() << "   Electrostatic Potential" << std::endl;
  run_summary() << "   -----------------" << std::endl;
  run_summary() << "    Name: " << section_caption << "   Type: " << (sourceLabel == targetLabel ? "AA" : "AB")
                << "   PBC: " << (usePeriodic ? "yes" : "no") << std::endl;
  run_summary() << std::endl;

  ParticleSystem* srcParticleSet = &targetParticle;
  if (sourceLabel != targetParticle.displayName())
  {
    auto pit(particlePool.find(sourceLabel));
    if (pit == particlePool.end())
    {
      run_error_stream() << "Missing emitter ParticleSystem" << sourceLabel << std::endl;
      RUN_ABORT("HamiltonianBuilder::addPairwiseCoulomb");
      return;
    }
    srcParticleSet = pit->second.get();
  }

  if (sourceLabel == targetLabel)
  {
    std::string force_option("no");
    std::string gpu_flag;
    int offload_row_block = 64;
    CoreAttributeSet selfAttribs;
    selfAttribs.add(force_option, "force_option");
    selfAttribs.add(gpu_flag, "gpu", CPUOffloadChooser::valid_options);
    selfAttribs.add(offload_row_block, "offload_row_block");
    selfAttribs.put(cur);
    const bool wantForces = (force_option == "yes") || (force_option == "true");
    if (offload_row_block <= 0)
      throw UniformAbortError("PeriodicIntraCoulomb offload_row_block must be positive.");

    if (!usePeriodic && srcParticleSet->particleCount() == 1)
    {
      run_log() << "  CoulombAA for " << sourceLabel << " is not created.  Number of total_particle_count == 1 and nonPeriodic"
                << std::endl;
      return;
    }
    bool dynamic_domain = (sourceLabel == targetParticle.displayName());
    run_summary() << "    AA ParticleSystem: " << sourceLabel << " dynamic particle set: " << (dynamic_domain ? "true" : "false")
                  << std::endl;

    if (!usePeriodic)
    {
      const auto motion = dynamic_domain ? PairwiseCoulomb::SourceMotion::Mobile : PairwiseCoulomb::SourceMotion::Fixed;
      target_hamiltonian->insertOperator(std::make_unique<PairwiseCoulomb>(*srcParticleSet, motion, wantForces), section_caption, physical_flag);
      return;
    }

    if (gpu_flag.empty())
      gpu_flag = (!(srcParticleSet->getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD) ? ("no") : ("yes"));

    const BackendKind backend  = CPUOffloadChooser::resolvePlatform(gpu_flag);
    const bool offload_enabled = backend == BackendKind::OPENMP_OFFLOAD;
    if (offload_enabled)
      run_summary() << "    Running OmpSupport offload code path (offload_row_block = " << offload_row_block << ")."
                    << std::endl;
    if (offload_enabled && srcParticleSet->getPosStore().getStoreKind() != PositionStoreKind::POSITION_OFFLOAD)
      throw std::runtime_error("Requested OmpSupport offload in PeriodicIntraCoulomb but the particle set has gpu=no.");

    target_hamiltonian->insertOperator(std::make_unique<PeriodicIntraCoulomb>(*srcParticleSet, dynamic_domain, wantForces, backend,
                                                        static_cast<size_t>(offload_row_block)),
                         section_caption, physical_flag);
  }
  else
  {
    if (usePeriodic)
      target_hamiltonian->insertOperator(std::make_unique<PeriodicCrossCoulomb>(*srcParticleSet, targetParticle), section_caption);
    else
      target_hamiltonian->insertOperator(std::make_unique<PairwiseCoulomb>(*srcParticleSet, targetParticle, PairwiseCoulomb::SourceMotion::Mobile), section_caption);
  }
}

void HamiltonianBuilder::addForceTerm(xmlNodePtr cur)
{
  std::string a("nuclei0"), defaultTarget("e"), section_caption("ForceContribution"), pbc("yes"), WaveFuncName = "old_phase";
  CoreAttributeSet xml_attributes;
  std::string mode("bare");
  xml_attributes.add(section_caption, "name");
  xml_attributes.add(a, "emitter");
  xml_attributes.add(defaultTarget, "target");
  xml_attributes.add(pbc, "pbc");
  xml_attributes.add(mode, "mode");
  xml_attributes.add(WaveFuncName, "psi");
  xml_attributes.put(cur);
  run_log() << "HamFac forceBase mode " << mode << std::endl;
  bool usePeriodic = (LatticeKind && pbc == "yes");

  bool dynamic_domain = (a == targetParticle.displayName());

  auto pit(particlePool.find(a));
  if (pit == particlePool.end())
  {
    run_error_stream() << "Missing emitter ParticleSystem" << a << std::endl;
    return;
  }
  ParticleSystem* emitter = pit->second.get();
  pit                 = particlePool.find(defaultTarget);
  if (pit == particlePool.end())
  {
    run_error_stream() << "Missing target ParticleSystem" << defaultTarget << std::endl;
    return;
  }
  ParticleSystem* target = pit->second.get();
  if (mode == "bare")
  {
    std::unique_ptr<DirectForce> bare_force_op = std::make_unique<DirectForce>(*emitter, *target);
    bare_force_op->put(cur);
    target_hamiltonian->insertOperator(std::move(bare_force_op), section_caption, false);
  }
  else if (mode == "cep")
  {
    if (!(usePeriodic == true)) {
      std::unique_ptr<RadialBasisForce> open_bc_force_op = std::make_unique<RadialBasisForce>(*emitter, *target);
      open_bc_force_op->put(cur);
      target_hamiltonian->insertOperator(std::move(open_bc_force_op), section_caption, false);
    } else {
      std::unique_ptr<PeriodicBreakupForce> pbc_force_op = std::make_unique<PeriodicBreakupForce>(*emitter, *target, true);
      pbc_force_op->put(cur);
      target_hamiltonian->insertOperator(std::move(pbc_force_op), section_caption, false);
    }
  }
  else if (mode == "wave_force_op")
  {
    run_log() << "Adding Assaraf-Caffarel total force.\n";
    if (!optional_trial_wf_)
      throw UniformAbortError(
          "Self-heading overlap estimator requires an explicitly associated wavefunction. Please specify the "
          "wavefunction attribute of the Hamiltonian node in the xml input.");
    else
    {
      std::unique_ptr<ZeroVarianceForce> wave_force_op = std::make_unique<ZeroVarianceForce>(*emitter, *target, *optional_trial_wf_, *target_hamiltonian);
      wave_force_op->put(cur);
      target_hamiltonian->insertOperator(std::move(wave_force_op), section_caption, false);
    }
  }
  else if (!(mode == "wave_stress_op")) {
    run_error_stream() << "Failed to recognize Force mode " << mode << std::endl;
  } else {
    run_log() << "Adding Assaraf-Caffarel Stress Estimator.\n";
    if (!optional_trial_wf_)
      throw UniformAbortError(
          "Assaraf-Caffarel stress estimator requires an explicitly associated wavefunction. Please specify the "
          "wavefunction attribute of the Hamiltonian node in the xml input.");
    else
    {
      std::unique_ptr<ZeroVarianceStress> wave_stress_op = std::make_unique<ZeroVarianceStress>(*target, *optional_trial_wf_, *target_hamiltonian);
      wave_stress_op->put(cur);
      target_hamiltonian->insertOperator(std::move(wave_stress_op), section_caption, false);
    }
  }
}

void HamiltonianBuilder::addEffectiveCoreTerm(xmlNodePtr cur)
{
  std::string src("i"), section_caption("CorePotential"), format("xml");
  CoreAttributeSet xml_attrs;
  xml_attrs.add(section_caption, "name");
  xml_attrs.add(src, "emitter");
  xml_attrs.add(format, "format");
  xml_attrs.put(cur);
  if (format == "old")
  {
    RUN_ABORT("pseudopotential OrbValueBlock format is not supported.");
  }
  auto pit(particlePool.find(src));
  if (pit == particlePool.end())
  {
    run_error_stream() << "Missing emitter ParticleSystem" << src << std::endl;
    return;
  }
  ParticleSystem* ion = pit->second.get();

  run_summary() << std::endl;
  run_summary() << "   Pseudo Potential" << std::endl;
  run_summary() << "   ----------------" << std::endl;
  run_summary() << "    Name: " << section_caption << std::endl;
  run_summary() << std::endl;

  PseudoOperatorSetup ecp(*target_hamiltonian, *ion, targetParticle, mpiContext);
  ecp.put(cur);
}

}
