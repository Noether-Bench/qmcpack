

#include "HamiltonianBuilder.h"
#include "Transport/UniformAbortError.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCHamiltonians/KineticEnergyOperator.h"
#include "MCHamiltonians/FluxInvariant.h"
#include "MCHamiltonians/Diagnostics/GroupKineticTally.h"
#include "MCHamiltonians/Diagnostics/SiteDisplacementEstimator.h"
#include "MCHamiltonians/ForceEstimators/VirialPressure.h"
#include "MCHamiltonians/Diagnostics/PairDistEstimator.h"
#include "MCHamiltonians/Diagnostics/DensityHistogram.h"
#include "MCHamiltonians/Diagnostics/StructEstimator.h"
#include "MCHamiltonians/QuadraticTrapPotential.h"
#include "MCHamiltonians/TabulatedPotential.h"
#include "MCHamiltonians/Diagnostics/FourierDensityCorr.h"
#include "MCHamiltonians/Diagnostics/SpinGridMeasure.h"
#include "MCHamiltonians/KineticTailCorrection.h"
#include "MCHamiltonians/Diagnostics/StructAllEstimator.h"
#include "MCHamiltonians/StructPot.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
HamiltonianBuilder::HamiltonianBuilder(const std::string& hamiltonianTag,
                                       ParticleSystem& qp,
                                       const ParticleSetDict& particle_set,
                                       NullableRef<TrialWF>&& optional_wave_function,
                                       MpiContext& c)
    : MpiContextHolder(c),
      target_hamiltonian(std::make_unique<MCHamiltonian>(hamiltonianTag)),
      targetParticle(qp),
      particlePool(particle_set),
      optional_trial_wf_(optional_wave_function)
{
  LatticeKind = targetParticle.cellLattice().periodicity_kind;
  targetParticle.mark_quantum();
}

bool HamiltonianBuilder::assemble(xmlNodePtr cur)
{
  if (cur == NULL)
    return false;

  run_summary() << std::endl;
  run_summary() << " Hamiltonian and observables" << std::endl;
  run_summary() << " ---------------------------" << std::endl;
  run_summary() << "  Name: " << target_hamiltonian->displayName() << std::endl;
  run_summary() << std::endl;

  std::string defaultKinetic("yes");
  CoreAttributeSet xml_attributes;
  xml_attributes.add(defaultKinetic, "default");
  xml_attributes.put(cur);
  if (defaultKinetic != "no")
    target_hamiltonian->insertOperator(std::make_unique<KineticEnergyOperator>(targetParticle), "Kinetic");

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "pair_energy" && readAttrString(xml_element_node, "type") == "core_potential")
      addEffectiveCoreTerm(xml_element_node);
  });

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    std::string unsetType = "0";
    std::string wildcardName = "any";
    std::string operatorKind(unsetType);
    std::string operatorLabel(wildcardName);
    CoreAttributeSet attrib;
    attrib.add(operatorKind, "type");
    attrib.add(operatorLabel, "name");
    attrib.put(xml_element_node);

    auto installOperator = [&](auto op, const std::string& label, bool is_physical) {
      op->put(xml_element_node);
      target_hamiltonian->insertOperator(std::move(op), label, is_physical);
    };

    int terms_before_build = target_hamiltonian->element_total();
    if (cname == "pair_energy")
    {
      if (operatorKind == "electrostatic")
        addPairwiseCoulomb(xml_element_node);
      else if (operatorKind == "skpot")
      {
        installOperator(std::make_unique<StructPot>(targetParticle), "StructPot", true);
      }
      else if (operatorKind == "MPC" || operatorKind == "mpc")
        addModelCoulombTerm(xml_element_node);
    }
    else if (cname == "constant")
    {
      if (operatorKind == "electrostatic")
        addPairwiseCoulomb(xml_element_node);
    }
    else if (cname == "extpot")
    {
      if (operatorKind == "harmonic_ext" || operatorKind == "HarmonicExt")
      {
        installOperator(std::make_unique<QuadraticTrapPotential>(targetParticle), "HarmonicExt", true);
      }
      if (operatorKind == "bin_counts")
      {
        installOperator(std::make_unique<TabulatedPotential>(targetParticle), "Grid", true);
      }
    }
    else if (cname == "built_est")
    {
      if (operatorKind == "particle_flow")
        target_hamiltonian->insertOperator(std::make_unique<FluxInvariant>(), operatorLabel, false);
      else if (operatorKind == "specieskinetic")
      {
        installOperator(std::make_unique<GroupKineticTally>(targetParticle), operatorLabel, false);
      }
      else if (operatorKind == "latticedeviation")
      {
        std::string sourceLabel(targetParticle.displayName());
        std::string targetLabel(targetParticle.displayName());
        std::string target_label, source_label;
        CoreAttributeSet node_attributes;
        node_attributes.add(sourceLabel, "emitter");
        node_attributes.add(sourceLabel, "source_spec");
        node_attributes.add(targetLabel, "target");
        node_attributes.add(target_label, "target_group_name");
        node_attributes.add(source_label, "source_group_name");
        node_attributes.put(xml_element_node);

        auto pit(particlePool.find(targetLabel));
        if (pit == particlePool.end())
        {
          RUN_ABORT("Unknown target \"" + targetLabel + "\" for LatticeDeviation.");
        }

        auto sourceIt(particlePool.find(sourceLabel));
        if (sourceIt == particlePool.end())
        {
          RUN_ABORT("Unknown emitter \"" + sourceLabel + "\" for LatticeDeviation.");
        }

        installOperator(std::make_unique<SiteDisplacementEstimator>(*pit->second, *sourceIt->second, target_label,
                                                                    source_label),
                        operatorLabel, false);
      }
      else if (operatorKind == "Force")
        addForceTerm(xml_element_node);
      else if (operatorKind == "pair_corr")
      {
        std::string sourceLabel(targetParticle.displayName());
        CoreAttributeSet node_attributes;
        node_attributes.add(sourceLabel, "emitter");
        node_attributes.add(sourceLabel, "source_spec");
        node_attributes.put(xml_element_node);

        installOperator(std::make_unique<PairDistEstimator>(targetParticle, sourceLabel), operatorLabel, false);
      }
      else if (operatorKind == "charge_density")
      {
        installOperator(std::make_unique<DensityHistogram>(targetParticle), operatorLabel, false);
      }
      else if (operatorKind == "spingridmeasure")
      {
        run_log() << "  Adding SpinGridMeasure" << std::endl;
        installOperator(std::make_unique<SpinGridMeasure>(targetParticle), operatorLabel, false);
      }
      else if (operatorKind == "structurefactor")
      {
        run_log() << "  Adding FourierDensityCorr" << std::endl;
        installOperator(std::make_unique<FourierDensityCorr>(targetParticle), operatorLabel, false);
      }
      else if (operatorKind == "sk")
      {
        if (LatticeKind)
        {
          installOperator(std::make_unique<StructEstimator>(targetParticle), operatorLabel, false);
          run_log() << "Adding S(k) estimator" << std::endl;
        }
      }
      else if (operatorKind == "kin_correction")
      {
        std::string CorrectionSpecies = "e";
        CoreAttributeSet xml_attributes;
        xml_attributes.add(CorrectionSpecies, "emitter");
        xml_attributes.put(xml_element_node);
        auto pit(particlePool.find(CorrectionSpecies));
        if (pit == particlePool.end())
        {
          RUN_ABORT("Unknown emitter \"" + CorrectionSpecies + "\" for Chiesa correction.");
        }
        ParticleSystem& emitter = *pit->second;
        if (!optional_trial_wf_)
          throw UniformAbortError(
              "Chiesa correction estimator requires an explicitly associated wavefunction. Please specify the "
              "wavefunction attribute of the Hamiltonian node in the xml input.");
        std::unique_ptr<KineticTailCorrection> kin_correction = std::make_unique<KineticTailCorrection>(emitter, *optional_trial_wf_);
        target_hamiltonian->insertOperator(std::move(kin_correction), "KineticCorr", false);
      }
      else if (operatorKind == "skall")
      {
        std::string CorrectionSpecies = "";
        CoreAttributeSet attrib;
        attrib.add(CorrectionSpecies, "emitter");
        attrib.put(xml_element_node);

        auto pit(particlePool.find(CorrectionSpecies));
        if (pit == particlePool.end())
        {
          RUN_ABORT("Unknown emitter \"" + CorrectionSpecies + "\" for SkAll.");
        }

        if (LatticeKind)
        {
          installOperator(std::make_unique<StructAllEstimator>(*pit->second, targetParticle), operatorLabel, false);
          run_log() << "Adding S(k) ALL estimator" << std::endl;
        }
      }

      else if (operatorKind == "VirialPressure")
      {
        std::string pressureKind("electrostatic");
        CoreAttributeSet node_attributes;
        node_attributes.add(pressureKind, "potential");
        node_attributes.put(xml_element_node);

        if (pressureKind == "electrostatic")
        {
          installOperator(std::make_unique<VirialPressure>(), "VirialPressure", false);
        }
      }
    }

    if (target_hamiltonian->element_total() <= terms_before_build)
      return;
    if (operatorLabel == wildcardName)
    {
      operatorLabel = operatorKind;
      run_log() << "Provide name for Hamiltonian node for type " << operatorKind << std::endl;
    }
    target_hamiltonian->recordOperatorKind(operatorLabel, operatorKind);
  });

  target_hamiltonian->declareObservableSlots(targetParticle);
  return true;
}

bool HamiltonianBuilder::put(xmlNodePtr cur)
{
  bool result_ok = assemble(cur);
  return result_ok;
}

}
