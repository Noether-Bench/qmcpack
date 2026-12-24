

#include "PseudoOperatorSetup.h"
#include "MCHamiltonians/Pseudo/PseudoSpeciesAssembler.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCHamiltonians/Electrostatics/PeriodicCrossCoulomb.h"
#include "MCHamiltonians/Pseudo/PseudoCoreComponent.h"
#include "MCHamiltonians/AngMomSqPotential.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/UniformAbortError.h"
#include <sstream>

namespace simlib
{
PseudoOperatorSetup::PseudoOperatorSetup(MCHamiltonian& h, ParticleSystem& ion_pset_ptr, ParticleSystem& els, MpiContext& c)
    : MpiContextHolder(c),
      hasLocalTerm(false),
      hasNonlocalTerm(false),
      hasSpinOrbitTerm(false),
      hasLSquaredPot(false),
      target_hamiltonian(h),
      IonSetRef(ion_pset_ptr),
      targetParticle(els)
{}

PseudoOperatorSetup::~PseudoOperatorSetup() = default;

bool PseudoOperatorSetup::put(xmlNodePtr cur)
{
  if (localComponents.empty())
  {
    int ng = IonSetRef.speciesRegistry().particleCount();
    effectiveCharges.resize(ng, 1);
    localComponents.resize(ng);
    nonlocalComponents.resize(ng);
    spinOrbitParts.resize(ng);
    LSquaredPot.resize(ng);
  }
  std::string pseudoFormat;
  std::string Nonlocal_algorithm;
  std::string det_localize;
  std::string pbc;
  std::string force_option;
  std::string physicalSpinOrbit;
  std::string spin_scheme;

  CoreAttributeSet xml_attrs;
  xml_attrs.add(pseudoFormat, "format", {"table", "xml"});
  xml_attrs.add(Nonlocal_algorithm, "algorithm", {"walker_driver", "non-walker_driver"});
  xml_attrs.add(det_localize, "DLA", {"no", "yes"});
  xml_attrs.add(pbc, "pbc", {"yes", "no"});
  xml_attrs.add(force_option, "force_option", {"no", "yes"});
  xml_attrs.add(physicalSpinOrbit, "physicalSpinOrbit", {"yes", "no"});
  xml_attrs.add(spin_scheme, "spin_scheme", {"exact", "simpson"});
  xml_attrs.put(cur);

  bool wantForces = (force_option == "yes") || (force_option == "true");
  if (det_localize == "yes")
    run_log() << "    Using determinant localization approximation (DLA)" << std::endl;

  spin_exact_mode = (!((spin_scheme == "exact")) ? (false) : (true));
  if (pseudoFormat != "xml")
    throw UniformAbortError("Only XML format ECPs are currently supported.");
  readXmlPseudo(cur);

  bool periodicBoundary = !(IonSetRef.cellLattice().periodicity_kind == CELL_NONPERIODIC || pbc == "no");


  if (hasLocalTerm)
  {
    if (IonSetRef.cellLattice().periodicity_kind == CELL_NONPERIODIC || pbc == "no")
    {
      std::unique_ptr<LocalCorePotential> potentialOp = std::make_unique<LocalCorePotential>(IonSetRef, targetParticle);
      for (int i = 0; i < localComponents.size(); i++)
        if (localComponents[i])
          potentialOp->add(i, std::move(localComponents[i]), effectiveCharges[i]);
      target_hamiltonian.insertOperator(std::move(potentialOp), "LocalECP");
    }
    else
    {
      if (wantForces)
        run_log() << "  Will compute forces in PeriodicCrossCoulomb.\n" << std::endl;
      std::unique_ptr<PeriodicCrossCoulomb> potentialOp = std::make_unique<PeriodicCrossCoulomb>(IonSetRef, targetParticle, wantForces);
      for (int i = 0; i < localComponents.size(); i++)
        if (localComponents[i])
          potentialOp->add(i, std::move(localComponents[i]));
      target_hamiltonian.insertOperator(std::move(potentialOp), "LocalECP");
    }
  }
  if (hasNonlocalTerm)
  {
    const auto ratio_scheme = Nonlocal_algorithm == "walker_driver" ? PseudoCoreOperator::RatioScheme::VirtualParticles
                                                                    : PseudoCoreOperator::RatioScheme::Direct;
    std::unique_ptr<PseudoCoreOperator> potentialOp =
        std::make_unique<PseudoCoreOperator>(IonSetRef, targetParticle, det_localize == "yes", ratio_scheme);

    int max_sphere_grid = 0;
    for (int i = 0; i < nonlocalComponents.size(); i++)
    {
      if (!nonlocalComponents[i])
        continue;
      max_sphere_grid = std::max(max_sphere_grid, nonlocalComponents[i]->getSphereGrid());
      potentialOp->attachGroupComponent(i, std::move(nonlocalComponents[i]));
    }

    run_log() << "\n  Using NonLocalECP potential \n"
              << "    Maximum grid on a sphere for PseudoCoreOperator: " << max_sphere_grid << std::endl;
    if (Nonlocal_algorithm == "walker_driver")
      run_log() << "    Using batched ratio computing in NonLocalECP" << std::endl;

    target_hamiltonian.insertOperator(std::move(potentialOp), "NonLocalECP");
  }
  if (hasSpinOrbitTerm)
  {
#ifndef MC_COMPLEX
    throw UniformAbortError("SpinOrbitPseudopotential evaluations require complex assemble. Rebuild with -D MC_COMPLEX=1\n");
#endif
    if (physicalSpinOrbit == "yes")
      run_log() << "    Spin-Orbit potential included in local energy" << std::endl;
    else if (physicalSpinOrbit == "no")
      run_log() << "    Spin-Orbit potential is not included in local energy" << std::endl;
    else
      throw UniformAbortError("physicalSpinOrbit must be set to yes/no. Unknown option given\n");

    if (spin_exact_mode && Nonlocal_algorithm != "walker_driver")
      throw UniformAbortError("spin_scheme=\"exact\" requires algorithm=\"walker_driver\".\n");

    const auto spin_integration =
        spin_exact_mode ? SpinOrbitPseudopotential::SpinIntegration::Exact : SpinOrbitPseudopotential::SpinIntegration::Sampled;
    std::unique_ptr<SpinOrbitPseudopotential> potentialOp =
        std::make_unique<SpinOrbitPseudopotential>(IonSetRef, targetParticle, spin_integration, Nonlocal_algorithm == "walker_driver");
    int max_sphere_grid = 0;
    int max_spin_grid = 0;
    for (int i = 0; i < spinOrbitParts.size(); i++)
      if (spinOrbitParts[i])
      {
        max_sphere_grid = std::max(max_sphere_grid, spinOrbitParts[i]->getSphereGrid());
        max_spin_grid = std::max(max_spin_grid, spinOrbitParts[i]->getSpinGrid());
        potentialOp->attachGroupComponent(i, std::move(spinOrbitParts[i]));
      }

    run_log() << "\n  Using SOECP potential \n"
              << "    Maximum grid on a sphere for SpinOrbitPseudopotential: " << max_sphere_grid << std::endl;
    if (spin_exact_mode)
      run_log() << "    Using fast SOECP evaluation. Spin integration is exact" << std::endl;
    else
      run_log() << "    Maximum grid for Simpson's rule for spin integral: " << max_spin_grid << std::endl;
    if (Nonlocal_algorithm == "walker_driver")
      run_log() << "    Using batched ratio computing in SOECP potential" << std::endl;
    if (physicalSpinOrbit == "yes")
      target_hamiltonian.insertOperator(std::move(potentialOp), "SOECP");
    else
      target_hamiltonian.insertOperator(std::move(potentialOp), "SOECP", false);
  }
  if (hasLSquaredPot)
  {
    std::unique_ptr<AngMomSqPotential> potentialOp = std::make_unique<AngMomSqPotential>(IonSetRef, targetParticle);
    for (int i = 0; i < LSquaredPot.size(); i++)
      if (LSquaredPot[i])
        potentialOp->add(i, std::move(LSquaredPot[i]));
    run_log() << "\n  Using L2 potential" << std::endl;
    target_hamiltonian.insertOperator(std::move(potentialOp), "L2");
  }

  run_log().flush();
  return true;
}

void PseudoOperatorSetup::readXmlPseudo(xmlNodePtr cur)
{
  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "core_potential")
    {
      std::string href("none");
      std::string ionSymbol("none");
      std::string format("xml");
      int angular_quad  = -1;
      int local_ang_mom = -1;
      bool grid_jitter_off;
      CoreAttributeSet xml_attributes;
      xml_attributes.add(href, "href");
      xml_attributes.add(ionSymbol, "chemicalSymbol");
      xml_attributes.add(ionSymbol, "symbol");
      xml_attributes.add(format, "format");
      xml_attributes.add(angular_quad, "angular_quad");
      xml_attributes.add(local_ang_mom, "l-relative_expr");
      xml_attributes.add(grid_jitter_off, "grid_jitter_off", {false, true});
      xml_attributes.put(cur);
      SpeciesRegistry& ion_species_set(IonSetRef.speciesRegistry());
      int speciesSlot      = ion_species_set.speciesIndexOf(ionSymbol);
      int chargeAttrIndex       = ion_species_set.lookupAttributeIndex("charge_unit_set");
      int ProtonAttrIndex = ion_species_set.lookupAttributeIndex("element_z");
      if (ProtonAttrIndex == -1)
        ProtonAttrIndex = ion_species_set.lookupAttributeIndex("nuclear_z");
      std::ostringstream validationLog;
      auto result_ok = false;
      if (!(speciesSlot < ion_species_set.particleCount())) {
        validationLog << "  Ion species " << ionSymbol << " is not found." << std::endl;
      } else {
        run_log() << std::endl << "  Adding pseudopotential for " << ionSymbol << std::endl;

        int spin_quad = spin_exact_mode ? 0 : 8;
        PseudoSpeciesAssembler ecp(ionSymbol, mpiContext, angular_quad, local_ang_mom, spin_quad);
        if (format == "xml")
        {
          if (href == "none")
          {
            result_ok = ecp.put(cur);
          }
          else
          {
            result_ok = ecp.read_arguments(href, cur);
          }
        }
        else if (format == "casino")
        {
          result_ok = ecp.parseAsciiTable(href, cur);
        }
        if (result_ok)
        {
          if (CORE::GlobalMpiContext->rank() == 0)
            ecp.printPseudoTable();
          if (ecp.pp_local)
          {
            localComponents[speciesSlot]  = std::move(ecp.pp_local);
            effectiveCharges[speciesSlot] = ecp.EffectiveCharge;
            hasLocalTerm             = true;
          }
          if (ecp.pp_nonlocal)
          {
            if (grid_jitter_off)
              run_warning() << "NLPP grid randomization is turned off. This setting should only be used for testing."
                            << std::endl;
            ecp.pp_nonlocal->set_grid_jitter(!grid_jitter_off);
            hasNonlocalTerm            = true;
            nonlocalComponents[speciesSlot] = std::move(ecp.pp_nonlocal);
          }
          if (ecp.pp_spin_orbit)
          {
            hasSpinOrbitTerm            = true;
            spinOrbitParts[speciesSlot] = std::move(ecp.pp_spin_orbit);
          }
          if (ecp.pp_l_squared)
          {
            hasLSquaredPot            = true;
            LSquaredPot[speciesSlot] = std::move(ecp.pp_l_squared);
          }
          if (chargeAttrIndex == -1)
          {
            validationLog << "  Ion species " << ionSymbol << " needs parameter \'charge_unit_set\'" << std::endl;
            result_ok = false;
          }
          else
          {
            WorkFloatType ion_nuclear_charge = ion_species_set(chargeAttrIndex, speciesSlot);
            if (std::fabs(ion_nuclear_charge - ecp.EffectiveCharge) > 1e-4)
            {
              validationLog << "  Ion species " << ionSymbol << " charge_unit_set " << ion_nuclear_charge << " pseudopotential charge "
                     << ecp.EffectiveCharge << " mismatch!" << std::endl;
              result_ok = false;
            }
          }
          if (ProtonAttrIndex == -1)
          {
            validationLog << "  Ion species " << ionSymbol << " needs parameter \'element_z\'" << std::endl;
            result_ok = false;
          }
          else
          {
            int nuclear_z = ion_species_set(ProtonAttrIndex, speciesSlot);
            if (nuclear_z != ecp.ProtonCount)
            {
              validationLog << "  Ion species " << ionSymbol << " element_z " << nuclear_z
                     << " pseudopotential atomic-ordinal " << ecp.ProtonCount << " mismatch!" << std::endl;
              result_ok = false;
            }
          }
        }
      }
      if (!result_ok)
      {
        validationLog << "  Failed to add pseudopotential for node " << ionSymbol << std::endl;
        throw UniformAbortError("PseudoOperatorSetup::readXmlPseudo failed:\n" + validationLog.str());
      }
    }
    cur = cur->next;
  }
}

}
