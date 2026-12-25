
#include "FunctorJastrowBuilder.h"
#include "MiscTools/StringHelpers.hpp"
#include <type_traits>
#include <fstream>
#include <iomanip>
#include <PlatformChooser.hpp>
#include "MCWaveFunctions/Correlator/ElecIonJastrowSoA.h"
#include "MCWaveFunctions/Correlator/ElecIonSpin.h"
#include "MCWaveFunctions/Correlator/PairJastrow.h"
#include "MCWaveFunctions/OrbitalSets/CoefficientIdReader.h"
#include "MCWaveFunctions/Correlator/ElectronGasJastrow.h"
#include "FarField/PeriodicHandlerBase.h"
#include "MCWaveFunctions/Correlator/ResampledSplineFunctors.h"
#include "MCWaveFunctions/Correlator/LongRangePartitionUtilities.h"
#include "FarField/LongRangeRandomPhaseFitted.h"
#include "MCWaveFunctions/Correlator/LongRangePartitionUtilities.h"
#include "MCWaveFunctions/Correlator/CubicSplineFunctor.h"
#include "MCWaveFunctions/Correlator/RationalFunctors.h"
#include "MCWaveFunctions/Correlator/CuspCorrectionFunctor.h"
#include "MCWaveFunctions/Correlator/CustomFunctor.h"
#include "Backends/CpuBackend/OutputRouter.h"
#include "Transport/UniformAbortError.h"
#include <iostream>


namespace simlib
{
class RandomPhaseTag
{};

FunctorJastrowBuilder::FunctorJastrowBuilder(MpiContext& comm, ParticleSystem& target, ParticleSystem& emitter)
    : PsiPartBuilder(comm, target, "FunctorJastrowBuilder"), SourceParticle(&emitter)
{
  NameSetting      = "0";
  TypeSetting      = "unknown";
  DefaultComponentName = "unknown";
  SpinSetting      = "no";
}

FunctorJastrowBuilder::FunctorJastrowBuilder(MpiContext& comm, ParticleSystem& target)
    : PsiPartBuilder(comm, target, "FunctorJastrowBuilder"), SourceParticle(NULL)
{
  NameSetting      = "0";
  TypeSetting      = "unknown";
  DefaultComponentName = "unknown";
  SpinSetting      = "no";
}

static std::string diagnosticFileName(const std::string& stem, int group_index)
{
  return stem + ".g" + leftPadDigits(group_index, 3) + ".dat";
}

void FunctorJastrowBuilder::rejectOpenBoundary()
{
  if (targetParticle.cellLattice().periodicity_kind == CELL_NONPERIODIC)
  {
    run_error_stream() << DefaultComponentName << " relies on the total density for its form\n";
    run_error_stream() << "but open boundary conditions are requested.  Please choose other forms of Correlator\n";
  }
}

void FunctorJastrowBuilder::rejectPeriodicBoundary()
{
  if (targetParticle.cellLattice().periodicity_kind != CELL_NONPERIODIC)
  {
    run_error_stream() << DefaultComponentName << " does not support a cutoff, but is requested with\n";
    run_error_stream() << "periodic boundary conditions, please choose other forms of Correlator\n";
  }
}

template<class FunctorKind>
void FunctorJastrowBuilder::initPairFunctor(FunctorKind& radial_fn, double fac)
{}

template<>
void FunctorJastrowBuilder::initPairFunctor(CubicSplineFunctor<WorkFloatType>& bspline_ref, double fac)
{
  if (targetParticle.cellLattice().periodicity_kind == CELL_NONPERIODIC)
  {
    return;
  }
  run_log() << "  Initializing Two-InteractionArity with RPA Correlator " << std::endl;
  std::vector<WorkFloatType> sampledValues;
  int grid_point_total = bspline_ref.ParamCount;
  if (sampledValues.empty())
  {
    sampledValues.resize(grid_point_total);
    LongRangeRandomPhaseFitted<RandomPhasePartition<WorkFloatType>, OptimalKnotBasis> rpa(targetParticle, -1.0);
    rpa.BuildPartition(targetParticle, -1.0);
    WorkFloatType dr = bspline_ref.cutoff_distance / static_cast<WorkFloatType>(grid_point_total);
    WorkFloatType r  = 0;
    for (int i = 0; i < grid_point_total; i++)
    {
      sampledValues[i] = rpa.tally_walker_energies(r, 1.0 / r);
      r += dr;
    }
  }
  WorkFloatType last = sampledValues[grid_point_total - 1];

  for (int i = 0; i < grid_point_total; i++)
    bspline_ref.ParamValues[i] = fac * (sampledValues[i] - last);
  bspline_ref.reset();
}


template<class FunctorKind>
std::unique_ptr<PsiPart> FunctorJastrowBuilder::createPairJastrow(xmlNodePtr cur, bool offload_enabled)
{
  ScopeTracer PRE(impl_type_name_, "createPairJastrow(xmlNodePtr)");
  using WorkFloat = typename FunctorKind::component_type;

  std::string input_label(readAttrString(cur, "name"));
  std::string pair_name = input_label.empty() ? "J2_" + DefaultComponentName : input_label;
  const size_t ndim  = targetParticle.cellLattice().ndim;
  SpeciesRegistry& species_info(targetParticle.speciesRegistry());
  auto J2 = std::make_unique<PairJastrow<WorkFloatType>>(pair_name, targetParticle, offload_enabled);

  std::string init_method("0");
  {
    CoreAttributeSet xml_attributes;
    xml_attributes.add(init_method, "init");
    xml_attributes.put(cur);
  }

  cur = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "jastrow_term")
    {
      CoreAttributeSet param_option_set;
      WorkFloatType cusp_value = -1e10;
      std::string spA(species_info.speciesLabelList[0]);
      std::string spB(species_info.speciesLabelList[0]);
      std::string pairLabel("0");
      param_option_set.add(spA, "labelA");
      param_option_set.add(spB, "secondSpecies");
      param_option_set.add(pairLabel, "pairLabel");
      param_option_set.add(cusp_value, "cusp_value");

      param_option_set.put(cur);
      if (pairLabel[0] == '0')
      {
        pairLabel = spA + spB;
      }
      else
      {
        PRE.warning("pairLabel is deprecated. Use labelA/secondSpecies");
        spA = pairLabel[0];
        spB = pairLabel[1];
      }

      int ia        = species_info.speciesIndexOf(spA);
      int ib        = species_info.speciesIndexOf(spB);
      int charge_attr_index = species_info.registerAttribute("charge_unit_set");
      int mass_attr_index   = species_info.registerAttribute("mass_unit_set");
      std::string unknown_species;
      if (ia == species_info.size())
        unknown_species = spA;
      if (ib == species_info.size())
      {
        if (unknown_species.size())
          unknown_species += " and ";
        unknown_species += spB;
      }
      if (unknown_species.size())
        PRE.error("species_info " + unknown_species + " requested for Correlator " + pair_name +
                      " does not exist in ParticleSystem " + targetParticle.displayName(),
                  true);
      if (ia == ib && (targetParticle.last(ia) - targetParticle.first(ia) == 1))
        PRE.error("Failed to add " + spA + spB + " correlation for only 1 " + spA +
                      " particle. Please remove it from two-body Correlator.",
                  true);
      if (cusp_value < -1e6)
      {
        WorkFloatType qq       = species_info(charge_attr_index, ia) * species_info(charge_attr_index, ib);
        WorkFloatType reduced_mass = species_info(mass_attr_index, ia) * species_info(mass_attr_index, ib) / (species_info(mass_attr_index, ia) + species_info(mass_attr_index, ib));
        WorkFloatType cusp_dim_scale = (ia == ib) ? 1.0 / (ndim + 1) : 1.0 / (ndim - 1);
        if (ndim == 1)
          cusp_dim_scale = 1.0 / (ndim + 1);
        cusp_value = -2 * qq * reduced_mass * cusp_dim_scale;
      }
      run_summary() << "    Radial function for species_info: " << spA << " - " << spB << std::endl;
      run_debug() << "    FunctorJastrowBuilder adds a functor with cusp_value = " << cusp_value << std::endl;

      const auto coeff_set_name = readCoefficientId(cur);
      auto radial_fn       = std::make_unique<FunctorKind>(coeff_set_name.empty() ? pair_name + "_" + spA + spB : coeff_set_name);
      radial_fn->setSlopeAtOrigin(cusp_value);
      radial_fn->applyPeriodicBoundary(targetParticle.cellLattice().periodicity_kind != CELL_NONPERIODIC);
      radial_fn->cutoff_distance   = targetParticle.cellLattice().equal_volume_radius;
      bool loaded_from_xml = radial_fn->put(cur);
      if (!loaded_from_xml && init_method == "rpa")
      {
        initPairFunctor(*radial_fn, -cusp_value / 0.5);
      }

      run_summary() << std::endl;

      if (is_root_rank() && outputControl.isEnabled(LogLevel::DEBUG))
      {
        const std::string shard_path = diagnosticFileName("J2." + NameSetting + "." + pairLabel, getGroupIndex());
        std::ofstream os(shard_path);
        if (os)
          print(*radial_fn, os);
        else
          run_warning() << "Could not open Correlator diagnostic " << shard_path << '\n';
      }

      J2->addProfile(ia, ib, std::move(radial_fn));
    }
    cur = cur->next;
  }

  J2->KineticTailCorrUpdate();

  if (targetParticle.cellLattice().periodicity_kind)
    computePairKspace(J2->getPairFunctorList());

  J2->verifyInvariants();

  return J2;
}


template<class FunctorKind>
void FunctorJastrowBuilder::computePairKspace(const std::vector<FunctorKind*>& radial_function_ptrs)
{
  const int fitGridPoints = 1000;
  WorkFloatType vol        = targetParticle.cellLattice().CellMeasure;
  int nsp             = targetParticle.species_total();
  std::ofstream dump_file;
  if (is_root_rank() && outputControl.isEnabled(LogLevel::DEBUG))
  {
    const std::string shard_path = diagnosticFileName("uk." + NameSetting, getGroupIndex());
    dump_file.open(shard_path);
    if (!dump_file.is_open())
      run_warning() << "Could not open Correlator diagnostic " << shard_path << '\n';
  }
  for (int iG = 0; iG < targetParticle.getSystemCell().getKVectors().getKMagSquared().size(); iG++)
  {
    WorkFloatType KVectorNorm = std::sqrt(targetParticle.getSystemCell().getKVectors().getKMagSquared()[iG]);
    WorkFloatType sum  = 0.0;
    WorkFloatType uk   = 0.0;
    for (int i = 0; i < targetParticle.species_total(); i++)
    {
      int Ni          = targetParticle.last(i) - targetParticle.first(i);
      WorkFloatType species_coupling = 0.0;
      for (int j = 0; j < targetParticle.species_total(); j++)
      {
        int Nj = targetParticle.last(j) - targetParticle.first(j);
        if (radial_function_ptrs[i * nsp + j])
        {
          auto& pairProfile     = *radial_function_ptrs[i * nsp + j];
          WorkFloatType reach_dist = pairProfile.cutoff_distance;
          WorkFloatType k      = KVectorNorm;
          WorkFloatType dr     = reach_dist / (WorkFloatType)(fitGridPoints - 1);
          for (int ir = 0; ir < fitGridPoints; ir++)
          {
            WorkFloatType r = dr * (WorkFloatType)ir;
            WorkFloatType u = pairProfile.tally_walker_energies(r);
            species_coupling += (1.0 / 4.0) * k * k * 4.0 * M_PI * r * std::sin(k * r) / k * u * dr;
            uk += 0.5 * 4.0 * M_PI * r * std::sin(k * r) / k * u * dr * (WorkFloatType)Nj / (WorkFloatType)(Ni + Nj);
          }
        }
      }
      sum += Ni * species_coupling / vol;
    }
    if (dump_file.is_open())
      dump_file << std::fixed << std::setprecision(8) << KVectorNorm << ' ' << std::scientific << std::setprecision(12)
                << uk << ' ' << sum << '\n';
  }
}

template<>
std::unique_ptr<PsiPart> FunctorJastrowBuilder::createPairJastrow<RandomPhaseTag>(xmlNodePtr cur, bool offload_enabled)
{
  auto randomphasejastrow = std::make_unique<ElectronGasJastrow>(targetParticle);
  randomphasejastrow->put(cur);
  return randomphasejastrow;
}

template<class FunctorKind, bool SPINDEP>
std::unique_ptr<PsiPart> FunctorJastrowBuilder::createOneBodyJastrow(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "createOneBodyJastrow(xmlNodePtr)");
  using WorkFloat   = typename FunctorKind::component_type;
  using OneBodyType = typename std::conditional<SPINDEP, ElecIonSpin<WorkFloatType>, ElecIonJastrowSoA<WorkFloatType>>::type;

  std::string input_label(readAttrString(cur, "name"));
  std::string component_name = input_label.empty() ? DefaultComponentName : input_label;

  std::string offloadMode;
  CoreAttributeSet attr;
  attr.add(offloadMode, "gpu", CPUOffloadChooser::valid_options);
  attr.put(cur);

  if (offloadMode.empty())
    offloadMode = SourceParticle->getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD ? "yes" : "no";

  bool offload_enabled = false;
  if (CPUOffloadChooser::resolvePlatform(offloadMode) == BackendKind::OPENMP_OFFLOAD)
  {
    if (SourceParticle->getPosStore().getStoreKind() != PositionStoreKind::POSITION_OFFLOAD)
    {
      std::ostringstream msg;
      msg << R"(Offload enabled Correlator needs the gpu="yes" attribute in the ")" << SourceParticle->displayName()
          << "\" species_set" << std::endl;
      throw UniformAbortError(msg.str());
    }
    run_summary() << "    Running OmpSupport offload code path." << std::endl;
    offload_enabled = true;
  }

  auto J1 = std::make_unique<OneBodyType>(component_name, *SourceParticle, targetParticle, offload_enabled);

  xmlNodePtr child_iter = cur->xmlChildrenNode;

  SpeciesRegistry& srcSet = SourceParticle->speciesRegistry();
  SpeciesRegistry& tgtSet = targetParticle.speciesRegistry();
  bool result_ok     = false;
  while (child_iter != NULL)
  {
    std::string child_node_name(lowercaseCopy(xmlStrToChars(child_iter->name)));
    if (child_node_name == "jastrow_term")
    {
      std::string labelA;
      std::string secondSpecies;
      WorkFloatType cusp_value(0);
      CoreAttributeSet param_option_set;
      param_option_set.add(labelA, "chemicalSymbol");
      param_option_set.add(labelA, "labelA");
      param_option_set.add(secondSpecies, "secondSpecies");
      param_option_set.add(cusp_value, "cusp_value");
      param_option_set.put(child_iter);

      const auto coeff_set_name = readCoefficientId(child_iter);
      auto radial_fn       = std::make_unique<FunctorKind>(coeff_set_name.empty() ? component_name + "_" + labelA + secondSpecies : coeff_set_name);
      radial_fn->applyPeriodicBoundary(SourceParticle->cellLattice().periodicity_kind != CELL_NONPERIODIC);
      radial_fn->cutoff_distance = targetParticle.cellLattice().equal_volume_radius;
      radial_fn->setSlopeAtOrigin(cusp_value);
      const int ig = srcSet.speciesIndexOf(labelA);
      const int jg = secondSpecies.size() ? tgtSet.speciesIndexOf(secondSpecies) : -1;
      if (ig == srcSet.particleCount())
      {
        PRE.error("species_info " + labelA + " requested for Correlator " + component_name + " does not exist in ParticleSystem " +
                      SourceParticle->displayName(),
                  true);
      }
      if (jg == tgtSet.particleCount())
      {
        PRE.error("species_info " + secondSpecies + " requested for Correlator " + component_name + " does not exist in ParticleSystem " +
                      targetParticle.displayName(),
                  true);
      }
      run_summary() << "    Radial function for xml_element_node: " << labelA << " - "
                    << (secondSpecies.empty() ? targetParticle.displayName() : secondSpecies) << std::endl;
      radial_fn->put(child_iter);
      run_summary() << std::endl;
      if (is_root_rank() && outputControl.isEnabled(LogLevel::DEBUG))
      {
        const std::string shard_path =
            diagnosticFileName(component_name + "." + NameSetting + "." + labelA + secondSpecies, getGroupIndex());
        std::ofstream os(shard_path);
        if (!os)
          run_warning() << "Could not open Correlator diagnostic " << shard_path << '\n';
        else if constexpr (std::is_same_v<FunctorKind, RationalFunctor<WorkFloatType>> ||
                           std::is_same_v<FunctorKind, Rational2ndOrderFunctor<WorkFloatType>>)
        {
          double plot_range = 10.0;
          print(*radial_fn.get(), os, plot_range);
        }
        else
        {
          print(*radial_fn.get(), os);
        }
      }
      J1->addProfile(ig, std::move(radial_fn), jg);
      result_ok = true;
    }
    child_iter = child_iter->next;
  }

  J1->verifyInvariants();

  if (result_ok)
    return J1;
  else
  {
    PRE.error("BsplineJastrowBuilder failed to add an One-InteractionArity Correlator.");
    return std::unique_ptr<PsiPart>();
  }
}

template<>
std::unique_ptr<PsiPart> FunctorJastrowBuilder::createOneBodyJastrow<RandomPhaseTag>(xmlNodePtr cur)
{
  using WorkFloat             = WorkFloatType;
  using CubicGridSolver = CubicInterp<WorkFloat, UNIFORM_1DGRID, SLOPE_CONSTRAINTS>;
  using RadialSplineType   = ResampledSplineFunctor<WorkFloat, CubicGridSolver>;
  using GridBaseAlias         = UniformGrid<WorkFloat>;
  using PartitionHandlerType      = PeriodicHandlerBase;
  using OneBodyType           = ElecIonJastrowSoA<WorkFloat>;

  std::string input_label;
  std::string formName = "RPA";
  CoreAttributeSet a;
  a.add(input_label, "name");
  a.add(formName, "function");
  a.put(cur);
  XmlParamTable params;
  WorkFloatType Rs(-1.0);
  WorkFloatType Kc(-1.0);
  params.add(Rs, "rs");
  params.add(Kc, "kc");
  params.put(cur);

  std::string component_name = input_label.empty() ? DefaultComponentName : input_label;

  PartitionHandlerType* partitionHandler = nullptr;
  if (Rs < 0)
  {
    Rs = std::pow(3.0 / 4.0 / M_PI * targetParticle.cellLattice().CellMeasure / static_cast<WorkFloatType>(targetParticle.particleCount()),
                  1.0 / 3.0);
  }
  if (Kc < 0)
  {
    Kc = 1e-6;
  }
  if (formName == "RPA")
  {
    partitionHandler = new LongRangeRandomPhaseFitted<ElecIonPartition<WorkFloatType>, OptimalKnotBasis>(targetParticle, Kc);
    run_log() << "  using e-p RPA" << std::endl;
  }
  else if (formName == "dRPA")
  {
    partitionHandler = new LongRangeRandomPhaseFitted<derivElecIonPartition<WorkFloatType>, OptimalKnotBasis>(targetParticle, Kc);
    run_log() << "  using e-p derivRPA" << std::endl;
  }
  partitionHandler->BuildPartition(targetParticle, Rs);

  WorkFloat CutRadius        = partitionHandler->get_cutoff() - 0.1;
  GridBaseAlias* linear_grid = new GridBaseAlias;
  int grid_point_total         = static_cast<int>(CutRadius / 0.01) + 1;
  linear_grid->set(0, CutRadius, grid_point_total);

  auto shortFunctor                       = std::make_unique<RadialSplineType>();
  ShortRangeAdapter<WorkFloat>* SRA = new ShortRangeAdapter<WorkFloat>(partitionHandler);
  SRA->setRadialLimit(CutRadius);
  shortFunctor->initialize(SRA, linear_grid);

  auto J1 = std::make_unique<OneBodyType>(component_name, *SourceParticle, targetParticle, false);

  SpeciesRegistry& srcSet = SourceParticle->speciesRegistry();
  for (int ig = 0; ig < srcSet.particleCount(); ig++)
  {
    J1->addProfile(ig, std::move(shortFunctor));
  }

  return J1;
}


std::unique_ptr<PsiPart> FunctorJastrowBuilder::assembleComponent(xmlNodePtr cur)
{
  ScopeTracer PRE(impl_type_name_, "put(xmlNodePtr)");
  std::string offloadMode;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(NameSetting, "name");
  xml_option_set.add(TypeSetting, "type");
  xml_option_set.add(DefaultComponentName, "function");
  xml_option_set.add(SpinSetting, "spin_component", {"no", "yes"});
  xml_option_set.add(offloadMode, "gpu", CPUOffloadChooser::valid_options);
  xml_option_set.put(cur);
  NameSetting      = lowercaseCopy(NameSetting);
  TypeSetting      = lowercaseCopy(TypeSetting);
  DefaultComponentName = lowercaseCopy(DefaultComponentName);
  SpinSetting      = lowercaseCopy(SpinSetting);

  SpeciesRegistry& species_info(targetParticle.speciesRegistry());
  int charge_attr_index = species_info.registerAttribute("charge_unit_set");

  if (TypeSetting.find("one") < TypeSetting.size())
  {
    if (DefaultComponentName == "cubicspline")
    {
      if (SpinSetting == "yes")
        return createOneBodyJastrow<CubicSplineFunctor<WorkFloatType>, true>(cur);
      return createOneBodyJastrow<CubicSplineFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "rational")
    {
      rejectPeriodicBoundary();
      if (SpinSetting == "yes")
        return createOneBodyJastrow<RationalFunctor<WorkFloatType>, true>(cur);
      else
        return createOneBodyJastrow<RationalFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "pade2")
    {
      rejectPeriodicBoundary();
      return createOneBodyJastrow<Rational2ndOrderFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "shortrangecusp")
    {
      if (SpinSetting == "yes")
        return createOneBodyJastrow<CuspCorrectionFunctor<WorkFloatType>, true>(cur);
      else
        return createOneBodyJastrow<CuspCorrectionFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "user")
    {
      if (SpinSetting == "yes")
        return createOneBodyJastrow<CustomFunctor<WorkFloatType>, true>(cur);
      return createOneBodyJastrow<CustomFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "rpa")
    {
      rejectOpenBoundary();
      run_error_stream() << "one body RPA Jastrow is not supported at the moment\n";
    }
    else
      run_error_stream() << "Unknown one Jastrow body function: " << DefaultComponentName << ".\n";
  }
  else if (TypeSetting.find("two") < TypeSetting.size())
  {
    if (DefaultComponentName == "cubicspline")
    {
      if (offloadMode.empty())
        offloadMode = targetParticle.getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD ? "yes" : "no";

      if (CPUOffloadChooser::resolvePlatform(offloadMode) != BackendKind::OPENMP_OFFLOAD)
        return createPairJastrow<CubicSplineFunctor<WorkFloatType>>(cur);

      if (targetParticle.getPosStore().getStoreKind() != PositionStoreKind::POSITION_OFFLOAD)
      {
        std::ostringstream msg;
        msg << R"(Offload enabled Correlator needs the gpu="yes" attribute in the ")" << targetParticle.displayName()
            << "\" species_set" << std::endl;
        throw UniformAbortError(msg.str());
      }
      run_summary() << "    Running OmpSupport offload code path." << std::endl;
      return createPairJastrow<CubicSplineFunctor<WorkFloatType>>(cur, true);
    }
    else if (DefaultComponentName == "rational")
    {
      rejectPeriodicBoundary();
      return createPairJastrow<RationalFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "user")
    {
      return createPairJastrow<CustomFunctor<WorkFloatType>>(cur);
    }
    else if (DefaultComponentName == "rpa" || DefaultComponentName == "yukawa")
    {
      rejectOpenBoundary();
      return createPairJastrow<RandomPhaseTag>(cur);
    }
    else
      run_error_stream() << "Unknown two Jastrow body function: " << DefaultComponentName << ".\n";
  }

  RUN_ABORT("FunctorJastrowBuilder::assembleComponent not able to create Correlator!\n");
  return nullptr;
}

}
