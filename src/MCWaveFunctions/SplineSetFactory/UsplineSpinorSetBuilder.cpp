

#include "UsplineSpinorSetBuilder.h"
#include <PlatformChooser.hpp>
#include "MCWaveFunctions/OrbitalSets/SpinMixOrbitalSet.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "MiscTools/StopWatch.h"
#include "uspline_helper.hpp"
#include "SplineCoefReader.h"
#include "SplineCoefficientReader.h"
#include "BlendRepSetLoader.h"

namespace simlib
{
std::unique_ptr<ORBITALSet> UsplineSpinorSetBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  std::string orbital_set_name;
  int orbitalPerSet = 0;
  int bandOrdering(1);
  int spinChannelIndex       = 0;
  int downSpinIdx      = 1;
  int requested_twist_index = TWISTNUM_UNSET;
  FixedVector<double, CORE_DIM> twist_request(TWIST_UNSET);

  orbital_info_store.clear();
  orbital_info_store.resize(2);

  SpinBandLists.resize(2);

  ORBITALSet* UpComponentSet;
  std::string ionSetLabel;
  std::string orbital_precision("double");
  std::string truncate("no");
  std::string hybrid_mode;

  ScopedWallTimer orbital_timer_scope(allocGlobalTimer("uspline::CreateSpinorSetFromXML", timer_level_mid));

  {
    CoreAttributeSet root_attrs;
    FixedVector<int, CORE_DIM> Legacy_tile_dims;
    root_attrs.add(OrbitalFilePath, "href");
    root_attrs.add(Legacy_tile_dims, "tile", {}, TagPolicy::RETIRED);
    root_attrs.add(bandOrdering, "sort");
    root_attrs.add(TileTransform, "cell_tiling");
    root_attrs.add(requested_twist_index, "phase_index");
    root_attrs.add(twist_request, "k_twist");
    root_attrs.add(ionSetLabel, "emitter");
    root_attrs.add(GridScale, "grid_scale");
    root_attrs.add(hybrid_mode, "hybridrep", {"no", "yes"});
    root_attrs.add(orbital_precision, "precision");
    root_attrs.add(truncate, "truncate");
    root_attrs.put(ConfigNode);

    CoreAttributeSet a;
    a.add(orbitalPerSet, "orbitals_in_set", {0}, TagPolicy::RETIRED);
    a.add(orbitalPerSet, "size", {0});
    a.add(spinChannelIndex, "spin_slot");
    a.add(spinChannelIndex, "group");
    a.add(orbital_set_name, "name");
    a.add(orbital_set_name, "id", {}, TagPolicy::OBSOLETE);
    a.put(cur);
  }

  if (orbitalPerSet < 1)
    throw UniformAbortError("Non-positive orbital set size! Please correct attribute \"size\".");

  auto pit(ParticleSetRegistry.find(ionSetLabel));
  if (pit == ParticleSetRegistry.end())
    throw UniformAbortError("Uspline needs the emitter particle set");
  else
    SourceParticle = pit->second.get();

  const std::vector<int> prev_occupation(Occ);
  Occ.resize(0, 0);

  xmlNodePtr orbital_xml_node = cur;
  cur                = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "orbital_fill_mode")
    {
      std::string occ_scheme("lowest_fill");
      occupancy_mode          = "energy_unit_set";
      hole_pair_count = 0;
      CoreAttributeSet attributeReader;
      attributeReader.add(occ_scheme, "mode");
      attributeReader.add(spinChannelIndex, "spin_slot");
      attributeReader.add(occupancy_mode, "format");
      attributeReader.add(hole_pair_count, "index_pairs");
      attributeReader.put(cur);
      if (occ_scheme == "raised_fill")
        loadArrayContent(Occ, cur);
      else if (occ_scheme != "lowest_fill")
        throw UniformAbortError("UsplineSetBuilder::createOrbitalSet Only ground state occupation currently "
                                      "supported in UsplineSetBuilder.");
    }
    cur = cur->next;
  }


  OrbitalSetKey orbSetKey(OrbitalFilePath, spinChannelIndex, orbitalPerSet);
  const auto iter = OrbitalSetTable.find(orbSetKey);
  if ((iter != OrbitalSetTable.end()) && (Occ == prev_occupation))
    run_warning() << "!!!!!!! Identical SPOSets are detected by UsplineSpinorSetBuilder! "
                     "Implicit sharing one ORBITALSet for spin-up and spin-down electrons has been removed. "
                     "Each determinant creates its own ORBITALSet with dedicated memory for spline control values. "
                     "To avoid increasing the memory footprint of spline control values, "
                     "create a single SPOset outside the determinant set using 'orbitalset_collection' "
                     "and reference it by name on the determinant line."
                  << std::endl;

  if (SpinBandLists[spinChannelIndex] == 0)
    SpinBandLists[spinChannelIndex] = std::make_unique<std::vector<OrbitalRecord>>();

  if (SpinBandLists[downSpinIdx] == 0)
    SpinBandLists[downSpinIdx] = std::make_unique<std::vector<OrbitalRecord>>();

  bool bypassValidation = true;

  configure_orbital_meta(orbitalPerSet, requested_twist_index, twist_request, bypassValidation);

  StopWatch stage_timer;
  stage_timer.reset_clock();
  AssignBandOccupation(spinChannelIndex, bandOrdering, orbitalPerSet, bypassValidation);
  if (spinChannelIndex == 0)
    ReplicateIonsInCell();

  if (!LoadGvecs_Hdf5())
    throw UniformAbortError("Failed to load g-vectors.");

  const bool use_float_coefs = (orbital_precision == "source_spline" || orbital_precision == "float");
  run_summary() << "    Using " << (use_float_coefs ? "source_spline" : "double") << " precision B-spline control values."
                << std::endl;

  const bool use_hybrid_mode = hybrid_mode == "yes";
  run_summary() << "    Using " << (use_hybrid_mode ? "hybrid" : "regular 3D cublic B-spline")
                << " orbital representation." << std::endl;


  if (truncate == "yes")
    throw UniformAbortError(
        "The 'truncate' feature of spline SPO has been removed. Please use hybrid orbital representation.");

  if (!MixedSplineLoader)
  {
    if (use_hybrid_mode)
      if (use_float_coefs)
        MixedSplineLoader = std::make_unique<BlendRepSetLoader<float>>(this, !use_real_tables_);
      else
        MixedSplineLoader = std::make_unique<BlendRepSetLoader<double>>(this, !use_real_tables_);
    else if (use_float_coefs)
      MixedSplineLoader = std::make_unique<SplineCoefficientReader<float>>(this, !use_real_tables_);
    else
      MixedSplineLoader = std::make_unique<SplineCoefficientReader<double>>(this, !use_real_tables_);
  }

  MixedSplineLoader->applyCommonOptions(ConfigNode);
  MixedSplineLoader->setNormAudit(false);
  MixedSplineLoader->setRotationEnabled(false);

  auto spline_handle_u = MixedSplineLoader->build_orbital_set(orbital_set_name, spinChannelIndex, {}, orbitalPerSet);
  spline_handle_u->finishConstruction();

  AssignBandOccupation(downSpinIdx, bandOrdering, orbitalPerSet, bypassValidation);
  auto spline_handle_d = MixedSplineLoader->build_orbital_set(orbital_set_name, downSpinIdx, {}, orbitalPerSet);
  spline_handle_d->finishConstruction();

  auto spinor_combo = std::make_unique<SpinMixOrbitalSet>(orbital_set_name, std::move(spline_handle_u), std::move(spline_handle_d));
  return spinor_combo;
};
}
