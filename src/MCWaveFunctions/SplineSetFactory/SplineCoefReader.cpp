

#include "UsplineSetBuilder.h"
#include "SplineCoefReader.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/CollectiveOps.h"
#include "MiscTools/StringHelpers.hpp"
#include <PlatformChooser.hpp>
#include "uspline_helper.hpp"

#include <filesystem>

namespace simlib
{
SplineCoefReader::SplineCoefReader(UsplineSetBuilder* e, bool use_complex_tables)
    : parent_builder(e),
      mpiContext(parent_builder->getMpiContext()),
      normAudit(true),
      persistSplineCoefs(false),
      rotate(true),
      use_complex_tables_(use_complex_tables)
{}

SplineCoefReader::~SplineCoefReader() = default;

inline std::string make_bandmeta_filename(const std::string& root,
                                          int spin_component,
                                          int k_twist,
                                          const FullTensor<int, 3>& cell_tiling,
                                          int gid)
{
  std::ostringstream oo;
  oo << root << ".tile_" << cell_tiling(0, 0) << cell_tiling(0, 1) << cell_tiling(0, 2) << cell_tiling(1, 0)
     << cell_tiling(1, 1) << cell_tiling(1, 2) << cell_tiling(2, 0) << cell_tiling(2, 1) << cell_tiling(2, 2) << ".spin_"
     << spin_component << ".tw_" << k_twist;
  if (gid >= 0)
    oo << ".g" << gid;
  return oo.str();
}


inline std::string make_band_bundle_name(const std::string& root,
                                       int spin_component,
                                       int k_twist,
                                       const FullTensor<int, 3>& cell_tiling,
                                       int first,
                                       int last)
{
  std::ostringstream oo;
  oo << root << ".tile_" << cell_tiling(0, 0) << cell_tiling(0, 1) << cell_tiling(0, 2) << cell_tiling(1, 0)
     << cell_tiling(1, 1) << cell_tiling(1, 2) << cell_tiling(2, 0) << cell_tiling(2, 1) << cell_tiling(2, 2) << ".spin_"
     << spin_component << ".tw_" << k_twist << ".l" << first << "u" << last;
  return oo.str();
}

std::unique_ptr<ORBITALSet> SplineCoefReader::build_orbital_set(const std::string& orbital_name,
                                                         int spin_component,
                                                         const SplineMemLayout& mem_layout,
                                                         const size_t size)
{
  if (orbital2band.empty())
    orbital2band.resize(parent_builder->orbital_info_store.size());

  std::vector<OrbitalRecord>& allbands = (*(parent_builder->SpinBandLists[spin_component]));

  if (orbital2band[spin_component].empty())
  {
    orbital2band[spin_component].reserve(allbands.size());
    if (!parent_builder->orbital_info_store[spin_component])
      parent_builder->orbital_info_store[spin_component] = std::make_unique<OrbitalSetInfo>();
    parent_builder->reset_state_info(spin_component);
    initialize_orbital2band(orbital_name, spin_component, allbands, *parent_builder->orbital_info_store[spin_component], orbital2band[spin_component]);
  }

  OrbitalRecordGroup out_values;
  out_values.SpeciesIndex = 0;
  out_values.objectLabel  = make_band_bundle_name(orbital_name, spin_component, parent_builder->current_twist_, parent_builder->TileTransform, 0, size);
  out_values.chooseRecordRange(allbands, 0, size);

  return build_orbital_set(orbital_name, spin_component, mem_layout, out_values);
}

std::unique_ptr<ORBITALSet> SplineCoefReader::build_orbital_set(const std::string& orbital_name,
                                                         int spin_component,
                                                         const SplineMemLayout& mem_layout,
                                                         OrbitalSetInputInfo& set_input_spec)
{
  if (orbital2band.empty())
    orbital2band.resize(parent_builder->orbital_info_store.size());

  std::vector<OrbitalRecord>& allbands = (*(parent_builder->SpinBandLists[spin_component]));

  if (orbital2band[spin_component].empty())
  {
    orbital2band[spin_component].reserve(allbands.size());
    if (!parent_builder->orbital_info_store[spin_component])
      parent_builder->orbital_info_store[spin_component] = std::make_unique<OrbitalSetInfo>();
    parent_builder->reset_state_info(spin_component);
    initialize_orbital2band(orbital_name, spin_component, allbands, *parent_builder->orbital_info_store[spin_component], orbital2band[spin_component]);
  }

  OrbitalRecordGroup out_values;
  out_values.SpeciesIndex = 0;
  out_values.objectLabel  = make_band_bundle_name(orbital_name, spin_component, parent_builder->current_twist_, parent_builder->TileTransform,
                                     set_input_spec.first_index_of(), set_input_spec.top_index());
  out_values.chooseRecordRange(allbands, orbital2band[spin_component][set_input_spec.first_index_of()], set_input_spec.top_index() - set_input_spec.first_index_of());

  return build_orbital_set(orbital_name, spin_component, mem_layout, out_values);
}

void SplineCoefReader::initialize_orbital2band(const std::string& orbital_name,
                                        int spin_component,
                                        const std::vector<OrbitalRecord>& all_records,
                                        OrbitalSetInfo& orbitalset,
                                        std::vector<int>& orbital2band)
{
  orbital2band.reserve(all_records.size());
  int ns = 0;
  for (int i = 0; i < all_records.size(); ++i)
  {
    orbital2band.push_back(i);
    OrbitalInfo a(ns, all_records[i].MeanEnergy);
    orbitalset.add(a);
    ns++;
    if (all_records[i].NeedsPairCopy)
    {
      orbital2band.push_back(i);
      OrbitalInfo b(ns, all_records[i].MeanEnergy);
      orbitalset.add(b);
      ns++;
    }
  }

  if (mpiContext.rank())
    return;

  std::filesystem::path attribute_name =
      make_bandmeta_filename(orbital_name, spin_component, parent_builder->current_twist_, parent_builder->TileTransform, mpiContext.getGroupIndex());
  attribute_name += ".bandinfo.dat";

  std::ofstream o(attribute_name.c_str());
  ns            = 0;
  using PointVec = MCTraits::PointVec;
  o << "#  SortRecord    State   KpointIndex OrbitalNumber Mean      Kx      Ky      Kz      K1      K2      K3    KmK "
    << std::endl;
  for (int i = 0; i < all_records.size(); ++i)
  {
    int ti     = all_records[i].KpointIndex;
    int bi     = all_records[i].OrbitalNumber;
    double e   = all_records[i].MeanEnergy;
    int nd     = (!((all_records[i].NeedsPairCopy)) ? (1) : (2));
    PointVec k  = parent_builder->BaseCell.frac_k_to_cart(parent_builder->unit_cell_kpoints[ti]);
    o << renderFormatted("%8d %8d %8d %8d %12.6f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %6d\n", i, ns, ti, bi, e, k[0], k[1],
                      k[2], parent_builder->unit_cell_kpoints[ti][0], parent_builder->unit_cell_kpoints[ti][1],
                      parent_builder->unit_cell_kpoints[ti][2], nd);
    ns += nd;
  }
}

void SplineCoefReader::applyCommonOptions(xmlNodePtr cur)
{
  std::string normAuditSetting("yes");
  std::string persistCoefs("no");
  std::string offloadMode;
  CoreAttributeSet a;
  a.add(normAuditSetting, "check_orb_norm");
  a.add(persistCoefs, "save_coefs");
  a.add(offloadMode, "gpu", CPUOffloadChooser::valid_options);
  a.put(cur);

  if (normAuditSetting == "no")
  {
    run_log() << "WARNING: disable orbital normalization check!" << std::endl;
    normAudit = false;
  }
  persistSplineCoefs = persistCoefs == "yes";
  offload_enabled     = CPUOffloadChooser::resolvePlatform(offloadMode) == BackendKind::OPENMP_OFFLOAD;
}

bool SplineCoefReader::probeDumpFile(const OrbitalRecordGroup& band_bundle,
                                              const std::string& search_tag,
                                              size_t element_bytes) const
{
  int dump_file_found = 0;
  if (mpiContext.rank() == 0)
  {
    h5io_store h5f;
    dump_file_found = h5f.open(getCoefDumpName(band_bundle), H5F_ACC_RDONLY);
    if (dump_file_found)
    {
      std::string attribute_name("none");
      dump_file_found = h5f.loadValue(attribute_name, "impl_type_name");
      dump_file_found = (attribute_name.find(search_tag) != std::string::npos);
    }
    if (dump_file_found)
    {
      int elemBytes   = 0;
      dump_file_found = h5f.loadValue(elemBytes, "sizeof");
      dump_file_found = (elemBytes == element_bytes);
    }
    h5f.close();
  }
  mpiContext.broadcastFromRoot(dump_file_found);
  return dump_file_found;
}

void SplineCoefReader::fetchOrbitalCoefficients(const std::string& s, h5io_store& h5f, Vector<std::complex<double>>& cG) const
{
  if (!h5f.loadValue(cG, s))
  {
    std::ostringstream msg;
    msg << "SplineCoefficientReader Failed to read band_entry(s) from h5 file. " << "Attempted dataset " << s << " with " << cG.size()
        << " complex numbers." << std::endl;
    throw std::runtime_error(msg.str());
  }
  double coefficient_norm = complex_vector_norm(cG);
  if ((normAudit) && (std::abs(coefficient_norm - 1.0) > COEFF_NORM_TOLERANCE))
  {
    std::ostringstream msg;
    msg << "SplineCoefficientReader The orbital dataset " << s << " has a wrong norm " << coefficient_norm
        << ", computed from plane wave amplitudes!" << std::endl
        << "This may indicate a problem with the HDF5 library versions used "
        << "during wavefunction conversion or read." << std::endl;
    throw std::runtime_error(msg.str());
  }
}
}
