

#include "FourierDensityCorr.h"
#include "CoreData/AttributeCollection.h"
#include "FarField/KSpaceGrid.h"
#include "FarField/FourierDensity.h"

namespace simlib
{
FourierDensityCorr::FourierDensityCorr(ParticleSystem& P) : ReferenceParticles(P)
{
  if (P.cellLattice().periodicity_kind == CELL_NONPERIODIC)
    RUN_ABORT("FourierDensityCorr is incompatible with open boundary conditions");

  SpeciesRegistry& species_info = P.speciesRegistry();
  num_species_held            = species_info.size();
  for (int s = 0; s < num_species_held; ++s)
    species_tag_list.push_back(species_info.speciesLabelList[s]);
  reset();
}


std::unique_ptr<HamiltonianTerm> FourierDensityCorr::makeReplica(ParticleSystem& P) const
{
  return std::make_unique<FourierDensityCorr>(*this);
}


bool FourierDensityCorr::put(xmlNodePtr cur)
{
  using std::sqrt;
  reset();
  const auto& kpoint_norms_sq = ReferenceParticles.getSystemCell().getKVectors().getKMagSquared();

  std::string report_flag = "no";
  CoreAttributeSet attrib;
  attrib.add(tally_label_, "name");
  attrib.add(report_flag, "print_report");
  attrib.put(cur);

  if (energy_limit < 0.0)
    kvector_total = kpoint_norms_sq.size();
  else
  {
    WorkFloatType kpoint_sq_cutoff = 2.0 * energy_limit;
    kvector_total       = 0;
    for (int i = 0; i < kpoint_norms_sq.size(); ++i)
      if (kpoint_norms_sq[i] < kpoint_sq_cutoff)
        kvector_total++;
  }

  if (kvector_total == 0)
    RUN_ABORT("FourierDensityCorr::put  could not find any kpoints");

  energy_limit = .5 * kpoint_norms_sq[kvector_total - 1];

  if (report_flag == "yes")
    print_report("  ");

  return true;
}


void FourierDensityCorr::print_report(const std::string& pad)
{
  run_log() << pad << "FourierDensityCorr summary" << std::endl;
  run_log() << pad << "  name     = " << tally_label_ << std::endl;
  run_log() << pad << "  energy_limit     = " << energy_limit << std::endl;
  run_log() << pad << "  kvector_total = " << kvector_total << std::endl;
  run_log() << pad << "  num_species_held = " << num_species_held << std::endl;
  for (int s = 0; s < num_species_held; ++s)
    run_log() << pad << "    species_info[" << s << "] = " << species_tag_list[s] << std::endl;
  run_log() << pad << "end FourierDensityCorr summary" << std::endl;
}


void FourierDensityCorr::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = estimator_buffer.current();
  std::vector<WorkFloatType> tmp(num_species_held * 2 * kvector_total);
  estimator_buffer.add(tmp.begin(), tmp.end());
}


void FourierDensityCorr::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  obs_schema.emplace_back(h5io_group_path(tally_label_) / "kpoints");
  auto& oh = obs_schema.back();
  oh.appendProperty(const_cast<std::vector<PointVec>&>(ReferenceParticles.getSystemCell().getKVectors().getCartKPoints()), "value", file);

  std::vector<int> ng(2);
  ng[0] = 2;
  ng[1] = kvector_total;
  for (int s = 0; s < num_species_held; ++s)
  {
    obs_schema.emplace_back(h5io_group_path{species_tag_list[s]});
    auto& speciesDataset = obs_schema.back();
    speciesDataset.set_shape(ng, property_slot_ + s * 2 * kvector_total);
  }
}


FourierDensityCorr::Result_t FourierDensityCorr::tally_walker_energies(ParticleSystem& P)
{
  WorkFloatType w                     = bound_walker_->BranchWeight;
  const Table2D<WorkFloatType>& density_real = P.getStructFactor().density_real;
  const Table2D<WorkFloatType>& sk_density_imag = P.getStructFactor().sk_density_imag;
  int kpoint_all_count                     = density_real.cols();
  for (int s = 0; s < num_species_held; ++s)
  {
    int kc = property_slot_ + s * 2 * kvector_total;
    for (int k = 0; k < kvector_total; ++k, ++kc)
      P.CollectedValues[kc] += w * density_real(s, k);
    for (int k = 0; k < kvector_total; ++k, ++kc)
      P.CollectedValues[kc] += w * sk_density_imag(s, k);
  }
  return 0.0;
}


void FourierDensityCorr::reset()
{
  tally_label_ = "FourierDensityCorr";
  move_scheme_.set(ACCUMULATE_BIT, 1);
  energy_limit     = -1.0;
  kvector_total = -1;
}

}
