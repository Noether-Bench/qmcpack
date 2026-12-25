

#include "PairDistEstimator.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/WordTokenizer.h"
#include <set>

namespace simlib
{
PairDistEstimator::PairDistEstimator(ParticleSystem& electron_particle_ref, std::string& source_spec)
    : MaxDist(10.),
      NodeSpacing(0.5),
      species_tally(2),
      same_set_table_(electron_particle_ref.attachDistTable(electron_particle_ref, DistTableMode::NO_MODES))
{
  move_scheme_.set(ACCUMULATE_BIT, 1);
  species_tally = electron_particle_ref.species_total();
  species_pop.resize(species_tally, 0);
  for (int i = 0; i < species_tally; i++)
    species_pop[i] = electron_particle_ref.last(i) - electron_particle_ref.first(i);
  N_e = electron_particle_ref.particleCount();

  if (electron_particle_ref.cellLattice().periodicity_kind)
  {
    MaxDist   = electron_particle_ref.cellLattice().equal_volume_radius;
    CellMeasure = electron_particle_ref.cellLattice().CellMeasure;
  }
  else
    CellMeasure = 1.0;
  BinCount  = static_cast<int>(MaxDist / NodeSpacing);
  NodeSpacing    = MaxDist / static_cast<WorkFloatType>(BinCount);
  StepInv = 1.0 / NodeSpacing;
  std::map<int, int> pair_to_index;
  int species_pair_total = 0;
  for (int i = 0; i < species_tally; ++i)
    for (int j = i; j < species_tally; ++j)
    {
      std::ostringstream os;
      os << "gofr_" << electron_particle_ref.displayName() << "_" << i << "_" << j;
      radial_label_prefixes.push_back(os.str());
      pair_to_index[i * species_tally + j] = species_pair_total;
      ++species_pair_total;
    }

  std::vector<std::string> src_tokens, uniq_origins;
  const int table_count = electron_particle_ref.countDistTables();
  for (int k = 0; k < table_count; ++k)
    if (electron_particle_ref.displayName() != electron_particle_ref.distanceTableFor(k).get_source_particles().displayName())
      uniq_origins.push_back(electron_particle_ref.distanceTableFor(k).get_source_particles().displayName());
  splitWords(source_spec.c_str(), src_tokens);
  std::set<int> sorted_other_ids;
  for (int i = 0; i < src_tokens.size(); ++i)
  {
    int k = 0;
    while (k < uniq_origins.size())
    {
      if (src_tokens[i] == uniq_origins[k])
      {
        sorted_other_ids.insert(k + 1);
        break;
      }
      ++k;
    }
  }
  cross_table_ids.resize(sorted_other_ids.size());
  cross_table_offsets.resize(sorted_other_ids.size());
  copy(sorted_other_ids.begin(), sorted_other_ids.end(), cross_table_ids.begin());
  int table_offset = radial_label_prefixes.size();
  for (int k = 0; k < cross_table_ids.size(); ++k)
  {
    const SeparationTable& t(electron_particle_ref.distanceTableFor(cross_table_ids[k]));
    run_log() << "  GOFR for " << t.displayName() << " starts at " << table_offset << std::endl;
    cross_table_offsets[k] = table_offset;
    const SpeciesRegistry& species_info(t.get_source_particles().speciesRegistry());
    int ng = species_info.size();
    for (int i = 0; i < ng; ++i)
    {
      std::ostringstream os;
      os << "gofr_" << t.displayName() << "_" << species_info.speciesLabelList[i];
      radial_label_prefixes.push_back(os.str());
    }
    table_offset += ng;
  }
}

static int make_pair_index(const int ig, const int jg, const int ns)
{
  if (jg < ig)
    return ns * (ns - 1) / 2 - (ns - jg) * (ns - jg - 1) / 2 + ig;
  else
    return ns * (ns - 1) / 2 - (ns - ig) * (ns - ig - 1) / 2 + jg;
}

PairDistEstimator::Result_t PairDistEstimator::tally_walker_energies(ParticleSystem& P)
{
  PooledValues& estimator_buffer(P.CollectedValues);
  const auto& dii(P.getSelfDistTable(same_set_table_));
  SeparationTable::SeparationRow pair_separation(dii.atom_list());
  SeparationTable::ShiftRow pair_displacements(dii.atom_list());
  for (int iat = 1; iat < dii.atom_list(); ++iat)
  {
    dii.fillSepRow(P, iat, pair_separation, pair_displacements, 0, iat);
    const int ig = P.SpeciesIndex[iat];
    for (int j = 0; j < iat; ++j)
    {
      const WorkFloatType r = pair_separation[j];
      if (r < MaxDist)
      {
        const int loc     = static_cast<int>(StepInv * r);
        const int jg      = P.SpeciesIndex[j];
        const int pair_index = make_pair_index(ig, jg, species_tally);
        estimator_buffer[pair_index * BinCount + loc + property_slot_] += bin_normalization(pair_index + 1, loc);
      }
    }
  }
  for (int k = 0; k < cross_table_ids.size(); ++k)
  {
    const auto& d1(P.getCrossDistTable(cross_table_ids[k]));
    const ParticleSystem::ParticleIntList& gid(d1.get_source_particles().SpeciesIndex);
    int group_offset        = cross_table_offsets[k];
    WorkFloatType inv_center_count = 1.0 / d1.atom_list();
    for (int iat = 0; iat < d1.targets(); ++iat)
    {
      const auto& pair_separation = d1.distanceRowAt(iat);
      for (int j = 0; j < d1.atom_list(); ++j)
      {
        const WorkFloatType r = pair_separation[j];
        if (r < MaxDist)
        {
          int table_offset = (gid[j] + group_offset) * BinCount;
          int loc  = static_cast<int>(StepInv * r);
          estimator_buffer[table_offset + loc + property_slot_] += bin_normalization(0, loc) * inv_center_count;
        }
      }
    }
  }
  return 0.0;
}

std::unique_ptr<HamiltonianTerm> PairDistEstimator::makeReplica(ParticleSystem& P) const
{
  return std::make_unique<PairDistEstimator>(*this);
}

void PairDistEstimator::init_normalization()
{
  const WorkFloatType pair_channel_total = species_tally * (species_tally - 1) / 2 + species_tally + 1;
  bin_normalization.resize(pair_channel_total, BinCount);

  WorkFloatType r                 = 0.;
  const WorkFloatType four_pi_third        = 4. / 3 * M_PI;
  const WorkFloatType all_pair_count = N_e * (N_e - 1) / 2;
  for (int i = 0; i < BinCount; i++)
  {
    r = static_cast<WorkFloatType>(i) * NodeSpacing;

    WorkFloatType rho = all_pair_count / CellMeasure;

    WorkFloatType shell_measure = four_pi_third * (std::pow(r + NodeSpacing, 3) - std::pow(r, 3));

    WorkFloatType nid      = rho * shell_measure;
    bin_normalization(0, i) = 1. / nid;
    int slot_index(1);

    for (int m = 0; m < species_tally; m++)
    {
      const WorkFloatType nm = species_pop[m];
      for (int n = m; n < species_tally; n++)
      {
        const WorkFloatType nn     = species_pop[n];
        const WorkFloatType species_pair_total = ((!(m == n) ? ((nn * nm)) : ((nn * (nn - 1) / 2.))));
        rho                   = species_pair_total / CellMeasure;
        nid                   = rho * shell_measure;
        bin_normalization(slot_index, i)  = 1. / nid;
        slot_index++;
      }
    }
  }

}

void PairDistEstimator::resize(int nbins)
{
  BinCount = nbins;
  bin_normalization.resize((species_tally * species_tally - species_tally) / 2 + species_tally + 1, BinCount);
  WorkFloatType r  = NodeSpacing * 0.5;
  WorkFloatType pf = CellMeasure * StepInv / (4 * M_PI);
  for (int i = 0; i < BinCount; ++i, r += NodeSpacing)
  {
    WorkFloatType rm2      = pf / r / r;
    bin_normalization(0, i) = rm2 / N_e;
    int slot_index(1);
    for (int m(0); m < species_tally; m++)
      for (int n(m); n < species_tally; n++, slot_index++)
        bin_normalization(slot_index, i) = rm2 * species_pop[n] * species_pop[m];
  }
}

void PairDistEstimator::declareGridOutputs(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const
{
  std::vector<int> single_dim_shape(1, BinCount);
  int offset = property_slot_;
  for (int i = 0; i < radial_label_prefixes.size(); ++i)
  {
    observable_handles.emplace_back(h5io_group_path{radial_label_prefixes[i]});
    auto& h5o = observable_handles.back();
    h5o.set_shape(single_dim_shape, offset);
    h5o.appendProperty(const_cast<WorkFloatType&>(NodeSpacing), "delta", file);
    h5o.appendProperty(const_cast<WorkFloatType&>(MaxDist), "min_spacing", file);
    offset += BinCount;
  }
}

void PairDistEstimator::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = estimator_buffer.size();
  std::vector<WorkFloatType> g(radial_label_prefixes.size() * BinCount, 0);
  estimator_buffer.add(g.begin(), g.end());
}

void PairDistEstimator::writeObservableValues(PropertyRecord& plist)
{
}

void PairDistEstimator::writeParticleValues(PropertyRecord& plist, int offset)
{
}

bool PairDistEstimator::put(xmlNodePtr cur)
{
  int nbins = (int)std::ceil(MaxDist * StepInv);
  CoreAttributeSet attrib;
  attrib.add(nbins, "histogram_bins");
  attrib.add(MaxDist, "outermost_radius");
  attrib.add(NodeSpacing, "dr");
  attrib.put(cur);
  NodeSpacing    = MaxDist / static_cast<WorkFloatType>(nbins);
  StepInv = 1.0 / NodeSpacing;
  BinCount  = nbins;

  init_normalization();
  print_report();

  return true;
}

void PairDistEstimator::print_report()
{
  run_log() << "PairDistEstimator summary" << std::endl;
  run_log() << "  species_tally = " << species_tally << std::endl;
  run_log() << "  CellMeasure      = " << CellMeasure << std::endl;
  run_log() << "  MaxDist        = " << MaxDist << std::endl;
  run_log() << "  BinCount     = " << BinCount << std::endl;
  run_log() << "  NodeSpacing       = " << NodeSpacing << std::endl;
  run_log() << "  StepInv    = " << StepInv << std::endl;
  run_log() << "end PairDistEstimator summary" << std::endl;
}

bool PairDistEstimator::get(std::ostream& os) const
{
  os << tally_label_ << " dmax=" << MaxDist << std::endl;
  return true;
}
}
