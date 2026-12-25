

#include "ElectronPlacer.h"
#include "SpatialSets/ParticleSystemPool.h"
#include "CoreData/AttributeCollection.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Distances/DistanceTableFactory.h"
#include "ParticleCommon/RandomFillerGlobal.h"

namespace simlib
{
using WorkFloatType = MCTraits::WorkFloatType;

ElectronPlacer::ElectronPlacer(ParticleSystemPool& particle_set, const char* attribute_name)
    : CoreElementBase(attribute_name), particlePool(particle_set)
{}

void ElectronPlacer::initSingleIon(const ParticleSystem& ion_set, ParticleSystem& els)
{
  ParticleSystem::ParticleCoordList chi(els.particleCount());
  fillGaussianGlobal(chi);
  WorkFloatType q = std::sqrt(static_cast<WorkFloatType>(els.particleCount())) * 0.5;
  int nel(els.particleCount()), placed_count(0);
  while (nel)
  {
    els.R[placed_count] = ion_set.R[0] + q * chi[placed_count];
    --nel;
    ++placed_count;
  }
}

bool ElectronPlacer::put(xmlNodePtr cur)
{
  std::string target("e"), emitter("i"), use_box_volume("no");
  CoreAttributeSet xml_attributes;
  xml_attributes.add(target, "target");
  xml_attributes.add(emitter, "emitter");
  xml_attributes.add(use_box_volume, "use_volume");
  xml_attributes.put(cur);
  ParticleSystem* els = particlePool.findParticleSet(target);
  if (els == 0)
  {
    run_error_stream() << "No target particle " << target << " exists." << std::endl;
    return false;
  }
  ParticleSystem* ion_pset_ptr = particlePool.findParticleSet(emitter);
  if (ion_pset_ptr == 0)
  {
    run_error_stream() << "No emitter particle " << emitter << " exists." << std::endl;
    return false;
  }

  run_log() << "<init emitter=\"" << emitter << "\" target=\"" << target << "\">" << std::endl;

  if (use_box_volume == "yes")
    initInSubCell(ion_pset_ptr, els);
  else
    initMultiIon(ion_pset_ptr, els);

  fillUniformGlobal(els->spin_moves);
  els->spin_moves *= 2 * M_PI;

  run_log() << "</init>" << std::endl;
  run_log().flush();

  return true;
}

struct UnpairedElectron
{
  int ID;
  WorkFloatType ion_offset;
  inline UnpairedElectron(int id, WorkFloatType bl) : ID(id), ion_offset(bl) {}
};

void ElectronPlacer::initMultiIon(ParticleSystem* ion_pset_ptr, ParticleSystem* els)
{
  if (ion_pset_ptr->particleCount() == 1)
    return initSingleIon(*ion_pset_ptr, *els);

  std::ostream silent_stream(nullptr);
  auto ion_table = buildSelfDistanceTableAA(*ion_pset_ptr, silent_stream);

  const ParticleSystem::ParticleIntList& particleGroupIndex(ion_pset_ptr->SpeciesIndex);
  SpeciesRegistry& ElementSymbol(ion_pset_ptr->speciesRegistry());
  int ion_count = ion_pset_ptr->particleCount();
  std::vector<int> total_charges(ion_count), core_charges(ion_count), valence_charges(ion_count, 0);
  int charge_attr = ElementSymbol.registerAttribute("charge_unit_set");
  for (int iat = 0; iat < ion_count; iat++)
    total_charges[iat] = static_cast<int>(ElementSymbol(charge_attr, particleGroupIndex[iat]));
  WorkFloatType min_spacing = 4.0;
  ParticleSystem::ParticleCoordList chi(els->particleCount());
  fillOnSphere(chi);
  const int up_target = els->last(0);
  const int down_target = els->last((!(els->species_total() > 1) ? (0) : (1))) - els->first(0);
  int chi_draw_index = 0;
  int up_placed = 0, down_placed = up_target;
  std::vector<UnpairedElectron> unpaired_list;
  WorkFloatType sample_coord_min = min_spacing;
  ParticleSystem::ParticlePoint cm;

  SeparationTable::SeparationRow pair_separation(ion_count);
  SeparationTable::ShiftRow pair_displacements(ion_count);
  for (size_t iat = 0; iat < ion_count; iat++)
  {
    cm += ion_pset_ptr->R[iat];
    ion_table->fillSepRow(*ion_pset_ptr, iat, pair_separation, pair_displacements, iat + 1, ion_count);
    for (size_t jat = iat + 1; jat < ion_count; ++jat)
    {
      sample_coord_min = std::min(sample_coord_min, pair_separation[jat]);
    }
    WorkFloatType sep = sample_coord_min * 0.4;
    int v2       = total_charges[iat] / 2;
    if (total_charges[iat] > v2 * 2)
    {
      unpaired_list.push_back(UnpairedElectron(iat, sep));
    }
    const auto& ion_center = ion_pset_ptr->R[iat];
    for (int k = 0; k < v2; k++)
    {
      if (up_placed < up_target)
        els->R[up_placed++] = ion_center + sep * chi[chi_draw_index++];
      if (down_placed < down_target)
        els->R[down_placed++] = ion_center + sep * chi[chi_draw_index++];
    }
  }

  std::vector<UnpairedElectron>::iterator it(unpaired_list.begin());
  std::vector<UnpairedElectron>::iterator term_stop_iter(unpaired_list.end());
  while (it != term_stop_iter && up_placed != up_target && down_placed != down_target)
  {
    if (up_placed < up_target)
    {
      els->R[up_placed++] = ion_pset_ptr->R[(*it).ID] + (*it).ion_offset * chi[chi_draw_index++];
      ++it;
    }
    if (down_placed < down_target && it != term_stop_iter)
    {
      els->R[down_placed++] = ion_pset_ptr->R[(*it).ID] + (*it).ion_offset * chi[chi_draw_index++];
      ++it;
    }
  }

  WorkFloatType inv_count = 1.0 / static_cast<WorkFloatType>(ion_count);
  WorkFloatType sep   = sample_coord_min * 2;
  cm             = inv_count * cm;
  if (up_placed < up_target)
    while (up_placed < up_target)
      els->R[up_placed++] = cm + sep * chi[chi_draw_index++];
  if (down_placed < down_target)
    while (down_placed < down_target)
      els->R[down_placed++] = cm + sep * chi[chi_draw_index++];

  if (chi_draw_index != chi.size())
    throw std::runtime_error("initMultiIon unexpected random ordinal consumption. Please summary a bug!");

  if (els->cellLattice().periodicity_kind != CELL_NONPERIODIC)
  {
    els->R.setInputUnit(CoordFrame::Euclidean);
    els->enforceBoundary(els->R);
    els->update(false);
  }
}

template<typename T>
inline FixedVector<T, 3> lower_bound(const FixedVector<T, 3>& a, const FixedVector<T, 3>& b)
{ return FixedVector<T, 3>(std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2])); }

template<typename T>
inline FixedVector<T, 3> upper_bound(const FixedVector<T, 3>& a, const FixedVector<T, 3>& b)
{ return FixedVector<T, 3>(std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])); }

void ElectronPlacer::initInSubCell(ParticleSystem* ion_pset_ptr, ParticleSystem* els)
{
  FixedVector<WorkFloatType, CORE_DIM> start(1.0);
  FixedVector<WorkFloatType, CORE_DIM> end(0.0);

  ParticleSystem::ParticleCoordList Ru(ion_pset_ptr->particleCount());
  Ru.setInputUnit(CoordFrame::PeriodicCell);
  ion_pset_ptr->enforceBoundary(ion_pset_ptr->R, Ru);

  for (int iat = 0; iat < Ru.size(); iat++)
  {
    start = lower_bound(Ru[iat], start);
    end   = upper_bound(Ru[iat], end);
  }

  FixedVector<WorkFloatType, CORE_DIM> shift;
  FullTensor<WorkFloatType, CORE_DIM> sub_box(ion_pset_ptr->cellLattice().R);

  WorkFloatType buffer = 2.0;
  for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
  {
    {
      WorkFloatType buffer_frac = buffer * ion_pset_ptr->cellLattice().inv_axis_length[cart_axis];
      start[cart_axis]       = std::max((WorkFloatType)0.0, (start[cart_axis] - buffer_frac));
      end[cart_axis]         = std::min((WorkFloatType)1.0, (end[cart_axis] + buffer_frac));
      if (end[cart_axis] - start[cart_axis] < buffer_frac)
      {
        start[cart_axis] = std::max(0.0, start[cart_axis] - buffer_frac / 2.0);
        end[cart_axis]   = std::min(1.0, end[cart_axis] + buffer_frac / 2.0);
      }

      shift[cart_axis]        = start[cart_axis] * ion_pset_ptr->cellLattice().extents[cart_axis];
      sub_box(cart_axis, cart_axis) = (end[cart_axis] - start[cart_axis]) * ion_pset_ptr->cellLattice().extents[cart_axis];
    }
  }

  PeriodicCell sub_lattice(ion_pset_ptr->cellLattice());
  sub_lattice.set(sub_box);

  run_log() << "  ElectronPlacer::initInSubCell " << std::endl;
  run_log() << "  Effective Lattice shifted by  " << shift << std::endl;
  run_log() << sub_box << std::endl;

  Ru.resize(els->particleCount());
  fillUniformGlobal(Ru);
  for (int iat = 0; iat < Ru.size(); ++iat)
    els->R[iat] = sub_lattice.toEuclidean(Ru[iat]) + shift;
  els->R.setInputUnit(CoordFrame::Euclidean);
}

void ElectronPlacer::reset() {}

bool ElectronPlacer::put(std::istream& is) { return true; }

bool ElectronPlacer::get(std::ostream& os) const { return true; }
}
