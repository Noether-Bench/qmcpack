

#include "HermiteSetBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetInputInfo.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/text_helpers.h"
#include "CPU/math.hpp"

namespace simlib
{
HermiteSetBuilder::HermiteSetBuilder(ParticleSystem& P, MpiContext& comm) : OrbitalSetBuilder("SHO", comm, "HermiteSetBuilder"), Ps(P)
{
  is_legacy = false;
  run_log() << "Constructing HermiteSetBuilder" << std::endl;
  reset();
}


HermiteSetBuilder::~HermiteSetBuilder() = default;


std::unique_ptr<ORBITALSet> HermiteSetBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  RUN_ABORT("HermiteSetBuilder::createOrbitalSetFromXML  HermiteSetBuilder should not use is_legacy interface");

  run_log() << "HermiteSetBuilder::createSHOSet(xml) " << std::endl;

  OrbitalSetInputInfo input(cur);

  return createOrbitalSet(cur, input);
}


std::unique_ptr<ORBITALSet> HermiteSetBuilder::createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& input)
{
  run_log() << "HermiteSetBuilder::createSHOSet(multi_index) " << std::endl;

  using std::ceil;
  using std::sqrt;

  reset();

  std::string orbital_name = "sho";
  CoreAttributeSet attrib;
  attrib.add(orbital_name, "name");
  attrib.add(orbital_name, "id");
  attrib.add(mass_unit_set, "mass_unit_set");
  attrib.add(energy_unit_set, "energy_unit_set");
  attrib.add(energy_unit_set, "frequency");
  attrib.add(length, "length");
  attrib.add(trap_center, "trap_center");
  attrib.add(determinant_state_total, "size");
  attrib.put(cur);

  if (energy_unit_set < 0.0)
    energy_unit_set = 1.0;
  if (mass_unit_set < 0.0 && length < 0.0)
    length = 1.0;
  if (mass_unit_set < 0.0)
    mass_unit_set = 1.0 / (energy_unit_set * length * length);
  else if (length < 0.0)
    length = 1.0 / sqrt(mass_unit_set * energy_unit_set);

  int index_upper_bound = -1;
  if (input.has_index_data)
    index_upper_bound = std::max(index_upper_bound, input.top_index());
  if (input.has_energy_data)
  {
    index_upper_bound = std::max(index_upper_bound, (int)ceil(input.energy_ceiling() / energy_unit_set));
  }
  if (index_upper_bound < 0)
    RUN_ABORT("HermiteSetBuilder::Initialize\n  invalid basis size");
  grow_basis(index_upper_bound);

  index_list_t& multi_index = input.select_state_indices(orbital_info_store);
  std::vector<HermiteState*> hermite_states;
  for (int i = 0; i < multi_index.size(); ++i)
    hermite_states.push_back(basis_table[multi_index[i]]);

  auto sho = std::make_unique<HermiteSet>(orbital_name, length, trap_center, hermite_states);

  sho->print_report("  ");

  return sho;
}


void HermiteSetBuilder::reset()
{
  determinant_state_total = 0;
  mass_unit_set    = -1.0;
  energy_unit_set  = -1.0;
  length  = -1.0;
  trap_center  = 0.0;
}


void HermiteSetBuilder::print_report(const std::string& pad)
{
  run_log() << pad << "HermiteSetBuilder summary" << std::endl;
  run_log() << pad << "  num_dims = " << DIM << std::endl;
  run_log() << pad << "  mass_unit_set      = " << mass_unit_set << std::endl;
  run_log() << pad << "  frequency = " << energy_unit_set << std::endl;
  run_log() << pad << "  energy_unit_set    = " << energy_unit_set << std::endl;
  run_log() << pad << "  length    = " << length << std::endl;
  run_log() << pad << "  trap_center    = " << trap_center << std::endl;
  run_log() << pad << "  determinant_state_total   = " << determinant_state_total << std::endl;
  run_log() << pad << "  upper_index      = " << upper_index << std::endl;
  run_log() << pad << "  index_strides  = " << index_strides << std::endl;
  run_log() << pad << "  # basis orbital_info_store = " << basis_table.size() << std::endl;
  run_log() << pad << "  basis_table" << std::endl;
  for (int s = 0; s < basis_table.size(); ++s)
    basis_table[s]->print_report(pad + "  " + int_to_text(s) + " ");
  run_log() << pad << "end HermiteSetBuilder summary" << std::endl;
  run_log().flush();
}


void HermiteSetBuilder::grow_basis(int index_upper_bound)
{
  using std::ceil;
  using std::exp;
  using std::log;
  using std::sort;
  using std::sqrt;

  int states_to_add = index_upper_bound - basis_table.size() + 1;
  if (states_to_add > 0)
  {
    WorkFloatType N = index_upper_bound + 1;
    if (DIM == 1)
      upper_index = index_upper_bound;
    else if (DIM == 2)
      upper_index = ceil(.5 * sqrt(8. * N + 1.) - 1.5);
    else if (DIM == 3)
    {
      WorkFloatType f = exp(1.0 / 3.0 * log(81. * N + 3. * sqrt(729. * N * N - 3.)));
      upper_index       = ceil(f / 3. + 1. / f - 2.);
    }
    else
      RUN_ABORT("HermiteSetBuilder::grow_basis  dimensions other than 1, 2, or 3 are not supported");
    int ndim          = upper_index + 1;
    index_strides[DIM - 1] = 1;
    for (int d = DIM - 2; d > -1; --d)
      index_strides[d] = index_strides[d + 1] * ndim;
    int s    = 0;
    int component_total = pow(ndim, DIM);
    FixedVector<int, DIM> level_tuple;
    for (int m = 0; m < component_total; ++m)
    {
      int n    = 0;
      int residual_index = m;
      for (int d = 0; d < DIM; ++d)
      {
        int i = residual_index / index_strides[d];
        residual_index -= i * index_strides[d];
        level_tuple[d] = i;
        n += i;
      }
      if (n <= upper_index)
      {
        HermiteState* st;
        if (s < basis_table.size())
          st = basis_table[s];
        else
        {
          st = new HermiteState();
          basis_table.add(st);
        }
        WorkFloatType e = energy_unit_set * (n + .5 * DIM);
        st->set(level_tuple, e);
        s++;
      }
    }
    basis_table.sort_by_energy(1e-6, true);
  }

  for (int i = 0; i < basis_table.size(); ++i)
  {
    HermiteState& state                     = *basis_table[i];
    const FixedVector<int, DIM>& level_tuple = state.level_indices;
    int n                               = 0;
    for (int d = 0; d < DIM; ++d)
      n += level_tuple[d];
    state.energy_unit_set = energy_unit_set * (n + .5 * DIM);
  }

  reset_state_info(0);
  orbital_info_store[0]->endOptimization(basis_table.orbital_info_store);

  if (basis_table.size() <= index_upper_bound)
    RUN_ABORT("HermiteSetBuilder::grow_basis  failed to make enough states");
}

}
