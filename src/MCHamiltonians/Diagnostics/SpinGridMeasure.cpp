

#include "SpinGridMeasure.h"
#include "CoreData/AttributeCollection.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"

namespace simlib
{
SpinGridMeasure::SpinGridMeasure(ParticleSystem& P)
{
  SpeciesRegistry& species_info = P.speciesRegistry();
  num_species_held            = species_info.size();
  for (int s = 0; s < num_species_held; ++s)
    species_counts.push_back(P.species_population(s));
  for (int s = 0; s < num_species_held; ++s)
    species_tag_list.push_back(species_info.speciesLabelList[s]);
  reset();

  bool is_open_bc = (P.cellLattice().periodicity_kind == CELL_NONPERIODIC);
  if (is_open_bc)
  {
    RUN_ABORT("SpinGridMeasure is not implemented for open boundary conditions at present\n  please contact the developers "
              "if you need this feature");
  }

  TargetParticles = &P;
}


std::unique_ptr<HamiltonianTerm> SpinGridMeasure::makeReplica(ParticleSystem& P) const
{
  return std::make_unique<SpinGridMeasure>(*this);
}


bool SpinGridMeasure::put(xmlNodePtr cur)
{
  using std::ceil;
  using std::sqrt;
  reset();
  std::string report_flag = "no";
  CoreAttributeSet attrib;
  attrib.add(tally_label_, "name");
  attrib.add(report_flag, "print_report");
  attrib.put(cur);

  bool dr_given     = false;
  bool grid_given   = false;
  bool center_given = false;
  bool corner_given = false;
  bool cell_given   = false;

  PointVec dr;
  PointVec trap_center;
  FullTensor<WorkFloatType, DIM> cell_tensor;

  int test_trials = 0;

  xmlNodePtr xml_element_node = cur->xmlChildrenNode;
  while (xml_element_node != NULL)
  {
    std::string node_tag((const char*)xml_element_node->name);
    if (node_tag == "run_option")
    {
      const std::string name(readAttrString(xml_element_node, "name"));
      if (name == "dr")
      {
        dr_given = true;
        loadArrayContent(dr, xml_element_node);
      }
      else if (name == "bin_counts")
      {
        grid_given = true;
        loadArrayContent(bin_counts, xml_element_node);
      }
      else if (name == "box_origin")
      {
        corner_given = true;
        loadArrayContent(box_origin, xml_element_node);
      }
      else if (name == "trap_center")
      {
        center_given = true;
        loadArrayContent(trap_center, xml_element_node);
      }
      else if (name == "unit_cell")
      {
        cell_given = true;
        loadArrayContent(cell_tensor, xml_element_node);
      }
      else if (name == "test_trials")
        loadArrayContent(test_trials, xml_element_node);
    }
    xml_element_node = xml_element_node->next;
  }

  if (dr_given && grid_given)
    RUN_ABORT("SpinGridMeasure::put  dr and grid are provided, this is ambiguous");
  if (!dr_given && !grid_given)
    RUN_ABORT("SpinGridMeasure::put  must provide dr or grid");

  if (corner_given && center_given)
    RUN_ABORT("SpinGridMeasure::put  corner and center are provided, this is ambiguous");
  if (cell_given)
  {
    unit_cell.set(cell_tensor);
    if (!corner_given && !center_given)
      RUN_ABORT("SpinGridMeasure::put  must provide corner or center");
  }
  else
    unit_cell = TargetParticles->cellLattice();

  if (center_given)
    box_origin = trap_center - unit_cell.cell_center;

  if (dr_given)
    for (int d = 0; d < DIM; ++d)
      bin_counts[d] = (int)ceil(sqrt(dot(unit_cell.Rv[d], unit_cell.Rv[d])) / dr[d]);

  total_points = 1;
  for (int d = 0; d < DIM; ++d)
    total_points *= bin_counts[d];
  index_multipliers[0] = total_points / bin_counts[0];
  for (int d = 1; d < DIM; ++d)
    index_multipliers[d] = index_multipliers[d - 1] / bin_counts[d];

  if (report_flag == "yes")
    print_report("  ");
  if (test_trials > 0)
    test(test_trials, *TargetParticles);

  return true;
}


void SpinGridMeasure::print_report(const std::string& pad)
{
  run_log() << pad << "SpinGridMeasure summary" << std::endl;
  run_log() << pad << "  dim     = " << DIM << std::endl;
  run_log() << pad << "  total_points = " << total_points << std::endl;
  run_log() << pad << "  bin_counts    = " << bin_counts << std::endl;
  run_log() << pad << "  index_multipliers   = " << index_multipliers << std::endl;
  run_log() << pad << "  box_origin  = " << box_origin << std::endl;
  run_log() << pad << "  trap_center  = " << box_origin + unit_cell.cell_center << std::endl;
  run_log() << pad << "  unit_cell " << std::endl;
  for (int d = 0; d < DIM; ++d)
    run_log() << pad << "    " << d << " " << unit_cell.Rv[d] << std::endl;
  run_log() << pad << "  end cell " << std::endl;
  run_log() << pad << "  num_species_held = " << num_species_held << std::endl;
  for (int s = 0; s < num_species_held; ++s)
    run_log() << pad << "    species_info[" << s << "]"
              << " = " << species_tag_list[s] << " " << species_counts[s] << std::endl;
  run_log() << pad << "end SpinGridMeasure summary" << std::endl;
}


void SpinGridMeasure::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = estimator_buffer.current();
  std::vector<WorkFloatType> tmp(num_species_held * total_points);
  estimator_buffer.add(tmp.begin(), tmp.end());
}


void SpinGridMeasure::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  std::vector<int> ng(1);
  ng[0] = total_points;

  h5io_group_path h5_group_path{tally_label_};
  for (int s = 0; s < num_species_held; ++s)
  {
    obs_schema.emplace_back(h5_group_path / species_tag_list[s]);
    auto& oh = obs_schema.back();
    oh.set_shape(ng, property_slot_ + s * total_points);
  }
}


SpinGridMeasure::Result_t SpinGridMeasure::tally_walker_energies(ParticleSystem& P)
{
  WorkFloatType w = bound_walker_->BranchWeight;
  int p      = 0;
  int offset = property_slot_;
  for (int s = 0; s < num_species_held; ++s, offset += total_points)
    for (int ps = 0; ps < species_counts[s]; ++ps, ++p)
    {
      PointVec u = unit_cell.toLattice(P.R[p] - box_origin);
      int point = offset;
      for (int d = 0; d < DIM; ++d)
        point += index_multipliers[d] * ((int)(bin_counts[d] * (u[d] - std::floor(u[d]))));
      P.CollectedValues[point] += w;
    }
  return 0.0;
}


void SpinGridMeasure::reset()
{
  tally_label_ = "SpinGridMeasure";
  move_scheme_.set(ACCUMULATE_BIT, 1);
  box_origin = 0.0;
}


SpinGridMeasure::Result_t SpinGridMeasure::evaluateTrialPass(ParticleSystem& P, int& lo_index, int& hi_index)
{
  int p      = 0;
  int offset = 0;
  for (int s = 0; s < num_species_held; ++s, offset += total_points)
    for (int ps = 0; ps < species_counts[s]; ++ps, ++p)
    {
      PointVec u   = unit_cell.toLattice(P.R[p] - box_origin);
      auto in_cell = true;
      for (int d = 0; d < DIM; ++d)
        in_cell &= u[d] > 0.0 && u[d] < 1.0;
      if (in_cell)
      {
        int point = offset;
        for (int d = 0; d < DIM; ++d)
          point += index_multipliers[d] * ((int)(u[d] * bin_counts[d]));
        lo_index = std::min(lo_index, point - offset);
        hi_index = std::max(hi_index, point - offset);
      }
    }
  run_log() << "    lo_index = " << lo_index << " hi_index = " << hi_index << " total_points = " << total_points << std::endl;
  return 0.0;
}


void SpinGridMeasure::test(int num_trials, ParticleSystem& P)
{
  run_log() << "  SpinGridMeasure test" << std::endl;
  DefaultRng rng;
  int total_particle_count = P.particleCount();
  int lo_index      = std::numeric_limits<int>::max();
  int hi_index      = std::numeric_limits<int>::min();
  for (int m = 0; m < num_trials; ++m)
  {
    for (int p = 0; p < total_particle_count; ++p)
    {
      PointVec u;
      for (int d = 0; d < DIM; ++d)
        u[d] = rng();
      P.R[p] = P.cellLattice().toEuclidean(u);
    }
    evaluateTrialPass(P, lo_index, hi_index);
  }
  run_log() << "  end SpinGridMeasure test" << std::endl;
  RUN_ABORT("SpinGridMeasure::test  test finished");
}

}
