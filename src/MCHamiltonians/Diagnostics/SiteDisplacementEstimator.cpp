
#include "SiteDisplacementEstimator.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
SiteDisplacementEstimator::SiteDisplacementEstimator(ParticleSystem& P,
                                                     const ParticleSystem& sP,
                                                     const std::string& target_species_in,
                                                     const std::string& source_species_in)
    : species_registry(P.speciesRegistry()),
      source_species_set(sP.speciesRegistry()),
      source_set_ref(sP),
      target_group_name(target_species_in),
      source_group_name(source_species_in),
      collectables_enabled(false),
      per_axis_enabled(false),
      distance_table_index_(P.attachDistTable(sP))
{
  int source_species_index = source_species_set.speciesIndexOf(source_group_name);
  site_count          = source_set_ref.last(source_species_index) - source_set_ref.first(source_species_index);
  int target_species_index = species_registry.speciesIndexOf(target_group_name);
  int target_particle_total       = P.last(target_species_index) - P.first(target_species_index);
  if (target_particle_total != site_count)
  {
    run_log() << "number of target total_particle_count = " << target_particle_total << std::endl;
    run_log() << "number of emitter total_particle_count = " << site_count << std::endl;
    RUN_ABORT("nsource != evaluation_point_total in SiteDisplacementEstimator");
  }
}

std::unique_ptr<HamiltonianTerm> SiteDisplacementEstimator::makeReplica(ParticleSystem& qp) const
{
  std::unique_ptr<SiteDisplacementEstimator> copied_instance =
      std::make_unique<SiteDisplacementEstimator>(qp, source_set_ref, target_group_name, source_group_name);
  copied_instance->put(input_element);
  return copied_instance;
}

bool SiteDisplacementEstimator::put(xmlNodePtr cur)
{
  input_element             = cur;
  std::string h5_switch = "no";
  std::string per_axis_flag  = "no";
  CoreAttributeSet attrib;
  attrib.add(h5_switch, "hdf5");
  attrib.add(per_axis_flag, "per_axis_enabled");
  attrib.put(cur);

  if (h5_switch == "yes")
  {
    collectables_enabled = true;
  }
  else if (h5_switch == "no")
  {
    collectables_enabled = false;
  }
  else
  {
    RUN_ABORT("SiteDisplacementEstimator::put() - Please choose \"yes\" or \"no\" for hdf5 flag");
  }
  if (collectables_enabled)
  {
    move_scheme_.set(ACCUMULATE_BIT, 1);
  }

  if (per_axis_flag == "yes")
  {
    per_axis_enabled = true;
    axis_square_sums.resize(CORE_DIM);
  }
  else if (per_axis_flag == "no")
  {
    per_axis_enabled = false;
  }
  else
  {
    RUN_ABORT("SiteDisplacementEstimator::put() - Please choose \"yes\" or \"no\" for per_axis_enabled flag");
  }

  return true;
}

bool SiteDisplacementEstimator::get(std::ostream& os) const
{
  os << "SiteDisplacementEstimator: " << tally_label_ << "sim_cell = " << source_set_ref.displayName();
  return true;
}

SiteDisplacementEstimator::Result_t SiteDisplacementEstimator::tally_walker_energies(ParticleSystem& P)
{
  stored_value_ = 0.0;
  std::fill(axis_square_sums.begin(), axis_square_sums.end(), 0.0);

  WorkFloatType wgt        = bound_walker_->BranchWeight;
  const auto& dist_table_ref = P.getCrossDistTable(distance_table_index_);

  WorkFloatType r, r2;
  PointVec dr;

  int site_index(0);
  int match_index(-1);
  for (int iat = 0; iat < source_set_ref.particleCount(); iat++)
  {
    if (source_species_set.speciesLabelList[source_set_ref.SpeciesIndex[iat]] == source_group_name)
    {
      for (int jat = match_index + 1; jat < P.particleCount(); jat++)
      {
        if (species_registry.speciesLabelList[P.SpeciesIndex[jat]] == target_group_name)
        {
          r  = dist_table_ref.distanceRowAt(jat)[iat];
          r2 = r * r;
          stored_value_ += r2;

          if (collectables_enabled & !per_axis_enabled)
          {
            P.CollectedValues[collectable_base_index + site_index] = wgt * r2;
          }

          if (per_axis_enabled)
          {
            dr = dist_table_ref.getShiftRow(jat)[iat];
            for (int dir_index = 0; dir_index < CORE_DIM; dir_index++)
            {
              WorkFloatType disp_sq = dr[dir_index] * dr[dir_index];
              axis_square_sums[dir_index] += disp_sq;
              if (collectables_enabled)
              {
                P.CollectedValues[collectable_base_index + site_index * CORE_DIM + dir_index] = wgt * disp_sq;
              }
            }
          }

          match_index = jat;
          break;
        }
      }
      site_index += 1;
    }
  }

  if (site_index != site_count)
  {
    run_log() << "site_count = " << site_count << " nsites = " << site_index << std::endl;
    RUN_ABORT("Mismatch in LatticeDeivationEstimator.");
  }

  stored_value_ /= site_count;
  if (per_axis_enabled)
  {
    for (int dir_index = 0; dir_index < CORE_DIM; dir_index++)
    {
      axis_square_sums[dir_index] /= site_count;
    }
  }

  return stored_value_;
}

void SiteDisplacementEstimator::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  if (per_axis_enabled)
  {
    property_slot_ = plist.size();
    for (int dir_index = 0; dir_index < CORE_DIM; dir_index++)
    {
      std::stringstream ss;
      ss << dir_index;
      plist.add(tally_label_ + "_dir" + ss.str());
    }
  }
  else
  {
    property_slot_ = plist.add(tally_label_);
  }

  if (collectables_enabled)
  {
    collectable_base_index = estimator_buffer.size();
    std::vector<WorkFloatType> tmp;
    if (per_axis_enabled)
    {
      tmp.resize(site_count * CORE_DIM);
    }
    else
    {
      tmp.resize(site_count);
    }
    estimator_buffer.add(tmp.begin(), tmp.end());
  }
}

void SiteDisplacementEstimator::writeObservableValues(PropertyRecord& plist)
{
  if (per_axis_enabled)
  {
    copy(axis_square_sums.begin(), axis_square_sums.end(), plist.begin() + property_slot_);
  }
  else
  {
    plist[property_slot_] = stored_value_;
  }
}

void SiteDisplacementEstimator::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  if (!collectables_enabled)
    return;

  std::vector<int> ndim(1, site_count);
  if (per_axis_enabled)
  {
    ndim[0] = site_count * CORE_DIM;
  }

  obs_schema.emplace_back(h5io_group_path{tally_label_});
  auto& h5o = obs_schema.back();
  h5o.set_shape(ndim, collectable_base_index);
}


}
