
#include "KSpaceOccupation.h"
#include "CPU/unit_phase.h"
#include "TrialWF.h"

#include <array>
#include <iostream>
#include <numeric>


namespace simlib
{
KSpaceOccupation::KSpaceOccupation(KSpaceOccupationInput&& mdi,
                                           size_t np,
                                           const PointVec& twist_arg,
                                           const PeriodicCell& cell_arg,
                                           DataScope dl)
    : MeasureBase(dl, mdi.get_name(), std::string{KSpaceOccupationInput::type_label}),
      input_settings(std::move(mdi)),
      k_twist(twist_arg),
      sim_cell(cell_arg),
      norm_occupation(1.0 / WorkFloatType(mdi.get_draw_count()))
{
  trial_ratios.resize(np);

  int k_range = 0;
  WorkFloatType min_k_spacing = sim_cell.equal_volume_radius_G * 4.0 * M_PI;
  PointVec recip_lengths;
  for (int i = 0; i < CORE_DIM; i++)
    recip_lengths[i] = 2.0 * M_PI * std::sqrt(dot(sim_cell.Gv[i], sim_cell.Gv[i]));
  WorkFloatType max_cutoff      = input_settings.get_sphere_cutoff();
  auto to_real      = [](auto& real) { return static_cast<WorkFloatType>(real); };
  PointVec axis_cutoffs      = {to_real(input_settings.get_axis_cutoff0()), to_real(input_settings.get_axis_cutoff1()), to_real(input_settings.get_axis_cutoff2())};
  WorkFloatType cutoff_sum = axis_cutoffs[0] + axis_cutoffs[1] + axis_cutoffs[2];
  WorkFloatType sphere_cutoff;
  bool is_spherical_region      = input_settings.get_sphere_cutoff() > 0.0 ? true : false;
  bool per_axis_mode = cutoff_sum > 0.0 ? true : false;
  if (!is_spherical_region && !per_axis_mode)
  {
    max_cutoff   = 2.0 * std::pow(6.0 * M_PI * M_PI * np / sim_cell.CellMeasure, 1.0 / 3);
    is_spherical_region = true;
  }
  sphere_cutoff = max_cutoff;
  for (int i = 0; i < CORE_DIM; i++)
  {
    if (axis_cutoffs[i] > max_cutoff)
      max_cutoff = axis_cutoffs[i];
  }
  k_range = int(max_cutoff / min_k_spacing) + 1;
  WorkFloatType frac_cutoff_sq[CORE_DIM];
  for (int i = 0; i < CORE_DIM; i++)
    frac_cutoff_sq[i] = axis_cutoffs[i] * axis_cutoffs[i] / recip_lengths[i] / recip_lengths[i];
  WorkFloatType sphere_cutoff_sq = sphere_cutoff * sphere_cutoff;
  std::vector<int> k_present0;
  std::vector<int> k_present1;
  std::vector<int> k_present2;
  k_present0.resize(2 * k_range + 1, 0);
  k_present1.resize(2 * k_range + 1, 0);
  k_present2.resize(2 * k_range + 1, 0);
  for (int i = -k_range; i < (k_range + 1); i++)
  {
    for (int j = -k_range; j < (k_range + 1); j++)
    {
      for (int k = -k_range; k < (k_range + 1); k++)
      {
        PointVec k_frac, kpt;
        k_frac[0] = i + k_twist[0];
        k_frac[1] = j + k_twist[1];
        k_frac[2] = k + k_twist[2];
        kpt               = sim_cell.frac_k_to_cart(k_frac);
        bool unassigned = true;
        if (per_axis_mode && k_frac[0] * k_frac[0] <= frac_cutoff_sq[0] && k_frac[1] * k_frac[1] <= frac_cutoff_sq[1] &&
            k_frac[2] * k_frac[2] <= frac_cutoff_sq[2])
        {
          kCartList.push_back(kpt);
          k_present0[k_range + i] = 1;
          k_present1[k_range + j] = 1;
          k_present2[k_range + k] = 1;
          unassigned       = false;
        }
        if (is_spherical_region && unassigned &&
            kpt[0] * kpt[0] + kpt[1] * kpt[1] + kpt[2] * kpt[2] <=
                sphere_cutoff_sq)
        {
          kCartList.push_back(kpt);
        }
      }
    }
  }
  auto countAxisPoints = [&]() {
    std::array<int, 3> axis_counts{0, 0, 0};
    for (int i = 0; i < 2 * k_range + 1; i++)
    {
      axis_counts[0] += k_present0[i];
      axis_counts[1] += k_present1[i];
      axis_counts[2] += k_present2[i];
    }
    return axis_counts;
  };

  run_log() << "\n  KSpaceOccupation named " << estimator_name_ << "\n";
  if (is_spherical_region && !per_axis_mode)
  {
    run_log() << "    Using all k-space points with (kx^2+ky^2+kz^2)^0.5 < " << sphere_cutoff
              << " for Momentum Distribution." << std::endl;
    run_log() << "    Total number of k-anchor_points for Momentum Distribution is " << kCartList.size() << std::endl;
  }
  else if (per_axis_mode && !is_spherical_region)
  {
    const std::array<int, 3> axis_counts = countAxisPoints();
    run_log() << "    Using all k-space points within cut-offs " << input_settings.get_axis_cutoff0() << ", " << input_settings.get_axis_cutoff1()
              << ", " << input_settings.get_axis_cutoff2() << " for Momentum Distribution." << std::endl;
    run_log() << "    Total number of k-anchor_points for Momentum Distribution: " << kCartList.size() << std::endl;
    run_log() << "      Number of grid points in kmax0 direction: " << axis_counts[0] << std::endl;
    run_log() << "      Number of grid points in kmax1 direction: " << axis_counts[1] << std::endl;
    run_log() << "      Number of grid points in kmax2 direction: " << axis_counts[2] << std::endl;
  }
  else
  {
    const std::array<int, 3> axis_counts = countAxisPoints();
    run_log() << "    Using all k-space points with (kx^2+ky^2+kz^2)^0.5 < " << sphere_cutoff << ", and" << std::endl;
    run_log() << "    within the cut-offs " << input_settings.get_axis_cutoff0() << ", " << input_settings.get_axis_cutoff1() << ", "
              << input_settings.get_axis_cutoff2() << " for Momentum Distribution." << std::endl;
    run_log() << "    Total number of k-anchor_points for Momentum Distribution is " << kCartList.size() << std::endl;
    run_log() << "    The number of k-anchor_points within the cut-off hybrid_zone: " << axis_counts[0] * axis_counts[1] * axis_counts[2] << std::endl;
    run_log() << "      Number of grid points in kmax0 direction: " << axis_counts[0] << std::endl;
    run_log() << "      Number of grid points in kmax1 direction: " << axis_counts[1] << std::endl;
    run_log() << "      Number of grid points in kmax2 direction: " << axis_counts[2] << std::endl;
  }
  run_log() << "    Number of draw_total: " << input_settings.get_draw_count() << std::endl;
  run_log() << "    My twist is: " << k_twist[0] << "  " << k_twist[1] << "  " << k_twist[2] << "\n\n";

  momentum_occupation.resize(kCartList.size());
  k_dot_r.resize(kCartList.size());
  auto draw_total = input_settings.get_draw_count();
  virtPos.resize(draw_total);
  k_phasors.resize(kCartList.size());
  sample_phasors.resize(draw_total);
  for (int im = 0; im < draw_total; im++)
    sample_phasors[im].resize(kCartList.size());
  wf_ratios_all.resize(draw_total, trial_ratios.size());

  size_t data_size = momentum_occupation.size();
  storage_.resize(data_size, 0.0);
}

KSpaceOccupation::KSpaceOccupation(const KSpaceOccupation& md, DataScope dl) : KSpaceOccupation(md)
{
  storage_scope_ = dl;
}

void KSpaceOccupation::declareOperatorDatasets(h5io_store& file)
{
  using namespace std::string_literals;
  std::vector<int> ng(1);
  ng[0] = momentum_occupation.size();
  hdf_descriptors_.push_back({{"nofk"s}});
  auto& h5o = hdf_descriptors_.back();
  h5o.set_shape(ng, 0);
  h5o.appendProperty(const_cast<std::vector<PointVec>&>(kCartList), "kpoints", file);
  h5o.appendProperty(const_cast<std::vector<int>&>(kMultiplicity), "kweights", file);
}

void KSpaceOccupation::accumulate(const RefList<LatticeWalker>& walker_list,
                                      const RefList<ParticleSystem>& walker_particle_sets,
                                      const RefList<TrialWF>& trial_wf_refs,
                                      const RefList<MCHamiltonian>& hamiltonian_refs,
                                      RngInterface<FullReal>& rng)
{
  const int nk    = kCartList.size();
  auto draw_total = input_settings.get_draw_count();
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    LatticeWalker& walker      = walker_list[iw];
    ParticleSystem& particle_set      = walker_particle_sets[iw];
    TrialWF& psi = trial_wf_refs[iw];
    WorkFloatType walker_weight        = walker.BranchWeight;

    const int np = particle_set.particleCount();

    accumulated_weight_ += walker_weight;

    for (int s = 0; s < draw_total; ++s)
    {
      PointVec proposal_pos;
      for (int i = 0; i < CORE_DIM; ++i)
        proposal_pos[i] = rng();
      virtPos[s] = sim_cell.toEuclidean(proposal_pos);
      particle_set.proposeVirtualMove(virtPos[s]);
      psi.computeRatiosAllToOne(particle_set, trial_ratios);
      for (int i = 0; i < np; ++i)
        wf_ratios_all[s][i] = trial_ratios[i];

      for (int ik = 0; ik < nk; ++ik)
        k_dot_r[ik] = -dot(kCartList[ik], virtPos[s]);
      eval_unit_phase(nk, k_dot_r.data(), sample_phasors[s].data(0), sample_phasors[s].data(1));
    }

    std::fill_n(momentum_occupation.begin(), nk, WorkFloatType(0));
    for (int i = 0; i < np; ++i)
    {
      for (int ik = 0; ik < nk; ++ik)
        k_dot_r[ik] = dot(kCartList[ik], particle_set.R[i]);
      eval_unit_phase(nk, k_dot_r.data(), k_phasors.data(0), k_phasors.data(1));
      const WorkFloatType* restrict phasor_cos = k_phasors.data(0);
      const WorkFloatType* restrict phasor_sin = k_phasors.data(1);
      WorkFloatType* restrict occupation_row   = momentum_occupation.data();
      for (int s = 0; s < draw_total; ++s)
      {
        const ComplexNum sample_ratio(wf_ratios_all[s][i]);
        const WorkFloatType ratio_re                 = sample_ratio.real();
        const WorkFloatType ratio_im                 = sample_ratio.imag();
        const WorkFloatType* restrict sample_phasor_cos = sample_phasors[s].data(0);
        const WorkFloatType* restrict sample_phasor_sin = sample_phasors[s].data(1);
#pragma omp simd aligned(occupation_row, phasor_cos, phasor_sin, sample_phasor_cos, sample_phasor_sin : MC_SIMD_ALIGNMENT)
        for (int ik = 0; ik < nk; ++ik)
          occupation_row[ik] += (phasor_cos[ik] * sample_phasor_cos[ik] - phasor_sin[ik] * sample_phasor_sin[ik]) * ratio_re -
              (phasor_sin[ik] * sample_phasor_cos[ik] + phasor_cos[ik] * sample_phasor_sin[ik]) * ratio_im;
      }
    }

    for (int ik = 0; ik < momentum_occupation.size(); ++ik)
      storage_[ik] += walker_weight * momentum_occupation[ik] * norm_occupation;
  }
}

std::unique_ptr<MeasureBase> KSpaceOccupation::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;

  if (storage_scope_ == DataScope::rank)
  {
    replica_locality = DataScope::queue;
    data_size           = 0;
    throw std::runtime_error("There is no memory savings implementation for KSpaceOccupation");
  }

  auto cloned_instance = std::make_unique<KSpaceOccupation>(*this, replica_locality);
  cloned_instance->tallyData().resize(data_size);
  return cloned_instance;
}

void KSpaceOccupation::beginBlock(int step_count)
{
}

void KSpaceOccupation::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  if (storage_scope_ == DataScope::cohort)
  {
    MeasureBase::merge_tallies(erased_operator_list);
  }
  else
  {
    throw std::runtime_error("You cannot call merge on a KSpaceOccupation with this DataScope");
  }
}


}
