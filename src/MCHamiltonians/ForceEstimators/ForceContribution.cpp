
#include "ForceContribution.h"
#include "SpatialSets/ParticleSystem.h"
#include "Transport/MpiContext.h"
#include "MiscTools/TraceScopeLog.h"
#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>

namespace simlib
{
using WorkFloat = ForceContribution::WorkFloat;

ForceContribution::ForceContribution(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref)
    : force_slot_start_(-1),
      num_ions_(ion_pset_ptr.particleCount()),
      electron_total_(electron_particle_ref.particleCount()),
      call_count_(0),
      is_first_eval_(true),
      include_repulsion_(true),
      ion_set_(ion_pset_ptr)
{
  ScopeTracer PRE("ForceContribution", "ForceContribution");
  pair_label_ = electron_particle_ref.displayName() + "-" + ion_pset_ptr.displayName();
  ion_forces_.resize(num_ions_);
  ion_forces_ = 0.0;
  nuclear_repulsion_forces_.resize(num_ions_);
  nuclear_repulsion_forces_ = 0.0;
}

ForceContribution::~ForceContribution() {}

void ForceContribution::declareForceDatasets(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const
{
  std::vector<int> ndim(2);
  ndim[0] = num_ions_;
  ndim[1] = CORE_DIM;

  observable_handles.emplace_back(h5io_group_path{output_prefix_});
  auto& h5o = observable_handles.back();
  h5o.set_shape(ndim, force_slot_start_);
}

void ForceContribution::initRadialBasis(WorkFloat cut_radius, int m, int numBasis)
{
  m_    = m;
  cut_radius_ = cut_radius;
  std::vector<WorkFloat> h(numBasis);
  Table2D<WorkFloat> S(numBasis, numBasis);
  ck_.resize(numBasis, 0.0);
  WorkFloat radius_pow_odd = cut_radius_ * cut_radius_;
  WorkFloat R2m   = 1.0;
  for (int i = 0; i < m_; i++)
    R2m *= cut_radius_;
  for (int j = 1; j <= numBasis; j++)
  {
    h[j - 1] = radius_pow_odd / WorkFloat(j + 1);
    WorkFloat R2k = cut_radius_;
    for (int k = 1; k <= numBasis; k++)
    {
      S(k - 1, j - 1) = R2m * R2k * radius_pow_odd / (WorkFloat)(m_ + k + j + 1);
      S(k - 1, j - 1) = std::pow(cut_radius_, (m_ + k + j + 1)) / (m_ + k + j + 1.0);
      R2k *= cut_radius_;
    }
    radius_pow_odd *= cut_radius_;
  }
  invert_square_matrix(S, false);
  for (int i = 0; i < numBasis; i++)
    ck_[i] = std::inner_product(S[i], S[i] + numBasis, h.begin(), ck_[i]);
  std::ofstream dump_file("g_r.dat");
  if (!dump_file)
    throw std::runtime_error("ForceContribution::initRadialBasis: cannot write g_r.dat");
  dump_file << std::setprecision(10);
  for (double r = 0.0; r < cut_radius_; r += 0.001)
    dump_file << std::fixed << r << ' ' << std::scientific << g(r) << '\n';
  run_log() << "Initialized variance reduction param_vec.\n";
}

void ForceContribution::appendForceObservables(MCTraits::PropertyRecord& plist)
{
  if (force_slot_start_ < 0)
    force_slot_start_ = plist.size();
  for (int iat = 0; iat < num_ions_; iat++)
  {
    for (int x = 0; x < CORE_DIM; x++)
    {
      std::ostringstream obsLabel;
      obsLabel << output_prefix_ << "_" << iat << "_" << x;
      plist.add(obsLabel.str());
    }
  }
}

void ForceContribution::appendStressObservables(MCTraits::PropertyRecord& plist)
{
  if (force_slot_start_ < 0)
    force_slot_start_ = plist.size();
  for (int i = 0; i < CORE_DIM; i++)
    for (int j = i; j < CORE_DIM; j++)
    {
      std::ostringstream obsLabel;
      obsLabel << output_prefix_ << "_" << i << "_" << j;
      plist.add(obsLabel.str());
    }
}

void ForceContribution::fillForceObservables(MCTraits::PropertyRecord& plist)
{
  int index = force_slot_start_;
  for (int iat = 0; iat < num_ions_; iat++)
  {
    for (int x = 0; x < CORE_DIM; x++)
    {
      plist[index] = ion_forces_[iat][x];
      index++;
    }
  }
}

void ForceContribution::fillStressObservables(MCTraits::PropertyRecord& plist)
{
  int index = force_slot_start_;
  for (int iat = 0; iat < CORE_DIM; iat++)
  {
    for (int jat = iat; jat < CORE_DIM; jat++)
    {
      plist[index] = total_stress_(iat, jat);
      index++;
    }
  }
}

void ForceContribution::fillParticleForceList(MCTraits::PropertyRecord& plist, int offset)
{
  int index = force_slot_start_ + offset;
  for (int iat = 0; iat < num_ions_; iat++)
  {
    for (int x = 0; x < CORE_DIM; x++)
    {
      plist[index] = ion_forces_[iat][x];
      index++;
    }
  }
}

void ForceContribution::fillParticleStressList(MCTraits::PropertyRecord& plist, int offset)
{
  int index = force_slot_start_ + offset;
  for (int iat = 0; iat < CORE_DIM; iat++)
  {
    for (int jat = iat; jat < CORE_DIM; jat++)
    {
      plist[index] = total_stress_(iat, jat);
      index++;
    }
  }
}

void ForceContribution::assignForces(const ParticleSystem::ParticleCoordList& force_option) { ion_forces_ = force_option; }

void ForceContribution::assignForces(WorkFloat val) { ion_forces_ = val; }

void ForceContribution::assignNuclearRepulsionForces(const ParticleSystem::ParticleCoordList& nuclear_repulsion_forces) { nuclear_repulsion_forces_ = nuclear_repulsion_forces; }

}
