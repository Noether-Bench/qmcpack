

#ifndef SIMLIB_PERIODIC_COULOMB_H
#define SIMLIB_PERIODIC_COULOMB_H

#include "MCHamiltonians/HamiltonianTerm.h"
#include "FarField/PeriodicCoulombSingleton.h"

#include "uspline/cubicspline.h"
namespace simlib
{

class MPC : public TermDependsOnlyOnParticleSet
{
protected:
  std::shared_ptr<UniformSpline_3d_d> long_range_spline;
  double const_potential;
  double GvecEnergyLimit;
  std::vector<FixedVector<int, CORE_DIM>> recip_int_vecs;
  std::vector<PointVec> GVectorList;
  std::vector<ComplexNum> density_recip;
  std::array<size_t, CORE_DIM> spline_mesh_dims;
  int MaxGridExtent;
  const int dist_intra_ID;

  void initSplit(const ParticleSystem& one_particle);
  /// fills the G != 0 terms and returns the G = 0 term
  double compute_recip_sum(const ParticleSystem& one_particle, std::vector<double>& recip_sum_N, int N);
  void init_recip_vectors(const ParticleSystem& one_particle);
  void init_recip_kernel(const ParticleSystem& one_particle);
  void init_spline(const ParticleSystem& one_particle);
  Result_t evalShortRange(ParticleSystem& P) const;
  Result_t evalLongRange(ParticleSystem& P) const;

public:
  std::vector<ComplexNum> avg_density_recip;
  std::vector<WorkFloatType> f_G;
  double f_0;

  bool NeedsSetup;
  int target_species_count;
  int ChargeSlot;
  int MemberSlot;
  int ParticleTotal;
  WorkFloatType constEnergy;
  WorkFloatType cutoffRadius;
  std::vector<WorkFloatType> Zat, spec_charge;
  std::vector<int> SpeciesCount;

  MPC(ParticleSystem& ref, double min_spacing);


  ~MPC() override;

  std::string classIdentifier() const override { return "MPC"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override
  {
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const override;
};

}
#endif
