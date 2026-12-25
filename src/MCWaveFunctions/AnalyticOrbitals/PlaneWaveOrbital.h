
#ifndef SIMLIB_PLANE_WAVE_ORBITAL
#define SIMLIB_PLANE_WAVE_ORBITAL

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"

namespace simlib
{
class PlaneWaveOrbital : public ORBITALSet
{
public:
  PlaneWaveOrbital(const std::string& buffer_label, const std::vector<PointVec>& kvec_cartesian);
  ~PlaneWaveOrbital();

  std::string classIdentifier() const override { return "PlaneWaveOrbital"; }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& phi,
                            OrbitalGradTable& phi_gradients,
                            OrbitalValueTable& laplacian_val) override;

  void evaluateVdl(const ParticleSystem& P, int i, OrbitalValues& orb_vals, OrbitalGradients& orb_grads, OrbitalValues& orb_laplace) override;
  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& orb_vals) override;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& phi,
                            OrbitalGradTable& phi_gradients,
                            SecondDerivMatrix& phi_hessian_mat) override;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& phi,
                            OrbitalGradTable& phi_gradients,
                            SecondDerivMatrix& phi_hessian_mat,
                            TripleDerivMatrix& third_phi) override;

  void print_report(const std::string& pad) const override;
  std::unique_ptr<ORBITALSet> makeReplica() const override { return std::make_unique<PlaneWaveOrbital>(*this); }
private:
  const std::vector<PointVec> kpoint_vecs;
  const int min_k_index;
  const int kpoint_capacity;
  std::vector<WorkFloatType> neg_sqnorm;
};

}
#endif
