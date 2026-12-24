

#ifndef SIMLIB_SPIN_ORBIT_COMPONENT_H
#define SIMLIB_SPIN_ORBIT_COMPONENT_H

#include "MCHamiltonians/Pseudo/OrientationSampler.h"
#include "MCWaveFunctions/TrialWF.h"
#include <WorkspacePool.h>
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"

namespace simlib
{

namespace test_hooks
{
class TestSpinOrbitPseudopotential;
}

class SpinOrbitComponent : public MCTraits
{
private:
  using SpherePointList       = std::vector<PointVec>;
  using GridBaseAlias            = Grid1DBase<WorkFloatType>;
  using RadialSplinePotential = Cubic1DFunctor<WorkFloatType>;
  using OrbitalValueTable         = ORBITALSet::OrbitalValueTable;

  int max_l_;
  int num_channels_;
  int num_ang_nodes_;
  int num_spin_nodes_;
  int total_nodes_;
  WorkFloatType max_radius_;
  simd_vector<int> channel_l_m_;
  std::vector<RadialSplinePotential*> splines_m_;

  std::vector<PointVec> quad_displacement_;
  std::vector<WorkFloatType> spin_steps_;
  SpherePointList sphere_grid_xyz_m_;
  SpherePointList rotated_sphere_grid_m_;
  std::vector<ValueType> wf_ratios_;
  std::vector<ValueType> radial_vals_;
  std::vector<WorkFloatType> sphere_grid_weight_m_;
  std::vector<WorkFloatType> spin_weights_;
  std::vector<ValueType> node_terms_;
  Table2D<ValueType> deriv_ratios_;
  Vector<ValueType> virtual_dlogpsi_;
  std::pair<ORBITALSet::OrbitalValues, ORBITALSet::OrbitalValues> spin_factor_pair_;

  void assembleNodeGrid(const WorkFloatType r, const PointVec& dr, const WorkFloatType spin_old);

public:
  SpinOrbitComponent();
  ~SpinOrbitComponent();

  SpinOrbitComponent* makeReplica(const ParticleSystem& qp) const;

  void add(int l, RadialSplinePotential* pp);

  void resize_work_arrays(int n, int m, int s);

  void rotateKnotGrid(const SpatialTensor& real_attr_table);

  friend WorkFloatType getSplinedSpinOrbitValue(SpinOrbitComponent* spin_orbit_comp, int l, double r);
  WorkFloatType evaluatePairPotential(ParticleSystem& W,
                       const NullableRef<ProbeParticleSet> vp,
                       int iat,
                       TrialWF& Psi,
                       int iel,
                       WorkFloatType r,
                       const PointVec& dr);

  WorkFloatType computePairProjection(WorkFloatType r, const PointVec& dr, WorkFloatType spin_old);

  void setupSpinSumProjector(WorkFloatType r, const PointVec& dr, WorkFloatType spin_old);

  WorkFloatType evaluateOneSpinSumIntegration(ParticleSystem& W,
                                           ProbeParticleSet& vp,
                                           const int iat,
                                           const TrialWF& psi,
                                           const int iel,
                                           const WorkFloatType r,
                                           const PointVec& dr);

  static void batch_evaluatePairPotential(const RefListWithHead<SpinOrbitComponent>& spin_orbit_component_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             const RefListWithHead<ProbeParticleSet>& vp_group,
                             const RefListWithHead<TrialWF>& trial_wf_list,
                             const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                             std::vector<WorkFloatType>& pair_potentials,
                             WorkspacePool& resource_bundle);

  static void batch_evaluateOneSpinSumIntegration(const RefListWithHead<SpinOrbitComponent>& spin_orbit_component_list,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 const RefListWithHead<ProbeParticleSet>& vp_group,
                                                 const RefListWithHead<TrialWF>& trial_wf_list,
                                                 const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                                 std::vector<WorkFloatType>& pair_potentials,
                                                 WorkspacePool& resource_bundle);

  WorkFloatType evaluateValueWithParamDerivs(ParticleSystem& P,
                                       const NullableRef<ProbeParticleSet> vp,
                                       const IonPairJob<WorkFloatType>& job,
                                       TrialWF& psi,
                                       const TunableParamSet& optimizable_params,
                                       const Vector<ValueType>& logpsi_param_derivs,
                                       Vector<ValueType>& param_deriv_local_op);

  WorkFloatType evaluateValueAndDerivativesSpinSumIntegration(ParticleSystem& P,
                                                           ProbeParticleSet& vp,
                                                           int iat,
                                                           TrialWF& psi,
                                                           int iel,
                                                           WorkFloatType r,
                                                           const PointVec& dr,
                                                           const TunableParamSet& optimizable_params,
                                                           const Vector<ValueType>& logpsi_param_derivs,
                                                           Vector<ValueType>& param_deriv_local_op);

  void print(std::ostream& os);

  inline void setRadialLimit(WorkFloatType outermost_radius) { max_radius_ = outermost_radius; }
  inline void setMaxAngMom(int max_l) { max_l_ = max_l; }
  inline int getMaxAngMom() const { return max_l_; }
  inline int getSphereGrid() const { return num_ang_nodes_; }
  inline int getSpinGrid() const { return num_spin_nodes_; }
  inline WorkFloatType radiusBound() const { return max_radius_; }

  friend struct PseudoSpeciesAssembler;
  friend void snapshotRawGridForTest(SpinOrbitComponent& pseudo_comp);

  friend class test_hooks::TestSpinOrbitPseudopotential;
};

}
#endif
