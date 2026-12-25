

#ifndef SIMLIB_PSEUDOCORE_COMPONENT_H
#define SIMLIB_PSEUDOCORE_COMPONENT_H

#include "type_traits/NullableRef.hpp"
#include "MCHamiltonians/Pseudo/OrientationSampler.h"
#include <array>
#include <WorkspacePool.h>
#include <TrialWF.h>
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "MCHamiltonians/IonPairJob.h"
#include "TmoveRecord.h"

namespace simlib
{
namespace test_hooks
{
class TestPseudoCoreOperator;
}

class PseudoCoreComponent : public MCTraits
{
private:
  using SpherePointList       = std::vector<PointVec>;
  using GridBaseAlias            = Grid1DBase<WorkFloatType>;
  using RadialSplinePotential = Cubic1DFunctor<WorkFloatType>;

  using OrbitalValueTable = ORBITALSet::OrbitalValueTable;
  using OrbitalGradTable  = ORBITALSet::OrbitalGradTable;

  int max_l;
  int nonlocal_channel_total;
  int angular_sample_total;
  WorkFloatType CutoffRadius;
  simd_vector<int> channel_angmom_m;
  simd_vector<WorkFloatType> angular_weights_m;
  WorkFloatType RecurCoef1[8];
  WorkFloatType RecurCoef2[8];
  std::vector<RadialSplinePotential*> radial_pots;
  SpherePointList sphere_xyz_m;
  SpherePointList rot_knot_grid_m;
  std::vector<WorkFloatType> knot_weights_m;
  std::vector<ValueType> knot_weights;

  std::vector<PointVec> quad_displacement_;
  std::vector<WorkFloatType> leg_val;
  std::vector<WorkFloatType> leg_deriv;
  std::vector<WorkFloatType> radial_pot;
  std::vector<WorkFloatType> radial_pot_deriv;
  std::vector<ValueType> psi_ratio_nonfermion;
  std::vector<ValueType> psi_ratio_fermion;
  std::vector<PointVec> psi_ratio_grad;
  std::vector<PointVec> radial_pot_grad;
  std::vector<PointVec> cos_gradient;
  std::vector<PointVec> wf_gradient;
  std::vector<WorkFloatType> knot_potentials_;

  Table2D<ValueType> ratio_derivs;
  Vector<ValueType> vp_logderiv;

  std::vector<WorkFloatType> WarpMagnitude;
  ParticleSystem::ParticleDerivVec dG;
  ParticleSystem::ParticleSecondDeriv dL;
  Table2D<PointVec> ProposedGradient;
  ParticleSystem::ParticleDerivVec IonGradient;

  bool grid_rotation_flag_;

  void computeKnotShifts(WorkFloatType r, const PointVec& dr, std::vector<PointVec>& pos_deltas) const;

  void computeKnotWeightProducts(WorkFloatType r, const PointVec& dr, std::vector<WorkFloatType>& knot_weight_products);

  void prepareKnotShiftsAndPotentials(WorkFloatType r,
                                                       const PointVec& dr,
                                                       std::vector<PointVec>& pos_deltas,
                                                       std::vector<WorkFloatType>& knot_weight_products);

  WorkFloatType sumKnotPotentials(std::vector<WorkFloatType>& knot_potentials, bool use_tmove_dla) const;

  void appendTmoveKnotData(int iel, std::vector<TmoveRecord>& Txy) const;

public:
  PseudoCoreComponent();

  PseudoCoreComponent(const PseudoCoreComponent& source_component, const ParticleSystem& particle_set);

  ~PseudoCoreComponent();

  void add(int l, RadialSplinePotential* pp);

  void addQuadPoint(const PointVec& xyz, WorkFloatType walker_weight)
  {
    sphere_xyz_m.push_back(xyz);
    knot_weights_m.push_back(walker_weight);
  }

  void set_grid_jitter(bool grid_rotation_flag_);

  void resize_work_arrays(int n, int m, int l);

  void rotateKnotGrid(const SpatialTensor& real_attr_table);

  WorkFloatType evaluatePairPotential(ParticleSystem& W,
                       const NullableRef<ProbeParticleSet> vp,
                       int iat,
                       TrialWF& Psi,
                       int iel,
                       WorkFloatType r,
                       const PointVec& dr,
                       const NullableRef<std::vector<TmoveRecord>> tmove_knot_data,
                       bool det_localize);

  static void batch_evaluatePairPotential(const RefListWithHead<PseudoCoreComponent>& nonlocal_term_list,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             const RefListWithHead<ProbeParticleSet>& vp_group,
                             const RefListWithHead<TrialWF>& trial_wf_list,
                             const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                             std::vector<WorkFloatType>& pair_potentials,
                             const RefList<std::vector<TmoveRecord>>& tmove_knot_data_list,
                             WorkspacePool& resource_bundle,
                             bool det_localize);

  WorkFloatType evaluatePairPotentialWithForces(ParticleSystem& W,
                                 const NullableRef<ProbeParticleSet> vp,
                                 int iat,
                                 TrialWF& Psi,
                                 int iel,
                                 WorkFloatType r,
                                 const PointVec& dr,
                                 PointVec& ion_force_out);

  WorkFloatType evaluatePairPotentialWithForces(ParticleSystem& W,
                                 const NullableRef<ProbeParticleSet> vp,
                                 ParticleSystem& ion_pset_ptr,
                                 int iat,
                                 TrialWF& Psi,
                                 int iel,
                                 WorkFloatType r,
                                 const PointVec& dr,
                                 PointVec& ion_force_out,
                                 ParticleSystem::ParticleCoordList& basis_terms);

  WorkFloatType evaluateValueWithParamDerivs(ParticleSystem& P,
                                       const NullableRef<ProbeParticleSet> vp,
                                       int iat,
                                       TrialWF& psi,
                                       int iel,
                                       WorkFloatType r,
                                       const PointVec& dr,
                                       const TunableParamSet& optimizable_params,
                                       const Vector<ValueType>& logpsi_param_derivs,
                                       Vector<ValueType>& param_deriv_local_op);

  void accumulateOpMatrixTerm(ParticleSystem& P,
                                           const int iat,
                                           const TrialWFDerivEvaluator& psi,
                                           const int iel,
                                           const WorkFloatType r,
                                           const PointVec& dr,
                                           std::vector<OrbitalValueTable>& B);

  void accumulateOpMatrixIonDerivTerm(ParticleSystem& P,
                                             ParticleSystem& emitter,
                                             const int iat,
                                             const int source_atom_index,
                                             const TrialWFDerivEvaluator& psi,
                                             const int iel,
                                             const WorkFloatType r,
                                             const PointVec& dr,
                                             std::vector<std::vector<OrbitalValueTable>>& dB);

  void accumulateOpMatrixStrainTerms(ParticleSystem& P,
                                                  ProbeParticleSet& vp,
                                                  const int iat,
                                                  const TrialWFDerivEvaluator& psi,
                                                  const int iel,
                                                  const WorkFloatType r,
                                                  const PointVec& dr,
                                                  std::array<std::vector<OrbitalValueTable>, CORE_DIM * CORE_DIM>& strain_op_matrices);
  void print(std::ostream& os);

  inline void setRadialLimit(int outermost_radius) { CutoffRadius = outermost_radius; }
  inline WorkFloatType radiusBound() const { return CutoffRadius; }
  inline int getSphereGrid() const { return angular_sample_total; }
  inline void setMaxAngMom(int MaxAngular) { max_l = MaxAngular; }
  inline int getMaxAngMom() const { return max_l; }

  friend void snapshotRawGridForTest(PseudoCoreComponent& pseudo_comp);

  friend struct PseudoSpeciesAssembler;
  friend class PseudoCoreOperator_CUDA;

  friend class test_hooks::TestPseudoCoreOperator;
};


}
#endif
