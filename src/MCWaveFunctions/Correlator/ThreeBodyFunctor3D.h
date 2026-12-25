

#ifndef SIMLIB_THREEBODY_FUNCTOR3D_H
#define SIMLIB_THREEBODY_FUNCTOR3D_H

#include "TunableObject.h"
#include "CoreData/CoreElementBase.h"
#include "CoreContainers/CoreArray.h"
#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/FullTensor.h"
#include "CoreContainers/FixedVector.h"
#include "CoreSoA/SoaStorage.h"
#include <complex>
#include <string>
#include <vector>

namespace simlib
{
class ThreeBodyFunctor3D : public TunableObject
{
public:
  using component_type  = TunableParamSet::component_type;
  using value_type = component_type;

  static constexpr int C = 3;

  enum VdlChannel : int
  {
    VAL    = 0,
    DERIV_AXIS0  = 1,
    DERIV_AXIS1  = 2,
    DERIV_AXIS2  = 3,
    SECOND_DERIV_00 = 4,
    SECOND_DERIV_11 = 5,
    SECOND_DERIV_22 = 6,
    SECOND_DERIV_01 = 7,
    SECOND_DERIV_02 = 8,
    NUM_VDL_CHANNELS
  };

private:
  int N_ElecIon;
  int N_ElecElec;
  component_type cutoff_distance;
  component_type L_;
  NdArray<component_type, 3> gamma;
  NdArray<int, 3> index;
  std::vector<bool> FreeFlags;
  std::vector<component_type> CoefList;
  int NumRelations;
  int NumCoefs;
  Table2D<component_type> RelationTable;
  std::vector<component_type> ParamValues;
  std::string ionGroup, elecGroupFirst, elecGroupSecond;
  component_type scale;
  bool isFrozen;

  void resize(int neI, int nee);

  void clearCoefficients();

public:
  ThreeBodyFunctor3D(const std::string& buffer_label,
                      component_type elec_elec_cusp      = 0.0,
                      component_type elec_ion_cusp      = 0.0,
                      std::string ion_label  = "",
                      std::string first_elec_species = "",
                      std::string second_elec_species = "");

  void reset()
  {
    resize(N_ElecIon, N_ElecElec);
    clearCoefficients();
  }

  component_type getIonCutoffRadius() const { return L_; }

  const TunableParamSet& getTunableParams() const { return myParams; }

  bool hasTunableParams() const { return !myParams.ActiveSlots.empty(); }

  component_type queryRange() const { return cutoff_distance; }

  void assignRange(component_type cut_radius)
  {
    cutoff_distance = cut_radius;
    L_            = component_type(0.5) * cut_radius;
    reset();
  }

  component_type tally_walker_energies(component_type elec_elec_dist, component_type elec1_ion_dist, component_type elec2_ion_dist) const;

  component_type sumPairValues(int ParticleNum,
                      const component_type* restrict elec_elec_dist_array,
                      const component_type* restrict elec1_ion_dist_array,
                      const component_type* restrict elec2_ion_dist_array) const;

  component_type valueAndGradient(component_type elec_elec_dist, component_type elec1_ion_dist, component_type elec2_ion_dist, FixedVector<component_type, 3>& per_ion_gradient) const;

  component_type tally_walker_energies(component_type elec_elec_dist,
                     component_type elec1_ion_dist,
                     component_type elec2_ion_dist,
                     FixedVector<component_type, 3>& per_ion_gradient,
                     FullTensor<component_type, 3>& pair_hessian) const;

  void evaluateVdl(int ParticleNum,
                   const component_type* restrict elec_elec_dist_array,
                   const component_type* restrict elec1_ion_dist_array,
                   const component_type* restrict elec2_ion_dist_array,
                   SoaStorage<component_type, NUM_VDL_CHANNELS>& mVDL) const;

  component_type tally_walker_energies(const component_type elec_elec_dist,
                     const component_type elec1_ion_dist,
                     const component_type elec2_ion_dist,
                     FixedVector<component_type, 3>& per_ion_gradient,
                     FullTensor<component_type, 3>& pair_hessian,
                     FixedVector<FullTensor<component_type, 3>, 3>& d3) const;

  int getNumDerivSlots() const { return NumCoefs; }

  int getFixedR1ScratchSize() const { return N_ElecIon + 1; }

  int getParamCount() const { return static_cast<int>(ParamValues.size()); }

  template<typename T>
  void reduceToFreeParams(const T* gamma_grad_in, T* params_out) const;

  template<typename T>
  void tallyParamDerivatives(const component_type elec_elec_dist,
                          const component_type elec1_ion_dist,
                          const component_type elec2_ion_dist,
                          const T walker_weight,
                          T* restrict param_grads) const;

  void tallyParamDerivativesVectorized(int ParticleNum,
                           const component_type* restrict elec_elec_dist_array,
                           const component_type* restrict elec1_ion_dist_array,
                           const component_type* restrict elec2_ion_dist_array,
                           const component_type walker_weight,
                           component_type* restrict param_grads) const;

  template<typename T>
  void tallyParamDerivativesPinnedR1(int ParticleNum,
                                 const component_type* restrict elec_elec_dist_array,
                                 const component_type elec1_ion_dist,
                                 const component_type* restrict elec2_ion_dist_array,
                                 const T* restrict weight_values,
                                 T* restrict param_grads,
                                 component_type* restrict r1_pow_table) const;

  /// per-pair factors used by tallyParamDerivativesAndKinetic
  struct KineticPairWeights
  {
    component_type pair;
    component_type mover;
    component_type partner;
    component_type hess_pair_mover;
    component_type hess_pair_partner;
  };

  void tallyParamDerivativesAndKinetic(const component_type elec_elec_dist,
                                    const component_type elec1_ion_dist,
                                    const component_type elec2_ion_dist,
                                    const KineticPairWeights& factors,
                                    component_type* restrict log_psi_grad_acc,
                                    component_type* restrict kinetic_ratio_acc) const;

  bool put(xmlNodePtr cur);

  void applyParamValuesExclusive(const TunableParamSet& active) override;

  void syncVariableIndices(const TunableParamSet& active)
  {
    if (isFrozen)
      return;
    myParams.resolveSlot(active);
  }

  void registerVariablesExclusive(TunableParamSet& active) override
  {
    if (isFrozen)
      return;

    myParams.setSlotsIdentity();
    active.mergeFrom(myParams);
  }
};

extern template void ThreeBodyFunctor3D::reduceToFreeParams<ThreeBodyFunctor3D::component_type>(const component_type*,
                                                                                             component_type*) const;
extern template void ThreeBodyFunctor3D::reduceToFreeParams<std::complex<ThreeBodyFunctor3D::component_type>>(
    const std::complex<component_type>*,
    std::complex<component_type>*) const;

extern template void ThreeBodyFunctor3D::tallyParamDerivatives<ThreeBodyFunctor3D::component_type>(
    component_type,
    component_type,
    component_type,
    component_type,
    component_type* restrict) const;
extern template void ThreeBodyFunctor3D::tallyParamDerivatives<std::complex<ThreeBodyFunctor3D::component_type>>(
    component_type,
    component_type,
    component_type,
    std::complex<component_type>,
    std::complex<component_type>* restrict) const;

extern template void ThreeBodyFunctor3D::tallyParamDerivativesPinnedR1<ThreeBodyFunctor3D::component_type>(
    int,
    const component_type* restrict,
    component_type,
    const component_type* restrict,
    const component_type* restrict,
    component_type* restrict,
    component_type* restrict) const;
extern template void ThreeBodyFunctor3D::tallyParamDerivativesPinnedR1<std::complex<ThreeBodyFunctor3D::component_type>>(
    int,
    const component_type* restrict,
    component_type,
    const component_type* restrict,
    const std::complex<component_type>* restrict,
    std::complex<component_type>* restrict,
    component_type* restrict) const;

}
#endif
