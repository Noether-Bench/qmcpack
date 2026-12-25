

#ifndef SIMLIB_AO_BASIS_BASE_H
#define SIMLIB_AO_BASIS_BASE_H

#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"


namespace simlib
{
template<typename T>
struct AoBasisBase : public OrbitalTypeTraits<T>
{
  enum
  {
    NUM_DERIV_COMPS = 2 + CORE_DIM
  };
  using WorkFloatType    = typename OrbitalTypeTraits<T>::WorkFloatType;
  using ValueType   = typename OrbitalTypeTraits<T>::ValueType;
  using IndexInteger   = typename OrbitalTypeTraits<T>::IndexInteger;
  using SecondDerivType    = typename OrbitalTypeTraits<T>::SecondDerivType;
  using IndexList = typename OrbitalTypeTraits<T>::IndexList;
  using OrbitalValues = typename OrbitalTypeTraits<T>::OrbitalValues;
  using OrbitalValueTable = typename OrbitalTypeTraits<T>::OrbitalValueTable;
  using OrbitalGradients  = typename OrbitalTypeTraits<T>::OrbitalGradients;
  using OrbitalGradTable  = typename OrbitalTypeTraits<T>::OrbitalGradTable;
  using SecondDerivVector  = typename OrbitalTypeTraits<T>::SecondDerivVector;
  using SecondDerivMatrix  = typename OrbitalTypeTraits<T>::SecondDerivMatrix;
  using TripleDerivType     = FixedVector<SecondDerivType, CORE_DIM>;
  using TripleDerivVector   = Vector<TripleDerivType>;
  using TripleDerivMatrix   = Table2D<TripleDerivType>;


  IndexInteger AoBasisSize;
  IndexInteger ActiveParticle;
  unsigned long EvalCounter;
  OrbitalValues Phi;
  OrbitalGradients aoGrads;
  OrbitalValues aoLaplacian;
  SecondDerivVector ao_second_derivs;
  TripleDerivVector ao_third_derivs;
  OrbitalValueTable WorkBuf;

  OrbitalValueTable Y;
  OrbitalGradTable dY;
  OrbitalValueTable d2Y;

  AoBasisBase() : AoBasisSize(0), ActiveParticle(-1), EvalCounter(0) {}
  virtual ~AoBasisBase() {}
  void resize(int evaluation_point_total)
  {
    if (AoBasisSize)
    {
      Phi.resize(AoBasisSize);
      aoGrads.resize(AoBasisSize);
      aoLaplacian.resize(AoBasisSize);
      ao_second_derivs.resize(AoBasisSize);
      ao_third_derivs.resize(AoBasisSize);
      WorkBuf.resize(AoBasisSize, NUM_DERIV_COMPS);
      Y.resize(evaluation_point_total, AoBasisSize);
      dY.resize(evaluation_point_total, AoBasisSize);
      d2Y.resize(evaluation_point_total, AoBasisSize);
    }
    else
    {
      run_error_stream() << "  AoBasisBase::AoBasisSize == 0" << std::endl;
    }
  }

  virtual AoBasisBase* makeReplica() const = 0;
  inline IndexInteger getBasisCount() const { return AoBasisSize; }

  virtual void setAoBasisSize(int nbs) = 0;

  virtual void evaluateWithSecondDeriv(const ParticleSystem& P, int iat)            = 0;
  virtual void computeUpToThirdDeriv(const ParticleSystem& P, int iat)         = 0;
  virtual void evaluateThirdDerivAlone(const ParticleSystem& P, int iat)         = 0;
  virtual void refreshForWalkerMove(const ParticleSystem& P)                   = 0;
  virtual void refreshForWalkerMove(const ParticleSystem& P, int iat)          = 0;
  virtual void evaluateForParticleMove(const ParticleSystem& P, int iat)            = 0;
  virtual void evaluateAllForParticleMove(const ParticleSystem& P, int iat)         = 0;
  virtual void evaluateForParticleMoveWithSecondDeriv(const ParticleSystem& P, int iat) = 0;
};

template<typename T>
struct SoaAoBasisBase
{
  using value_type        = T;
  using vdl_type          = SoaStorage<T, CORE_DIM + 2>;
  using vdh_type          = SoaStorage<T, 10>;
  using vdhdh_type        = SoaStorage<T, 20>;
  using ValueType         = MCTraits::ValueType;
  using OffloadBatchVDLArray = NdArray<ValueType, 3, PageLockedMappedAllocator<ValueType>>;
  using OffloadBatchVArray   = NdArray<ValueType, 2, PageLockedMappedAllocator<ValueType>>;

  int AoBasisSize;

  virtual ~SoaAoBasisBase() = default;
  inline int getBasisCount() { return AoBasisSize; }

  virtual SoaAoBasisBase<T>* makeReplica() const = 0;
  virtual void setAoBasisSize(int nbs)         = 0;

  virtual void evaluateVdl(const ParticleSystem& P, int iat, vdl_type& vgl) = 0;
  virtual void batch_evaluateVDL(const RefListWithHead<SoaAoBasisBase<T>>& ao_basis_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              OffloadBatchVDLArray& vgl) = 0;
  virtual void batch_evaluateValue(const RefListWithHead<SoaAoBasisBase<T>>& ao_basis_list,
                                const RefListWithHead<ParticleSystem>& particle_list,
                                int iat,
                                OffloadBatchVArray& v) = 0;
  virtual void batch_evaluateValueVPs(const RefListWithHead<SoaAoBasisBase<T>>& ao_basis_list,
                                   const RefListWithHead<const ProbeParticleSet>& vp_group,
                                   OffloadBatchVArray& v) = 0;
  virtual void evaluateVDH(const ParticleSystem& P, int iat, vdh_type& vgh) = 0;
  virtual void evaluateVDHDH(const ParticleSystem& P, int iat, vdhdh_type& vdhdh) = 0;
  virtual void evaluateIonGradV(const ParticleSystem& P, int iat, const ParticleSystem& ion_pset_ptr, int ion_index, vdl_type& vgl) = 0;
  virtual void evaluateIonGradVDL(const ParticleSystem& P,
                                     int iat,
                                     const ParticleSystem& ion_pset_ptr,
                                     int ion_index,
                                     vdhdh_type& vdhdh)                            = 0;
  virtual void sumPairValues(const ParticleSystem& P, int iat, value_type* restrict out_values) = 0;

  virtual void registerResources(WorkspacePool& resource_bundle) const {}

  virtual void borrowResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<SoaAoBasisBase>& ao_basis_refs) const
  {}

  virtual void returnResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<SoaAoBasisBase>& ao_basis_refs) const
  {}

  virtual bool ao_is_s_type(int mo_index, int ao_index) { return false; }

  virtual void flagSTypeOrbitals(const std::vector<bool>& centerFlags, std::vector<bool>& s_type_flags) const {}
};

}
#endif
