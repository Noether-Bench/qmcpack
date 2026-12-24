

#ifndef SIMLIB_SOA_ATOMCENTEREDBASISSET_H
#define SIMLIB_SOA_ATOMCENTEREDBASISSET_H

#include <memory>
#include "MCWaveFunctions/AoBasisBase.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<class COT, typename ORBVAL>
class SoaAtomCenteredBasisSet : public SoaAoBasisBase<ORBVAL>
{
public:
  using WorkFloatType  = typename COT::WorkFloatType;
  using ParentType  = SoaAoBasisBase<ORBVAL>;
  using ValueType = MCTraits::ValueType;

  using vdl_type          = typename ParentType::vdl_type;
  using vdh_type          = typename ParentType::vdh_type;
  using vdhdh_type        = typename ParentType::vdhdh_type;
  using PointVec           = typename ParticleSystem::PointVec;
  using OffloadBatchVDLArray = NdArray<ValueType, 3, PageLockedMappedAllocator<ValueType>>;
  using OffloadBatchVArray   = NdArray<ValueType, 2, PageLockedMappedAllocator<ValueType>>;

  using ParentType::AoBasisSize;

  size_t CenterTotal;
  size_t TargetTotal;
  const ParticleSystem& ion_set_;
  const int distTableIndex;
  PointVec BoundaryTwist;


  std::vector<size_t> CenterStart;

  std::vector<std::unique_ptr<COT>> AtomicBasisList;

  SoaAtomCenteredBasisSet(ParticleSystem& ion_pset_ptr, ParticleSystem& els);

  SoaAtomCenteredBasisSet(const SoaAtomCenteredBasisSet& a);

  ParentType* makeReplica() const override { return new SoaAtomCenteredBasisSet<COT, ORBVAL>(*this); }

  void setImageParams(const FixedVector<int, 3>& PeriodicCopies,
                    const FixedVector<double, 3> SupercellTwist,
                    const Vector<ValueType, PageLockedMappedAllocator<ValueType>>& image_phase_factors,
                    const NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& image_shift_table);

  void setAoBasisSize(int nbs) override;

  void flagSTypeOrbitals(const std::vector<bool>& centerFlags, std::vector<bool>& s_type_flags) const override;

  void evaluateVdl(const ParticleSystem& P, int iat, vdl_type& vgl) override;

  void batch_evaluateValue(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                        const RefListWithHead<ParticleSystem>& particle_list,
                        int iat,
                        OffloadBatchVArray& v) override;

  void batch_evaluateValueVPs(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                           const RefListWithHead<const ProbeParticleSet>& vp_group,
                           OffloadBatchVArray& v) override;


  void batch_evaluateVDL(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                      const RefListWithHead<ParticleSystem>& particle_list,
                      int iat,
                      OffloadBatchVDLArray& vgl) override;

  void evaluateVDH(const ParticleSystem& P, int iat, vdh_type& vgh) override;

  void evaluateVDHDH(const ParticleSystem& P, int iat, vdhdh_type& vdhdh) override;

  void sumPairValues(const ParticleSystem& P, int iat, ORBVAL* restrict out_values) override;

  void evaluateIonGradV(const ParticleSystem& P, int iat, const ParticleSystem& ion_pset_ptr, int ion_index, vdl_type& vgl) override;

  void evaluateIonGradVDL(const ParticleSystem& P,
                             int iat,
                             const ParticleSystem& ion_pset_ptr,
                             int ion_index,
                             vdhdh_type& vdhdh) override;

  void add(int center_index, std::unique_ptr<COT> aos);


  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs) const override;

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs) const override;


  static RefListWithHead<COT> gatherSpeciesBasisRefs(
      const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs,
      int id);

private:
  using PinnedIndexListT = Vector<size_t, PageLockedMappedAllocator<size_t>>;

  struct SoaAtomCenteredMultiWalkerMem;
  std::vector<PinnedIndexListT> species_center_lists_;
  std::vector<PinnedIndexListT> species_center_offset_lists_;
  WorkspaceHandle<SoaAtomCenteredMultiWalkerMem> batch_mem_handle_;
  WallTimer& CenterTimer_;

  void computeSpeciesOffsets();
};
}
#endif
