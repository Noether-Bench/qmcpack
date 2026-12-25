

#include <memory>
#include "SoaAtomCenteredBasisSet.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "CenterOrbitalSet.h"
#include "QuinticSplineBatch.h"
#include "RadialFunctorBatch.h"
#include "MathKernels/Angular/CartesianHarmonics.h"
#include "MathKernels/Angular/SphHarmTensor.h"

namespace simlib
{
namespace
{
template<typename IonPositions, typename ShiftArray>
void fill_walker_center_shifts(const RefListWithHead<ParticleSystem>& particle_list,
                               int iat,
                               int dist_table_index,
                               const IonPositions& center_positions,
                               int center_count,
                               ShiftArray& center_shifts,
                               ShiftArray& image_shifts)
{
  const size_t Nw = particle_list.size();
  for (size_t iw = 0; iw < Nw; iw++)
  {
    const auto& active_position  = particle_list[iw].effectivePos(iat);
    const auto& dist_table_ref = particle_list[iw].getCrossDistTable(dist_table_index);
    const auto& pair_displacements   = (particle_list[iw].getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
    for (int c = 0; c < center_count; c++)
      for (size_t cart_axis = 0; cart_axis < 3; cart_axis++)
      {
        center_shifts[cart_axis + 3 * (iw + c * Nw)] = (center_positions[c][cart_axis] - active_position[cart_axis]) - pair_displacements[c][cart_axis];
        image_shifts[cart_axis + 3 * (iw + c * Nw)]  = pair_displacements[c][cart_axis];
      }
  }
}
} // namespace

template<class COT, typename ORBVAL>
struct SoaAtomCenteredBasisSet<COT, ORBVAL>::SoaAtomCenteredMultiWalkerMem : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<SoaAtomCenteredMultiWalkerMem>(*this); }

  SoaAtomCenteredMultiWalkerMem() : ReusableObject("SoaAtomCenteredBasisSet") {}

  SoaAtomCenteredMultiWalkerMem(const SoaAtomCenteredMultiWalkerMem&) : SoaAtomCenteredMultiWalkerMem() {}

  Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>> Cell_shift_list;
  Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>> displacement_list_tr;
};

template<class COT, typename ORBVAL>
SoaAtomCenteredBasisSet<COT, ORBVAL>::SoaAtomCenteredBasisSet(ParticleSystem& ion_pset_ptr, ParticleSystem& els)
    : ion_set_(ion_pset_ptr),
      distTableIndex(els.attachDistTable(ion_pset_ptr, DistTableMode::FULL_TABLE_ALWAYS | DistTableMode::VP_FULL_TABLE_HOST)),
      BoundaryTwist(0.0),
      CenterTimer_(allocGlobalTimer("SoaAtomCenteredBasisSet::mw_evaluateVGL_Numcenter", timer_level_detailed))
{
  CenterTotal = ion_pset_ptr.particleCount();
  TargetTotal = els.particleCount();
  AtomicBasisList.resize(ion_pset_ptr.speciesRegistry().particleCount());
  CenterStart.resize(CenterTotal + 1);
  AoBasisSize = 0;
  computeSpeciesOffsets();
}
template<class COT, typename ORBVAL>
SoaAtomCenteredBasisSet<COT, ORBVAL>::SoaAtomCenteredBasisSet(const SoaAtomCenteredBasisSet& a)
    : SoaAoBasisBase<ORBVAL>(a),
      CenterTotal(a.CenterTotal),
      TargetTotal(a.TargetTotal),
      ion_set_(a.ion_set_),
      distTableIndex(a.distTableIndex),
      BoundaryTwist(a.BoundaryTwist),
      CenterStart(a.CenterStart),
      CenterTimer_(allocGlobalTimer("SoaAtomCenteredBasisSet::mw_evaluateVGL_Numcenter", timer_level_detailed))
{
  AtomicBasisList.reserve(a.AtomicBasisList.size());
  for (auto& elem : a.AtomicBasisList)
    AtomicBasisList.push_back(std::make_unique<COT>(*elem));
  computeSpeciesOffsets();
}
template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::registerResources(WorkspacePool& resource_bundle) const
{
  resource_bundle.registerWorkspace(std::make_unique<SoaAtomCenteredMultiWalkerMem>());
  for (int i = 0; i < AtomicBasisList.size(); i++)
    AtomicBasisList[i]->registerResources(resource_bundle);
}
template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::borrowResource(
    WorkspacePool& resource_bundle,
    const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs) const
{
  auto& atom_basis_head = basis_set_refs.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();
  assert(this == &atom_basis_head);
  atom_basis_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<SoaAtomCenteredMultiWalkerMem>();
  auto& basis_set_head = atom_basis_head.AtomicBasisList;
  for (int i = 0; i < basis_set_head.size(); i++)
  {
    const auto species_basis_list(gatherSpeciesBasisRefs(basis_set_refs, i));
    basis_set_head[i]->borrowResource(resource_bundle, species_basis_list);
  }
}
template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::returnResource(
    WorkspacePool& resource_bundle,
    const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs) const
{
  auto& atom_basis_head = basis_set_refs.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();
  assert(this == &atom_basis_head);
  resource_bundle.returnWorkspace(atom_basis_head.batch_mem_handle_);
  auto& basis_set_head = atom_basis_head.AtomicBasisList;
  for (int i = 0; i < basis_set_head.size(); i++)
  {
    const auto species_basis_list(gatherSpeciesBasisRefs(basis_set_refs, i));
    basis_set_head[i]->returnResource(resource_bundle, species_basis_list);
  }
}
template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::setImageParams(
    const FixedVector<int, 3>& PeriodicCopies,
    const FixedVector<double, 3> SupercellTwist,
    const Vector<ValueType, PageLockedMappedAllocator<ValueType>>& image_phase_factors,
    const NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& image_shift_table)
{
  for (int i = 0; i < AtomicBasisList.size(); ++i)
    AtomicBasisList[i]->setImageParams(PeriodicCopies, SupercellTwist, image_phase_factors, image_shift_table);

  BoundaryTwist = SupercellTwist;
}
template<class COT, typename ORBVAL>
RefListWithHead<COT> SoaAtomCenteredBasisSet<COT, ORBVAL>::gatherSpeciesBasisRefs(
    const RefListWithHead<SoaAoBasisBase<ORBVAL>>& basis_set_refs,
    int id)
{
  auto& atom_basis_head = basis_set_refs.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();
  RefListWithHead<COT> species_basis_list(*atom_basis_head.AtomicBasisList[id]);
  species_basis_list.reserve(basis_set_refs.size());
  for (size_t iw = 0; iw < basis_set_refs.size(); iw++)
    species_basis_list.push_back(
        *basis_set_refs.template getDowncastElement<SoaAtomCenteredBasisSet<COT, ORBVAL>>(iw).AtomicBasisList[id]);
  return species_basis_list;
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::setAoBasisSize(int nbs)
{
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  if (AoBasisSize > 0 && nbs == AoBasisSize)
    return;

  if (auto& order_map = ion_set_.get_storage_to_input_order(); order_map.empty())
  {
    CenterStart[0] = 0;
    for (int c = 0; c < CenterTotal; c++)
      CenterStart[c + 1] = CenterStart[c] + AtomicBasisList[CenterSpeciesIds[c]]->getBasisCount();
    AoBasisSize = CenterStart[CenterTotal];
  }
  else
  {
    std::vector<int> input_storage_index(order_map.size());
    for (int c = 0; c < CenterTotal; c++)
      input_storage_index[order_map[c]] = c;

    std::vector<size_t> input_center_offsets(CenterStart.size(), 0);
    for (int c = 0; c < CenterTotal; c++)
      input_center_offsets[c + 1] =
          input_center_offsets[c] + AtomicBasisList[CenterSpeciesIds[input_storage_index[c]]]->getBasisCount();

    for (int c = 0; c < CenterTotal; c++)
      CenterStart[c] = input_center_offsets[order_map[c]];

    AoBasisSize = input_center_offsets[CenterTotal];
  }
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::flagSTypeOrbitals(const std::vector<bool>& centerFlags,
                                                            std::vector<bool>& s_type_flags) const
{
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  for (int c = 0; c < CenterTotal; c++)
  {
    int idx = CenterStart[c];
    int bss = AtomicBasisList[CenterSpeciesIds[c]]->getBasisCount();
    std::vector<bool> center_s_flags(bss);
    AtomicBasisList[CenterSpeciesIds[c]]->flagSTypeOrbitals(center_s_flags);
    for (int k = 0; k < bss; k++)
      s_type_flags[idx++] = centerFlags[c] ? center_s_flags[k] : false;
  }
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::evaluateVdl(const ParticleSystem& P, int iat, vdl_type& vgl)
{
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  const auto& active_position  = P.effectivePos(iat);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);

  PointVec Tv;
  for (int c = 0; c < CenterTotal; c++)
  {
    Tv[0] = (ion_set_.R[c][0] - active_position[0]) - pair_displacements[c][0];
    Tv[1] = (ion_set_.R[c][1] - active_position[1]) - pair_displacements[c][1];
    Tv[2] = (ion_set_.R[c][2] - active_position[2]) - pair_displacements[c][2];
    AtomicBasisList[CenterSpeciesIds[c]]->evaluateVdl(P.cellLattice(), pair_separation[c], pair_displacements[c], CenterStart[c], vgl, Tv);
  }
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::batch_evaluateVDL(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                                                     const RefListWithHead<ParticleSystem>& particle_list,
                                                     int iat,
                                                     OffloadBatchVDLArray& vdl_batch)
{
  assert(this == &ao_basis_list.getHead());
  auto& basis_head = ao_basis_list.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  auto& pset_head = particle_list.getHead();

  size_t Nw = particle_list.size();
  assert(vdl_batch.size(0) == 5);
  assert(vdl_batch.size(1) == Nw);
  assert(vdl_batch.size(2) == AoBasisSize);

  auto& batch_mem             = basis_head.batch_mem_handle_.fetchResource();
  auto& Cell_shift_list       = batch_mem.Cell_shift_list;
  auto& displacement_list_tr = batch_mem.displacement_list_tr;
  Cell_shift_list.resize(3 * CenterTotal * Nw);
  displacement_list_tr.resize(3 * CenterTotal * Nw);

  fill_walker_center_shifts(particle_list, iat, distTableIndex, ion_set_.R, CenterTotal, Cell_shift_list, displacement_list_tr);

#if defined(MC_COMPLEX)
  Cell_shift_list.syncToDevice();
#endif

  displacement_list_tr.syncToDevice();

  {
    ScopedWallTimer CenterTiming_Scope(CenterTimer_);

    const int species_tally = ion_set_.speciesRegistry().speciesLabelList.size();
    const auto& supercell_lattice     = pset_head.cellLattice();

    for (int species_index = 0; species_index < species_tally; ++species_index)
      if (const auto& center_ids = species_center_lists_[species_index]; center_ids.size() > 0)
      {
        const auto& center_starts   = species_center_offset_lists_[species_index];
        auto species_basis_list = gatherSpeciesBasisRefs(ao_basis_list, species_index);
        AtomicBasisList[species_index]->batch_evaluateVDL_multiCenter(species_basis_list, supercell_lattice, vdl_batch,
                                                           displacement_list_tr, Cell_shift_list, Nw, AoBasisSize, center_ids,
                                                           center_starts, CenterTotal);
      }
  }
}


template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::evaluateVDH(const ParticleSystem& P, int iat, vdh_type& vgh)
{
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  const auto& active_position  = P.effectivePos(iat);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
  PointVec Tv;
  for (int c = 0; c < CenterTotal; c++)
  {
    Tv[0] = (ion_set_.R[c][0] - active_position[0]) - pair_displacements[c][0];
    Tv[1] = (ion_set_.R[c][1] - active_position[1]) - pair_displacements[c][1];
    Tv[2] = (ion_set_.R[c][2] - active_position[2]) - pair_displacements[c][2];
    AtomicBasisList[CenterSpeciesIds[c]]->evaluateVDH(P.cellLattice(), pair_separation[c], pair_displacements[c], CenterStart[c], vgh, Tv);
  }
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::evaluateVDHDH(const ParticleSystem& P, int iat, vdhdh_type& vdhdh)
{

  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  const auto& active_position  = P.effectivePos(iat);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
  PointVec Tv;
  for (int c = 0; c < CenterTotal; c++)
  {
    Tv[0] = (ion_set_.R[c][0] - active_position[0]) - pair_displacements[c][0];
    Tv[1] = (ion_set_.R[c][1] - active_position[1]) - pair_displacements[c][1];
    Tv[2] = (ion_set_.R[c][2] - active_position[2]) - pair_displacements[c][2];
    AtomicBasisList[CenterSpeciesIds[c]]->evaluateVDHDH(P.cellLattice(), pair_separation[c], pair_displacements[c], CenterStart[c], vdhdh, Tv);
  }
}


template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::batch_evaluateValueVPs(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                                                          const RefListWithHead<const ProbeParticleSet>& vp_group,
                                                          OffloadBatchVArray& vp_basis_values)
{
  assert(this == &ao_basis_list.getHead());
  auto& basis_head = ao_basis_list.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();

  const size_t vp_total = vp_basis_values.size(0);
  assert(vp_basis_values.size(1) == AoBasisSize);
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);

  auto& virtual_list_head = vp_group.getHead();

  const auto sep_tables(virtual_list_head.gatherDistTableRefs(vp_group, distTableIndex));
  const auto vp_position_list(virtual_list_head.gatherVPPositions(vp_group));

  auto& batch_mem             = basis_head.batch_mem_handle_.fetchResource();
  auto& Cell_shift_list       = batch_mem.Cell_shift_list;
  auto& displacement_list_tr = batch_mem.displacement_list_tr;
  Cell_shift_list.resize(3ULL * CenterTotal * vp_total);
  displacement_list_tr.resize(3ULL * CenterTotal * vp_total);

  auto* Translation_host    = Cell_shift_list.data();
  auto* displacement_host = displacement_list_tr.data();

  size_t vp_index = 0;
  for (size_t iw = 0; iw < vp_group.size(); iw++)
  {
    int vp_count_for_walker = vp_group[iw].particleCount();
    for (int iat = 0; iat < vp_count_for_walker; iat++)
    {
      const auto& pair_displacements = sep_tables[iw].getShiftRow(iat);
      const auto& vp_position = vp_position_list[vp_index];

      for (int c = 0; c < CenterTotal; c++)
      {
        const size_t row_offset = 3ULL * (vp_index + c * (size_t)vp_total);
        auto* center_shift      = Translation_host + row_offset;
        auto* image_shift       = displacement_host + row_offset;
        for (int dim = 0; dim < 3; dim++)
        {
          center_shift[dim] = ion_set_.R[c][dim] - vp_position[dim] - pair_displacements[c][dim];
          image_shift[dim]  = pair_displacements[c][dim];
        }
      }
      vp_index++;
    }
  }

#if defined(MC_COMPLEX)
  Cell_shift_list.syncToDevice();
#endif
  displacement_list_tr.syncToDevice();

  const auto& species_label_strings = ion_set_.speciesRegistry().speciesLabelList;
  const int species_count_    = species_label_strings.size();
  std::vector<std::vector<size_t>> local_center_ids(species_count_);
  std::vector<std::vector<size_t>> offsets_by_species(species_count_);
  for (int c = 0; c < CenterTotal; c++)
  {
    int center_species = CenterSpeciesIds[c];
    local_center_ids[center_species].push_back(c);
    offsets_by_species[center_species].push_back(CenterStart[c]);
  }

  const auto& supercell_lattice = virtual_list_head.cellLattice();
  for (int s = 0; s < species_count_; s++)
    if (auto& species_center_ids = species_center_lists_[s]; species_center_ids.size() > 0)
    {
      auto& center_offset_table = species_center_offset_lists_[s];
      auto species_basis_refs   = gatherSpeciesBasisRefs(ao_basis_list, s);

      AtomicBasisList[s]->batch_evaluateV_multiCenter(species_basis_refs, supercell_lattice, vp_basis_values, displacement_list_tr, Cell_shift_list,
                                              vp_total, AoBasisSize, species_center_ids, center_offset_table, CenterTotal);
    }
}


template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::sumPairValues(const ParticleSystem& P, int iat, ORBVAL* restrict out_values)
{
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  const auto& active_position  = P.effectivePos(iat);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);

  PointVec Tv;
  for (int c = 0; c < CenterTotal; c++)
  {
    Tv[0] = (ion_set_.R[c][0] - active_position[0]) - pair_displacements[c][0];
    Tv[1] = (ion_set_.R[c][1] - active_position[1]) - pair_displacements[c][1];
    Tv[2] = (ion_set_.R[c][2] - active_position[2]) - pair_displacements[c][2];
    AtomicBasisList[CenterSpeciesIds[c]]->sumPairValues(P.cellLattice(), pair_separation[c], pair_displacements[c], out_values + CenterStart[c], Tv);
  }
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::batch_evaluateValue(const RefListWithHead<SoaAoBasisBase<ORBVAL>>& ao_basis_list,
                                                       const RefListWithHead<ParticleSystem>& particle_list,
                                                       int iat,
                                                       OffloadBatchVArray& out_values)
{
  assert(this == &ao_basis_list.getHead());
  auto& basis_head = ao_basis_list.template getDowncastHead<SoaAtomCenteredBasisSet<COT, ORBVAL>>();
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  auto& pset_head = particle_list.getHead();

  size_t Nw = particle_list.size();
  assert(out_values.size(0) == Nw);
  assert(out_values.size(1) == AoBasisSize);

  auto& batch_mem             = basis_head.batch_mem_handle_.fetchResource();
  auto& Cell_shift_list       = batch_mem.Cell_shift_list;
  auto& displacement_list_tr = batch_mem.displacement_list_tr;
  Cell_shift_list.resize(3 * CenterTotal * Nw);
  displacement_list_tr.resize(3 * CenterTotal * Nw);

  fill_walker_center_shifts(particle_list, iat, distTableIndex, ion_set_.R, CenterTotal, Cell_shift_list, displacement_list_tr);
#if defined(MC_COMPLEX)
  Cell_shift_list.syncToDevice();
#endif
  displacement_list_tr.syncToDevice();

  const auto& supercell_lattice = pset_head.cellLattice();
  for (int c = 0; c < CenterTotal; c++)
  {
    const int center_group       = CenterSpeciesIds[c];
    auto species_basis_list = gatherSpeciesBasisRefs(ao_basis_list, center_group);
    AtomicBasisList[center_group]->batch_evaluateV(species_basis_list, supercell_lattice, out_values, displacement_list_tr, Cell_shift_list,
                                       Nw, AoBasisSize, c, CenterStart[c], CenterTotal);
  }
}


template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::evaluateIonGradV(const ParticleSystem& P,
                                                          int iat,
                                                          const ParticleSystem& ion_pset_ptr,
                                                          int ion_index,
                                                          vdl_type& vgl)
{
  auto* restrict gx = vgl.data(1);
  auto* restrict gy = vgl.data(2);
  auto* restrict gz = vgl.data(3);

  for (int ib = 0; ib < AoBasisSize; ib++)
  {
    gx[ib] = 0;
    gy[ib] = 0;
    gz[ib] = 0;
  }

  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);

  const auto& active_position = P.effectivePos(iat);

  PointVec Tv;
  Tv[0] = (ion_set_.R[ion_index][0] - active_position[0]) - pair_displacements[ion_index][0];
  Tv[1] = (ion_set_.R[ion_index][1] - active_position[1]) - pair_displacements[ion_index][1];
  Tv[2] = (ion_set_.R[ion_index][2] - active_position[2]) - pair_displacements[ion_index][2];
  AtomicBasisList[CenterSpeciesIds[ion_index]]->evaluateVdl(P.cellLattice(), pair_separation[ion_index], pair_displacements[ion_index], CenterStart[ion_index], vgl, Tv);
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::evaluateIonGradVDL(const ParticleSystem& P,
                                                            int iat,
                                                            const ParticleSystem& ion_pset_ptr,
                                                            int ion_index,
                                                            vdhdh_type& vdhdh)
{
  auto* restrict gx = vdhdh.data(1);
  auto* restrict gy = vdhdh.data(2);
  auto* restrict gz = vdhdh.data(3);

  auto* restrict hxx = vdhdh.data(4);
  auto* restrict hxy = vdhdh.data(5);
  auto* restrict hxz = vdhdh.data(6);
  auto* restrict hyy = vdhdh.data(7);
  auto* restrict hyz = vdhdh.data(8);
  auto* restrict hzz = vdhdh.data(9);

  auto* restrict d3_xxx = vdhdh.data(10);
  auto* restrict d3_xxy = vdhdh.data(11);
  auto* restrict d3_xxz = vdhdh.data(12);
  auto* restrict d3_xyy = vdhdh.data(13);
  auto* restrict d3_xyz = vdhdh.data(14);
  auto* restrict d3_xzz = vdhdh.data(15);
  auto* restrict d3_yyy = vdhdh.data(16);
  auto* restrict d3_yyz = vdhdh.data(17);
  auto* restrict d3_yzz = vdhdh.data(18);
  auto* restrict d3_zzz = vdhdh.data(19);


  for (int ib = 0; ib < AoBasisSize; ib++)
  {
    gx[ib] = 0;
    gy[ib] = 0;
    gz[ib] = 0;

    hxx[ib] = 0;
    hxy[ib] = 0;
    hxz[ib] = 0;
    hyy[ib] = 0;
    hyz[ib] = 0;
    hzz[ib] = 0;

    d3_xxx[ib] = 0;
    d3_xxy[ib] = 0;
    d3_xxz[ib] = 0;
    d3_xyy[ib] = 0;
    d3_xyz[ib] = 0;
    d3_xzz[ib] = 0;
    d3_yyy[ib] = 0;
    d3_yyz[ib] = 0;
    d3_yzz[ib] = 0;
    d3_zzz[ib] = 0;
  }

  const auto& CenterSpeciesIds(ion_pset_ptr.SpeciesIndex);
  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);


  const auto& active_position = P.effectivePos(iat);

  PointVec Tv;
  Tv[0] = (ion_set_.R[ion_index][0] - active_position[0]) - pair_displacements[ion_index][0];
  Tv[1] = (ion_set_.R[ion_index][1] - active_position[1]) - pair_displacements[ion_index][1];
  Tv[2] = (ion_set_.R[ion_index][2] - active_position[2]) - pair_displacements[ion_index][2];
  AtomicBasisList[CenterSpeciesIds[ion_index]]->evaluateVDHDH(P.cellLattice(), pair_separation[ion_index], pair_displacements[ion_index], CenterStart[ion_index], vdhdh, Tv);
}

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::add(int center_index, std::unique_ptr<COT> aos)
{ AtomicBasisList[center_index] = std::move(aos); }

template<class COT, typename ORBVAL>
void SoaAtomCenteredBasisSet<COT, ORBVAL>::computeSpeciesOffsets()
{
  const auto& species_label_strings = ion_set_.speciesRegistry().speciesLabelList;
  const size_t species_tally  = species_label_strings.size();
  const auto& CenterSpeciesIds(ion_set_.SpeciesIndex);

  std::vector<std::vector<size_t>> local_center_ids(species_tally);
  std::vector<std::vector<size_t>> offsets_by_species(species_tally);
  for (int c = 0; c < CenterTotal; ++c)
  {
    const int s = CenterSpeciesIds[c];
    local_center_ids[s].push_back(c);
    offsets_by_species[s].push_back(CenterStart[c]);
  }

  species_center_lists_.resize(species_tally);
  species_center_offset_lists_.resize(species_tally);

  for (int s = 0; s < species_tally; ++s)
  {
    auto& center_ids = species_center_lists_[s];
    auto& operator_batch = species_center_offset_lists_[s];
    center_ids.resize(local_center_ids[s].size());
    operator_batch.resize(offsets_by_species[s].size());
    for (size_t i = 0; i < center_ids.size(); ++i)
      center_ids[i] = local_center_ids[s][i];
    for (size_t i = 0; i < operator_batch.size(); ++i)
      operator_batch[i] = offsets_by_species[s][i];
    center_ids.syncToDevice();
    operator_batch.syncToDevice();
  }
}

template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<QuinticSplineBatch<MCTraits::WorkFloatType>, CartesianHarmonics<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<QuinticSplineBatch<MCTraits::WorkFloatType>, SphHarmTensor<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<RadialFunctorBatch<SqExpContraction<MCTraits::WorkFloatType>>, CartesianHarmonics<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<RadialFunctorBatch<SqExpContraction<MCTraits::WorkFloatType>>, SphHarmTensor<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<RadialFunctorBatch<ExpLinearCombo<MCTraits::WorkFloatType>>, CartesianHarmonics<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
template class SoaAtomCenteredBasisSet<
    CenterOrbitalSet<RadialFunctorBatch<ExpLinearCombo<MCTraits::WorkFloatType>>, SphHarmTensor<MCTraits::WorkFloatType>>,
    MCTraits::ValueType>;
}
