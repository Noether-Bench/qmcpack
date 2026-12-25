

#include "ElecIonJastrowSoA.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "WorkspacePool.h"

namespace simlib
{

template<typename T>
struct ElecIonJastrowBatchMem : public ReusableObject
{
  Vector<char, PageLockedMappedAllocator<char>> host_device_xfer;
  Vector<T, PageLockedMappedAllocator<T>> batch_output_values;
  Vector<int, PageLockedMappedAllocator<int>> batch_moved_index;
  SeparationTable::DeviceVector batch_virtual_dists;
  SeparationTable::PinnedByteStaging batch_dist_staging;

  ElecIonJastrowBatchMem() : ReusableObject("ElecIonJastrowBatchMem") {}

  ElecIonJastrowBatchMem(const ElecIonJastrowBatchMem&) : ElecIonJastrowBatchMem() {}

  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<ElecIonJastrowBatchMem>(*this); }

  void resize_moved_index(size_t size)
  {
    if (batch_moved_index.size() < size)
    {
      batch_moved_index.resize(size, -1);
      batch_moved_index.syncToDevice();
    }
  }
};

template<typename T>
ElecIonJastrowSoA<T>::ElecIonJastrowSoA(const std::string& obj_name, const ParticleSystem& ion_pset_ptr, ParticleSystem& els, bool offload_enabled)
    : PsiPart(obj_name),
      offload_enabled_(offload_enabled),
      distTableID(els.attachDistTable(ion_pset_ptr, offload_enabled ? DistTableMode::NO_MODES : DistTableMode::VP_FULL_TABLE_HOST)),
      IonPopulation(ion_pset_ptr.particleCount()),
      NumElec(els.particleCount()),
      GroupCount(ion_pset_ptr.species_total()),
      IonSet(ion_pset_ptr)
{
  if (estimator_name_.empty())
    throw std::runtime_error("ElecIonJastrowSoA object name cannot be empty!");

  if (offload_enabled_)
    assert(ion_pset_ptr.getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD);

  initialize(els);

  source_species_ids.resize(IonPopulation);
  int count = 0;
  for (int ig = 0; ig < GroupCount; ig++)
    for (int j = ion_pset_ptr.first(ig); j < ion_pset_ptr.last(ig); j++)
      source_species_ids[count++] = ig;
  assert(count == IonPopulation);
  source_species_ids.syncToDevice();
}

template<typename T>
ElecIonJastrowSoA<T>::~ElecIonJastrowSoA() = default;

template<typename T>
void ElecIonJastrowSoA<T>::registerResources(WorkspacePool& resource_bundle) const
{ resource_bundle.registerWorkspace(std::make_unique<ElecIonJastrowBatchMem<WorkFloatType>>()); }

template<typename T>
void ElecIonJastrowSoA<T>::borrowResource(WorkspacePool& resource_bundle,
                                      const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head          = component_ref_list.getDowncastHead<ElecIonJastrowSoA<T>>();
  wfc_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<ElecIonJastrowBatchMem<WorkFloatType>>();
}

template<typename T>
void ElecIonJastrowSoA<T>::returnResource(WorkspacePool& resource_bundle,
                                      const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<ElecIonJastrowSoA<T>>();
  resource_bundle.returnWorkspace(wfc_head.batch_mem_handle_);
}

template<typename T>
void ElecIonJastrowSoA<T>::batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                                        const RefListWithHead<const ProbeParticleSet>& vp_group,
                                        std::vector<std::vector<ValueType>>& ratio_values) const
{
  if (!offload_enabled_)
  {
    PsiPart::batch_computeRatios(component_ref_list, vp_group, ratio_values);
    return;
  }

  if (component_ref_list.size() == 0)
    return;
  auto& wfc_head        = component_ref_list.getDowncastHead<ElecIonJastrowSoA<T>>();
  auto& virtual_particle_head         = vp_group.getHead();
  const auto& batch_refIdx = virtual_particle_head.getBatchRefIdx();
  auto& batch_buffers            = wfc_head.batch_mem_handle_.fetchResource();
  auto& batch_output_values           = batch_buffers.batch_output_values;
  auto& batch_moved_index      = batch_buffers.batch_moved_index;
  const int nw            = component_ref_list.size();

  const size_t vp_total = batch_refIdx.size();
  batch_output_values.resize(vp_total);
  batch_buffers.resize_moved_index(vp_total);

  if (auto it = std::find_if(GroupProfiles.begin(), GroupProfiles.end(), [](const auto* p) { return p != nullptr; });
      it != GroupProfiles.end())
  {
    const auto sep_tables     = ProbeParticleSet::gatherDistTableRefs(vp_group, wfc_head.distTableID);
    const auto pos_store_list = ProbeParticleSet::gatherCoordsRefs(vp_group);
    sep_tables.getHead().batch_evalSeparations(sep_tables, pos_store_list, batch_buffers.batch_virtual_dists, batch_buffers.batch_dist_staging);

    const size_t row_stride = paddedElemCount<WorkFloatType>(wfc_head.IonPopulation);
    (*it)->batch_evaluateV(GroupCount, GroupProfiles.data(), wfc_head.IonPopulation, source_species_ids.data(), vp_total, batch_moved_index.data(),
                        batch_buffers.batch_virtual_dists.data(), row_stride, batch_output_values.data(), batch_buffers.host_device_xfer);
  }

  size_t ivp = 0;
  for (int iw = 0; iw < nw; ++iw)
  {
    const size_t vp_count = vp_group[iw].particleCount();
    auto& wfc             = component_ref_list.getDowncastElement<ElecIonJastrowSoA<T>>(iw);
    const auto* ref_index = batch_refIdx.data() + ivp;
    std::transform(ref_index, ref_index + vp_count, batch_output_values.data() + ivp, ratio_values[iw].begin(),
                   [&wfc](const auto ref, const auto vp_u) { return std::exp(wfc.Vat[ref] - vp_u); });
    ivp += vp_count;
  }
  assert(ivp == vp_total);
}

template<typename T>
void ElecIonJastrowSoA<T>::verifyInvariants() const
{
  if (std::any_of(ElecIonProfiles.begin(), ElecIonProfiles.end(), [](auto* ptr) { return ptr == nullptr; }))
    run_warning() << "One-body Correlator \"" << estimator_name_ << "\" doesn't cover all the particle pairs. "
                  << "Consider fusing multiple entries if they are of the same type for optimal code performance."
                  << std::endl;
}

template class ElecIonJastrowSoA<MCTraits::WorkFloatType>;
}
