

#include "StructEstimator.h"
#include "FarField/FourierDensity.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
StructEstimator::StructEstimator(ParticleSystem& emitter)
{
  sourceParticle = &emitter;
  move_scheme_.set(ACCUMULATE_BIT, 1);
  target_species_count = emitter.speciesRegistry().particleCount();
  KCount       = emitter.getSystemCell().getKVectors().getKPointCount();
  InverseParticles   = 1.0 / static_cast<WorkFloatType>(emitter.particleCount());
  ShellBounds     = emitter.getSystemCell().getKVectors().getShellOffsets();
  ShellCount  = ShellBounds.size() - 1;
  TotalFourier_real.resize(KCount);
  TotalFourier_imag.resize(KCount);
  values.resize(KCount);
  ShellMag.resize(ShellCount);
  InverseShellCounts.resize(ShellCount);
  for (int ks = 0; ks < ShellCount; ks++)
  {
    ShellMag[ks]       = std::sqrt(emitter.getSystemCell().getKVectors().getKMagSquared()[ShellBounds[ks]]);
    InverseShellCounts[ks] = 1.0 / static_cast<WorkFloatType>(ShellBounds[ks + 1] - ShellBounds[ks]);
  }
  collectables_enabled = true;
}

std::unique_ptr<HamiltonianTerm> StructEstimator::makeReplica(ParticleSystem& P) const
{
  std::unique_ptr<StructEstimator> copied_instance = std::make_unique<StructEstimator>(*this);
  copied_instance->collectables_enabled                    = collectables_enabled;
  copied_instance->property_slot_                   = property_slot_;
  return copied_instance;
}

StructEstimator::Result_t StructEstimator::tally_walker_energies(ParticleSystem& P)
{
  std::copy(P.getStructFactor().density_real[0], P.getStructFactor().density_real[0] + KCount, TotalFourier_real.begin());
  std::copy(P.getStructFactor().sk_density_imag[0], P.getStructFactor().sk_density_imag[0] + KCount, TotalFourier_imag.begin());
  for (int i = 1; i < target_species_count; ++i)
    add_range_into(P.getStructFactor().density_real[i], P.getStructFactor().density_real[i] + KCount, TotalFourier_real.begin());
  for (int i = 1; i < target_species_count; ++i)
    add_range_into(P.getStructFactor().sk_density_imag[i], P.getStructFactor().sk_density_imag[i] + KCount, TotalFourier_imag.begin());
  if (collectables_enabled)
  {
    Vector<WorkFloatType>::const_iterator real_iter(TotalFourier_real.begin()), real_part_limit(TotalFourier_real.end());
    Vector<WorkFloatType>::const_iterator imag_iter(TotalFourier_imag.begin()), imag_end(TotalFourier_imag.end());
    for (int i = property_slot_; real_iter != real_part_limit; ++real_iter, ++imag_iter, ++i)
      P.CollectedValues[i] += InverseParticles * ((*real_iter) * (*real_iter) + (*imag_iter) * (*imag_iter));
  }
  else
  {
    Vector<WorkFloatType>::const_iterator real_iter(TotalFourier_real.begin()), real_part_limit(TotalFourier_real.end());
    Vector<WorkFloatType>::const_iterator imag_iter(TotalFourier_imag.begin()), imag_end(TotalFourier_imag.end());
    for (int i = 0; real_iter != real_part_limit; ++real_iter, ++imag_iter, ++i)
      values[i] = InverseParticles * ((*real_iter) * (*real_iter) + (*imag_iter) * (*imag_iter));
  }
  return 0.0;
}

void StructEstimator::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  if (collectables_enabled)
  {
    property_slot_ = estimator_buffer.size();
    std::vector<WorkFloatType> tmp(KCount);
    estimator_buffer.add(tmp.begin(), tmp.end());
  }
  else
  {
    property_slot_ = plist.size();
    for (int i = 0; i < KCount; i++)
    {
      std::stringstream labelBuf;
      labelBuf << "sk_" << i;
      int id = plist.add(labelBuf.str());
    }
  }
}

void StructEstimator::declareObservableSlots(PropertyRecord& plist)
{
  property_slot_ = plist.size();
  for (int i = 0; i < KCount; i++)
  {
    std::stringstream labelBuf;
    labelBuf << "sk_" << i;
    int id = plist.add(labelBuf.str());
  }
}

void StructEstimator::writeObservableValues(PropertyRecord& plist)
{
  if (!collectables_enabled)
    std::copy(values.begin(), values.end(), plist.begin() + property_slot_);
}

void StructEstimator::writeParticleValues(PropertyRecord& plist, int offset)
{
  if (!collectables_enabled)
    std::copy(values.begin(), values.end(), plist.begin() + property_slot_ + offset);
}

void StructEstimator::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  if (collectables_enabled)
  {
    std::vector<int> ndim(1, KCount);
    obs_schema.emplace_back(h5io_group_path{tally_label_});
    auto& h5o = obs_schema.back();
    h5o.set_shape(ndim, property_slot_);

    hsize_t kvec_dims[2];
    kvec_dims[0]          = KCount;
    kvec_dims[1]          = CORE_DIM;
    std::string kvec_path = tally_label_ + "/kpoints";
    hid_t kvec_space     = H5Screate_simple(2, kvec_dims, NULL);
    hid_t kvec_set =
        H5Dcreate(file.getFileHandle(), kvec_path.c_str(), H5T_NATIVE_DOUBLE, kvec_space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t memory_space   = H5Screate_simple(2, kvec_dims, NULL);
    auto* ptr         = &(sourceParticle->getSystemCell().getKVectors().getCartKPoints()[0][0]);
    herr_t ret        = H5Dwrite(kvec_set, H5T_NATIVE_DOUBLE, memory_space, kvec_space, H5P_DEFAULT, ptr);
    H5Dclose(kvec_set);
    H5Sclose(memory_space);
    H5Sclose(kvec_space);
    file.flush();
  }
}

bool StructEstimator::put(xmlNodePtr cur)
{
  CoreAttributeSet xml_attrs;
  std::string h5_switch = "no";
  xml_attrs.add(h5_switch, "hdf5");
  xml_attrs.put(cur);
  if (h5_switch == "yes")
    collectables_enabled = true;
  else
    collectables_enabled = false;
  return true;
}

bool StructEstimator::get(std::ostream& os) const { return true; }
}
