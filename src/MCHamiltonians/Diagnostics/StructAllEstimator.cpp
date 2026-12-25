#include "StructAllEstimator.h"
#include "FarField/FourierDensity.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/AttributeCollection.h"
#include "ConfigDefs.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
namespace simlib
{
StructAllEstimator::StructAllEstimator(ParticleSystem& emitter, ParticleSystem& target)
{
  electron_particle_ref          = &target;
  ion_pset_ptr          = &emitter;
  ElecSpeciesTotal   = electron_particle_ref->speciesRegistry().particleCount();
  IonSpeciesTotal = ion_pset_ptr->speciesRegistry().particleCount();
  move_scheme_.set(ACCUMULATE_BIT, 1);

  KCount      = emitter.getSystemCell().getKVectors().getKPointCount();
  InverseParticles  = 1.0 / static_cast<WorkFloatType>(emitter.particleCount());
  ShellBounds    = emitter.getSystemCell().getKVectors().getShellOffsets();
  ShellCount = ShellBounds.size() - 1;

  TotalFourier_real.resize(KCount);
  TotalFourier_imag.resize(KCount);

  values.resize(3 * KCount);
  ShellMag.resize(ShellCount);
  InverseShellCounts.resize(ShellCount);
  for (int ks = 0; ks < ShellCount; ks++)
  {
    ShellMag[ks]       = std::sqrt(emitter.getSystemCell().getKVectors().getKMagSquared()[ShellBounds[ks]]);
    InverseShellCounts[ks] = 1.0 / static_cast<WorkFloatType>(ShellBounds[ks + 1] - ShellBounds[ks]);
  }
  collectables_enabled = false;
}

std::unique_ptr<HamiltonianTerm> StructAllEstimator::makeReplica(ParticleSystem& P) const
{
  std::unique_ptr<StructAllEstimator> copied_instance = std::make_unique<StructAllEstimator>(*this);
  copied_instance->collectables_enabled                       = collectables_enabled;
  copied_instance->property_slot_                      = property_slot_;
  return copied_instance;
}

void StructAllEstimator::dumpIonIonStructure()
{
  std::stringstream ss;
  ss << " kx ky kz";

  std::ofstream dumpFile;
  std::stringstream dumpBuffer;
  dumpFile.open("rhok_IonIon.dat");
  if (!dumpFile.is_open())
    throw std::runtime_error("StructAllEstimator: could not open rhok_IonIon.dat");
  for (int i = 0; i < IonSpeciesTotal; i++)
    ss << " rho_" << i << "_r"
       << " rho_" << i << "_i";

  dumpBuffer << ss.str() << std::endl;

  for (int k = 0; k < KCount; k++)
  {
    PointVec index_vec = ion_pset_ptr->getSystemCell().getKVectors().getCartKPoints()[k];

    dumpBuffer << index_vec;
    for (int i = 0; i < IonSpeciesTotal; i++)
    {
      double dens_imag(0.0);
      double dens_real(0.0);

      dens_real = ion_pset_ptr->getStructFactor().density_real[i][k];
      dens_imag = ion_pset_ptr->getStructFactor().sk_density_imag[i][k];
      dumpBuffer << " " << dens_real << " " << dens_imag;
    }

    dumpBuffer << std::endl;
  }

  dumpFile << dumpBuffer.str();

  dumpFile.close();
}

StructAllEstimator::Result_t StructAllEstimator::tally_walker_energies(ParticleSystem& P)
{
  WorkFloatType w = bound_walker_->BranchWeight;
  std::copy(P.getStructFactor().density_real[0], P.getStructFactor().density_real[0] + KCount, TotalFourier_real.begin());
  std::copy(P.getStructFactor().sk_density_imag[0], P.getStructFactor().sk_density_imag[0] + KCount, TotalFourier_imag.begin());
  for (int i = 1; i < ElecSpeciesTotal; ++i)
    add_range_into(P.getStructFactor().density_real[i], P.getStructFactor().density_real[i] + KCount, TotalFourier_real.begin());
  for (int i = 1; i < ElecSpeciesTotal; ++i)
    add_range_into(P.getStructFactor().sk_density_imag[i], P.getStructFactor().sk_density_imag[i] + KCount, TotalFourier_imag.begin());

  std::transform(TotalFourier_real.begin(), TotalFourier_real.begin() + KCount, TotalFourier_imag.begin(), values.begin(),
                 [w](WorkFloatType re, WorkFloatType im) { return w * (re * re + im * im); });


  if (collectables_enabled)
  {
    int kc = property_slot_;
    for (int k = 0; k < KCount; k++, kc++)
      P.CollectedValues[kc] += values[k];
    for (int k = 0; k < KCount; k++, kc++)
      P.CollectedValues[kc] += w * TotalFourier_real[k];
    for (int k = 0; k < KCount; k++, kc++)
      P.CollectedValues[kc] += w * TotalFourier_imag[k];
  }
  else
  {
    for (int k = 0; k < KCount; k++)
    {
      values[KCount + 2 * k]     = w * TotalFourier_real[k];
      values[KCount + 2 * k + 1] = w * TotalFourier_imag[k];
    }
  }
  return 0.0;
}

void StructAllEstimator::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  if (collectables_enabled)
  {
    property_slot_ = estimator_buffer.size();
    std::vector<WorkFloatType> tmp(3 * KCount);
    estimator_buffer.add(tmp.begin(), tmp.end());
  }
  else
  {
    property_slot_ = plist.size();
    for (int i = 0; i < KCount; i++)
    {
      std::stringstream labelBuf;
      labelBuf << "rhok_e_e_" << i;
      int id = plist.add(labelBuf.str());
    }

    for (int k = 0; k < KCount; k++)
    {
      std::stringstream realLabel, imagLabel;
      realLabel << "rhok_e_r_" << k;
      imagLabel << "rhok_e_i_" << k;
      int id  = plist.add(realLabel.str());
      int id2 = plist.add(imagLabel.str());
    }
  }
}

void StructAllEstimator::declareObservableSlots(PropertyRecord& plist)
{
  property_slot_ = plist.size();
  for (int i = 0; i < KCount; i++)
  {
    std::stringstream labelBuf;
    labelBuf << "rhok_e_e_" << i;
    int id = plist.add(labelBuf.str());
  }
  for (int k = 0; k < KCount; k++)
  {
    std::stringstream realLabel, imagLabel;
    realLabel << "rhok_e_r_" << k;
    imagLabel << "rhok_e_i_" << k;
    int id  = plist.add(realLabel.str());
    int id2 = plist.add(imagLabel.str());
  }
}

void StructAllEstimator::writeObservableValues(PropertyRecord& plist)
{
  if (!collectables_enabled)
    std::copy(values.begin(), values.end(), plist.begin() + property_slot_);
}

void StructAllEstimator::writeParticleValues(PropertyRecord& plist, int offset)
{
  if (!collectables_enabled)
    std::copy(values.begin(), values.end(), plist.begin() + property_slot_ + offset);
}

void StructAllEstimator::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  if (!collectables_enabled)
    return;

  h5io_group_path h5_group_path{tally_label_};
  obs_schema.emplace_back(h5_group_path / "kpoints");
  auto& ohKVectors = obs_schema.back();
  ohKVectors.appendProperty(const_cast<std::vector<PointVec>&>(ion_pset_ptr->getSystemCell().getKVectors().getCartKPoints()), "value",
                        file);

  std::vector<int> ng(1);
  ng[0] = KCount;
  obs_schema.emplace_back(h5_group_path / "rhok_e_e");
  auto& ohFourierElecElec = obs_schema.back();
  ohFourierElecElec.set_shape(ng, property_slot_);
  obs_schema.emplace_back(h5_group_path / "rhok_e_r");
  auto& ohFourierElecReal = obs_schema.back();
  ohFourierElecReal.set_shape(ng, property_slot_ + KCount);
  obs_schema.emplace_back(h5_group_path / "rhok_e_i");
  auto& ohFourierElecImag = obs_schema.back();
  ohFourierElecImag.set_shape(ng, property_slot_ + 2 * KCount);
}

bool StructAllEstimator::put(xmlNodePtr cur)
{
  CoreAttributeSet xml_attrs;
  std::string h5_switch         = "no";
  std::string write_ion_pair_flag = "no";

  xml_attrs.add(h5_switch, "hdf5");
  xml_attrs.add(write_ion_pair_flag, "writeionion");
  xml_attrs.put(cur);
  if (h5_switch == "yes")
    collectables_enabled = true;
  else
    collectables_enabled = false;
  run_log() << "collectables_enabled= " << collectables_enabled << "\n";

  if (write_ion_pair_flag == "Yes" || write_ion_pair_flag == "yes")
  {
    run_log() << "SkAll:  dumpIonIonStructure()\n";
    dumpIonIonStructure();
  }
  return true;
}

bool StructAllEstimator::get(std::ostream& os) const
{
  run_log() << std::fixed;
  run_log() << "\n";
  run_log() << "  StructAllEstimator Settings:\n";
  run_log() << "  ========================\n";
  run_log() << "    ElecSpeciesTotal " << std::setw(10) << std::setprecision(4) << ElecSpeciesTotal << "\n";
  run_log() << "  IonSpeciesTotal " << std::setw(10) << std::setprecision(4) << IonSpeciesTotal << "\n";
  run_log() << "           KCount " << std::setw(10) << std::setprecision(4) << KCount << "\n";
  run_log() << "      ShellCount " << std::setw(10) << std::setprecision(4) << ShellCount << "\n";

  return true;
}
}
