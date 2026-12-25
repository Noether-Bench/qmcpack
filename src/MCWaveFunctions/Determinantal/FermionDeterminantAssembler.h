

#ifndef SIMLIB_FERMION_DETERMINANT_ASSEMBLER_H
#define SIMLIB_FERMION_DETERMINANT_ASSEMBLER_H

#include <vector>
#include "ConfigDefs.h"
#include "PsiPartBuilder.h"
#include <hdf/h5io_store.h>

namespace simlib
{
class TrialWF;
class SlaterDeterminantBase;
struct ConfigData;
template<typename T>
class OrbitalSetT;
using ORBITALSet = OrbitalSetT<MCTraits::BasePrecisionTypes::ValueType>;
class OrbitalSetBuilder;
class OrbitalSetBuilderFactory;
struct det_config;

class FermionDeterminantAssembler : public PsiPartBuilder
{
public:
  FermionDeterminantAssembler(MpiContext& comm,
                   OrbitalSetBuilderFactory& component_factory,
                   ParticleSystem& els,
                   TrialWF& psi,
                   const ParticleSetDict& walker_particle_sets);

  std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) override;

private:
  using OrbitalSetList = std::vector<std::unique_ptr<ORBITALSet>>;

  OrbitalSetBuilderFactory& orbitalset_builder_factory_;
  TrialWF& resultPsi;
  const ParticleSetDict& particlePool;

  std::unique_ptr<SlaterDeterminantBase> parseDeterminant(xmlNodePtr cur,
                                                       int det_channel_id,
                                                       OrbitalSetList& unique_orbitalsets);

  std::unique_ptr<PsiPart> makeMultiDetTable(xmlNodePtr cur,
                                                       ParticleSystem& target_particle_handle,
                                                       OrbitalSetList&& orbital_clones,
                                                       const bool spinor_flag,
                                                       const std::string& multidet_method) const;


  bool loadConfigList(xmlNodePtr cur,
                   std::vector<std::vector<det_config>>& uniqueConfs,
                   std::vector<std::vector<size_t>>& CoeffIndexMap,
                   std::vector<std::string>& CoeffLabels,
                   std::vector<ValueType>& weights_tag,
                   bool& coeffsOptimizable,
                   const std::vector<int>& particles_in_group,
                   std::unique_ptr<ConfigData>& spin_adapted_ptr) const;

  bool loadConfigListHdf(xmlNodePtr cur,
                     std::vector<std::vector<det_config>>& uniqueConfs,
                     std::vector<std::vector<size_t>>& CoeffIndexMap,
                     std::vector<std::string>& CoeffLabels,
                     std::vector<ValueType>& weights_tag,
                     bool& coeffsOptimizable,
                     const std::vector<int>& particles_in_group) const;

  template<typename VT,
           std::enable_if_t<(std::is_same<VT, ValueType>::value) && (std::is_floating_point<VT>::value), int> = 0>
  void loadCoeffs(h5io_store& hin, std::vector<VT>& ci_coeff, size_t coeff_count, int excitation_order) const
  {
    std::string datasetBase;
    if (excitation_order == 0)
      datasetBase = "Amplitude";
    else
      datasetBase = "Coeff_" + std::to_string(excitation_order);

    hin.read(ci_coeff, datasetBase);
  }

  template<typename VT,
           std::enable_if_t<(std::is_same<VT, ValueType>::value) &&
                                (std::is_same<VT, std::complex<typename VT::value_type>>::value),
                            int> = 0>
  void loadCoeffs(h5io_store& hin, std::vector<VT>& ci_coeff, size_t coeff_count, int excitation_order) const
  {
    std::string datasetBase;
    std::vector<double> CIcoeff_real;
    std::vector<double> CIcoeff_imag;
    CIcoeff_imag.resize(coeff_count);
    CIcoeff_real.resize(coeff_count);
    fill(CIcoeff_imag.begin(), CIcoeff_imag.end(), 0.0);

    std::string dataset_base;
    if (excitation_order == 0)
      datasetBase = "Amplitude";
    else
      datasetBase = "Coeff_" + std::to_string(excitation_order);


    hin.read(CIcoeff_real, datasetBase);

    datasetBase = datasetBase + "_imag";
    if (!hin.loadValue(CIcoeff_imag, datasetBase))
      run_log() << "Amplitude_imag not found in h5. Set to zero." << std::endl;

    for (size_t i = 0; i < coeff_count; i++)
      ci_coeff[i] = VT(CIcoeff_real[i], CIcoeff_imag[i]);
  }
};

}
#endif
