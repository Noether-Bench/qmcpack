

#ifndef SIMLIB_COMPOSITE_ORBITALSET_H
#define SIMLIB_COMPOSITE_ORBITALSET_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/AoBasisBase.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilderFactory.h"

namespace simlib
{

template<typename T>
class CompositeOrbitalSet : public OrbitalSetT<T>
{
public:
  using ORBITALSet = OrbitalSetT<T>;

  using OrbitalValues = typename ORBITALSet::OrbitalValues;
  using OrbitalValueTable = typename ORBITALSet::OrbitalValueTable;
  using OrbitalGradients  = typename ORBITALSet::OrbitalGradients;
  using OrbitalGradTable  = typename ORBITALSet::OrbitalGradTable;
  using SecondDerivMatrix  = typename ORBITALSet::SecondDerivMatrix;
  using TripleDerivMatrix   = typename ORBITALSet::TripleDerivMatrix;

  const std::vector<std::unique_ptr<ORBITALSet>> wf_dependent_operators;
  std::vector<OrbitalValues> component_value_buf;
  std::vector<OrbitalGradients> component_grad_buf;
  std::vector<OrbitalValues> component_laplace_buf;
  std::vector<OrbitalValues> component_spin_buf;
  std::vector<int> component_starts;

  CompositeOrbitalSet(const std::string& buffer_label, std::vector<std::unique_ptr<ORBITALSet>>&& wf_dependent_operators);
  CompositeOrbitalSet(const CompositeOrbitalSet& other);
  ~CompositeOrbitalSet() override;

  std::string classIdentifier() const override { return "CompositeOrbitalSet"; }

  void print_report();


  std::unique_ptr<ORBITALSet> makeReplica() const override;

  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) override;

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) override;

  void evaluateVDL_spin(const ParticleSystem& P,
                        int iat,
                        OrbitalValues& psi,
                        OrbitalGradients& grad_psi,
                        OrbitalValues& laplacian_psi,
                        OrbitalValues& spin_grad_psi) override;

  inline void abort_unimplemented(const std::string& method)
  { RUN_ABORT("CompositeOrbitalSet::" + method + " has not been implemented"); }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) override;
  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& second_deriv_logdet) override;
  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& second_deriv_logdet,
                            TripleDerivMatrix& third_deriv_logdet) override;
};

struct CompositeOrbitalSetBuilder : public OrbitalSetBuilder
{
  CompositeOrbitalSetBuilder(MpiContext& comm, const OrbitalSetBuilderFactory& component_factory)
      : OrbitalSetBuilder("Composite", comm), orbitalset_builder_factory_(component_factory)
  {}

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

  std::unique_ptr<ORBITALSet> createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& input) override;

  const OrbitalSetBuilderFactory& orbitalset_builder_factory_;
};
}

#endif
