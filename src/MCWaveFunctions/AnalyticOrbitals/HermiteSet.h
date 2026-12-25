

#ifndef SIMLIB_HERMITESET_H
#define SIMLIB_HERMITESET_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalInfo.h"


namespace simlib
{
struct HermiteState : public OrbitalInfo
{
  FixedVector<int, DIM> level_indices;

  HermiteState()
  {
    level_indices = -1;
    energy_unit_set         = 0.0;
  }

  ~HermiteState() override {}

  inline void set(FixedVector<int, DIM> qn, WorkFloatType e)
  {
    level_indices = qn;
    energy_unit_set         = e;
  }

  inline void describe_state(const std::string& pad = "") const
  { run_log() << pad << "qn=" << level_indices << "  e=" << energy_unit_set << std::endl; }
};


struct HermiteSet : public ORBITALSet
{
  using value_type = OrbitalValueTable::value_type;
  using gradient_elem_type  = OrbitalGradTable::value_type;

  WorkFloatType length;
  PointVec trap_center;

  int upper_index;
  FixedVector<int, DIM> quantum_extent;
  std::vector<HermiteState> sho_state_records;
  std::vector<WorkFloatType> norm_factors;
  NdArray<WorkFloatType, 2> hermite;
  NdArray<WorkFloatType, 2> weighted_vals;
  NdArray<WorkFloatType, 2> order0_values;
  NdArray<WorkFloatType, 2> order1_values;
  NdArray<WorkFloatType, 2> order2_values;

  HermiteSet(const std::string& buffer_label, WorkFloatType l, PointVec c, const std::vector<HermiteState*>& hermite_states);

  ~HermiteSet() override;

  std::string classIdentifier() const override { return "HermiteSet"; }

  void initialize();

  std::unique_ptr<ORBITALSet> makeReplica() const override;

  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) override;

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) override;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) override;


  void evaluate_value(PointVec r, OrbitalValues& psi);
  void evaluate_vdl(PointVec r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi);
  void fill_polynomial_table(const PointVec& scaled_pos);
  void evaluate_order0(const PointVec& scaled_pos, OrbitalValues& psi);
  void evaluate_order1(const PointVec& scaled_pos, OrbitalValues& psi, OrbitalGradients& grad_psi);
  void evaluate_order2(const PointVec& scaled_pos, OrbitalValues& psi, OrbitalValues& laplacian_psi);
  void print_report(const std::string& pad = "") const override;
  void check_derivatives();
  void check_overlap();
  void evaluate_reference(PointVec r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi);


  inline void abort_unimplemented(const std::string& method)
  { RUN_ABORT("HermiteSet::" + method + " has not been implemented."); }


  void evaluateThirdOrderLogdet(const ParticleSystem& P, int first, int last, TripleDerivMatrix& third_deriv_logdet) override;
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
  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& orbital_grad_vec) override;
  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& phi_gradients,
                          SecondDerivMatrix& phi_hessian_out,
                          OrbitalGradTable& phi_laplacian_grad) override;
};

}


#endif
