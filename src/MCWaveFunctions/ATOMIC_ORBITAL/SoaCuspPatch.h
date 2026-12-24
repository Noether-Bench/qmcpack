

#ifndef SIMLIB_SOA_CUSPPATCH_H
#define SIMLIB_SOA_CUSPPATCH_H

#include "ConfigDefs.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"

namespace simlib
{
template<typename T>
class RadialSplineBasis;

class SoaCuspPatch
{
  using ValueType   = MCTraits::ValueType;
  using WorkFloatType    = MCTraits::WorkFloatType;
  using VDLVector   = SoaStorage<ValueType, 5>;
  using OrbitalValueTable = ORBITALSet::OrbitalValueTable;
  using OrbitalGradTable  = ORBITALSet::OrbitalGradTable;
  using OrbitalGradients  = ORBITALSet::OrbitalGradients;
  using OrbitalValues = ORBITALSet::OrbitalValues;
  using PointVec     = ParticleSystem::PointVec;

  size_t CenterTotal;
  size_t TargetTotal;
  const int distTableIndex;
  const size_t MaxOrbitalCount;

  using COT = RadialSplineBasis<WorkFloatType>;

  std::vector<std::shared_ptr<const COT>> AtomicBasisList;

  Table2D<WorkFloatType> myVDL;

public:
  SoaCuspPatch(ParticleSystem& ion_pset_ptr, ParticleSystem& els, size_t orbitals_in_set);

  SoaCuspPatch(const SoaCuspPatch& a);

  void evaluateVdl(const ParticleSystem& P, int iat, VDLVector& vgl);

  void evaluate_vdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi);

  void evaluate_vdl(const ParticleSystem& P, int iat, int idx, OrbitalValueTable& psi, OrbitalGradTable& grad_psi, OrbitalValueTable& laplacian_psi);

  void sumPairValues(const ParticleSystem& P, int iat, OrbitalValues& psi);

  void add(int center_index, std::unique_ptr<COT> aos);

  void addVDL(const ParticleSystem& P, int iat, VDLVector& vgl) { evaluateVdl(P, iat, vgl); }
  void addPsi(const ParticleSystem& P, int iat, OrbitalValues& psi) { sumPairValues(P, iat, psi); }
  void add_vdl(const ParticleSystem& P, int iat, int idx, OrbitalValueTable& out_values, OrbitalGradTable& grad_psi, OrbitalValueTable& laplacian_psi)
  { evaluate_vdl(P, iat, idx, out_values, grad_psi, laplacian_psi); }
  void add_vector_vdl(const ParticleSystem& P, int iat, OrbitalValues& out_values, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
  { evaluate_vdl(P, iat, out_values, grad_psi, laplacian_psi); }
};
}
#endif
