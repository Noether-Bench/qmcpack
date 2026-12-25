

#ifndef SIMLIB_SOA_LINEARCOMBO_ORBITAL_BUILDER_H
#define SIMLIB_SOA_LINEARCOMBO_ORBITAL_BUILDER_H

#include <map>
#include "MCWaveFunctions/AoBasisBase.h"
#include "MCWaveFunctions/ATOMIC_ORBITAL/LinearComboOrbitalSet.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"

namespace simlib
{
class LinearComboOrbitalBuilder : public OrbitalSetBuilder
{
public:
  using BuilderBasis_t = LinearComboOrbitalSet::localized_set_type;
  LinearComboOrbitalBuilder(ParticleSystem& els, ParticleSystem& ion_pset_ptr, MpiContext& comm, xmlNodePtr cur);
  ~LinearComboOrbitalBuilder() override;
  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

  using BasisRegistry = std::map<std::string, std::unique_ptr<BuilderBasis_t>>;
  const BasisRegistry& getBasisRegistry() const { return basis_registry_; }

protected:
  ParticleSystem& targetParticle;
  ParticleSystem& sourceParticle;
  std::map<std::string, std::unique_ptr<BuilderBasis_t>> basis_registry_;
  bool cuspEnabled;
  std::string archive_path;
  FixedVector<int, 3> PeriodicCopies;
  PointVec BoundaryTwist;
  Vector<ValueType, PageLockedMappedAllocator<ValueType>> ImagePhases;
  NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>> ImageShifts;
  FullTensor<double, 3> PeriodicCell;

  bool needsCuspFix;
  std::string offloadMode;

  template<int I, int J>
  std::unique_ptr<BuilderBasis_t> buildBasisFromXmlNode(xmlNodePtr cur) const;

  template<int I, int J>
  std::unique_ptr<BuilderBasis_t> buildBasisFromH5() const;

  Vector<WorkFloatType> Occ;
  bool loadOrbitalCoeffs(LinearComboOrbitalSet& spo, xmlNodePtr cur);
  bool assignOccupation(LinearComboOrbitalSet& spo, xmlNodePtr occupancy_node);
  bool assignCoefsFromXml(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr);
  bool putSpinorFromHdf(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr);
  bool assignPbcCoefsFromH5(LinearComboOrbitalSet& spo, xmlNodePtr coeff_ptr);
  void ReadFullCoefficients(h5io_store& hin,
                           int spin_dataset_id,
                           PointVec& BoundaryTwist,
                           Table2D<std::complex<WorkFloatType>>& coef_buffer,
                           bool IsMultiDeterminant);
  void ReadFullCoefficients(h5io_store& hin, int spin_dataset_id, PointVec& BoundaryTwist, Table2D<WorkFloatType>& real_coefs, bool ExpansionFlag);
  void ComputeImageShiftsAndPhases(
      PointVec BoundaryTwist,
      Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>>& OutImagePhases,
      NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& OutImageShifts);
  void ComputeImageShiftsAndPhases(
      PointVec BoundaryTwist,
      Vector<std::complex<WorkFloatType>, PageLockedMappedAllocator<std::complex<WorkFloatType>>>& OutImagePhases,
      NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>& OutImageShifts);
  void fetchRealCoefsFromH5(h5io_store& hin,
                            const std::string& datasetPath,
                            Table2D<LinearComboOrbitalBuilder::WorkFloatType>& real_coefs) const;

private:
  std::unique_ptr<BuilderBasis_t> parseBasisFromXml(xmlNodePtr cur, xmlNodePtr parent) const;

  std::unique_ptr<BuilderBasis_t> readBasisFromH5(xmlNodePtr parent) const;
  int resolveRadialKind(xmlNodePtr cur) const;
};


}
#endif
