

#ifndef SIMLIB_PSIPARTBUILDER_H
#define SIMLIB_PSIPARTBUILDER_H

#include <map>
#include <memory>
#include <string>
#include "Transport/MpiContextHolder.h"
#include "MCWaveFunctions/PsiPart.h"

namespace simlib
{
class PsiPartBuilder : public MpiContextHolder
{
public:
  using WorkFloatType  = PsiPart::WorkFloatType;
  using ValueType = PsiPart::ValueType;
  using PointVec   = PsiPart::PointVec;
  using SpatialDeriv  = PsiPart::SpatialDeriv;
  using ParticleSetDict   = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

  static std::string psi_root_tag;
  static std::string optparam_tag;
  static std::string dist_table_tag;
  static std::string correlation_tag;
  static std::string det_group_tag;
  static std::string slater_tag;
  static std::string single_det_tag;
  static std::string release_node_tag;
  static std::string orbital_tag;
  static std::string orbitalset_tag;
  static std::string multi_det_tag;


  PsiPartBuilder(MpiContext& comm, ParticleSystem& p, const std::string_view impl_type_name = "")
      : MpiContextHolder(comm), targetParticle(p), inputNode(NULL), impl_type_name_(impl_type_name)
  {}

  virtual ~PsiPartBuilder() = default;
  virtual std::unique_ptr<PsiPart> assembleComponent(xmlNodePtr cur) = 0;

protected:
  ParticleSystem& targetParticle;
  xmlNodePtr inputNode;
  const std::string impl_type_name_;
};

}
#endif
