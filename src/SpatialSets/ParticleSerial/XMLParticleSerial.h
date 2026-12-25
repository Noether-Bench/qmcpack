

#ifndef CORE_PARTICLE_SERIAL_XML_UTILITY_H
#define CORE_PARTICLE_SERIAL_XML_UTILITY_H

#include "CoreData/CoreElementBase.h"
#include "CoreData/PeriodicFileSpec.h"
#include "SpatialSets/ParticleSystem.h"

namespace simlib
{
class ArrayRegistry : public ParticleKeys
{
  std::map<std::string, int> ArrayTypeMap;
  std::map<std::string, CoreElementBase*> AttribRegistry;

public:
  ArrayRegistry()
  {
    ArrayTypeMap[ParticleKeys::index_array_tag]  = PA_IndexKind;
    ArrayTypeMap[ParticleKeys::scalar_array_tag] = PA_ScalarKind;
    ArrayTypeMap[ParticleKeys::string_array_tag] = PA_StringKind;
    ArrayTypeMap[ParticleKeys::position_array_tag]    = PA_PositionKind;
    ArrayTypeMap[ParticleKeys::tensor_array_tag] = PA_TensorKind;
  }


  template<typename AT>
  void add(ParticleArray<AT>& pa)
  {
    if (auto it = AttribRegistry.find(pa.displayName()); it == AttribRegistry.end())
      AttribRegistry[pa.displayName()] = &pa;
  }

  inline int getArrayType(const std::string& kind_name) { return ArrayTypeMap[kind_name]; }

  template<typename AT>
  ParticleArray<AT>* lookupAttribute(const std::string& kind_name, const std::string& array_name)
  {
    using array_type = ParticleArray<AT>;
    if (const auto it = AttribRegistry.find(array_name); it != AttribRegistry.end())
      return dynamic_cast<array_type*>(it->second);
    throw std::runtime_error("ArrayRegistry::lookupAttribute Unknown attribute " + array_name + "\n");
  }
};

class XMLParticleReader : public ParticleKeys
{
  using ParticleSetType     = ParticleSystem;
  using ParticleIntList  = ParticleSetType::ParticleIntList;
  using ParticleRealList = ParticleSetType::ParticleRealList;
  using ParticleCoordList    = ParticleSetType::ParticleCoordList;
  using ParticleTensorList = ParticleSetType::ParticleTensorList;

  ParticleSetType& parsed_object_;
  ArrayRegistry ref_array_registry;

  void readParticleSlice(xmlNodePtr cur, int input_begin, int copy_count, int output_start_index);

  void verifyGrouping(int nat, const std::vector<int>& particles_per_group) const;

public:
  XMLParticleReader(ParticleSetType& pset_arg);

  bool loadFromXmlNode(xmlNodePtr cur);

  bool reset(xmlNodePtr cur);
};

class XMLParticleEmitter : public ParticleKeys, public PeriodicFileSpec
{
  using ParticleSetType     = ParticleSystem;
  using ParticleIntList  = ParticleSetType::ParticleIntList;
  using ParticleRealList = ParticleSetType::ParticleRealList;
  using ParticleCoordList    = ParticleSetType::ParticleCoordList;
  using ParticleTensorList = ParticleSetType::ParticleTensorList;

  ParticleSetType& parsed_object_;
  ArrayRegistry ref_array_registry;
  std::string FilePrefix;
  std::vector<std::string> SpeciesLabels;

public:
  XMLParticleEmitter(ParticleSetType& pin);

  ~XMLParticleEmitter() override;

  void reset(const char* file_prefix, bool append = false) override;

  void print_report(int iter) override;

  void closeOutBlock() override {}

  bool put(xmlNodePtr cur) override;

  void get(std::ostream& os, int out_level) const;

  xmlNodePtr buildNode(bool with_lattice);

private:
};
}

#endif
