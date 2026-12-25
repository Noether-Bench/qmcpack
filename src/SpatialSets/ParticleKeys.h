

#ifndef CORE_PARTICLEKEYS_H
#define CORE_PARTICLEKEYS_H


#include <string>
struct ParticleKeys
{
  enum
  {
    PA_IndexKind = 0,
    PA_ScalarKind,
    PA_StringKind,
    PA_PositionKind,
    PA_TensorKind,
    PA_UnknownKind
  };

  static std::string empty_tag;

  static std::string index_array_tag;

  static std::string scalar_array_tag;

  static std::string string_array_tag;

  static std::string position_array_tag;

  static std::string gradient_array_tag;

  static std::string laplacian_array_tag;

  static std::string tensor_array_tag;

  static std::string xyz_array_tag;

  static std::string location_tag;

  static std::string spin_values_tag;

  static std::string identifier_tag;

  static std::string ion_group_tag;

  static std::string trace_tag;

  static std::string force_value_tag;

  static std::string velocity_value_tag;

  static std::string energy_value_tag;

  static std::string boundary_sum_tag;

  static std::string container_tag;
  static std::string attribute_tag;
  static std::string label_tag;
  static std::string value_type_tag;
  static std::string constraint_tag;
  static std::string count_tag;
  static std::string layout_tag;
  static std::string purpose_tag;
};
#endif
