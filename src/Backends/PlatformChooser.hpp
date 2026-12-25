

#ifndef SIMLIB_PLATFORM_CHOOSER_H
#define SIMLIB_PLATFORM_CHOOSER_H

#include <vector>
#include <string>
#include <config.h>
#include "PortableShared/BackendKinds.hpp"

namespace simlib
{

enum class ChooserKind
{
  CPU_OFFLOAD,
  CPU_OFFLOAD_CUDA,
  CPU_OFFLOAD_SYCL,
};

template<ChooserKind VARIANT>
class PlatformChooser
{
public:
  static const std::vector<std::string> valid_options;
  static BackendKind resolvePlatform(std::string_view value);
};

using CPUOffloadChooser = PlatformChooser<ChooserKind::CPU_OFFLOAD>;

template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD>::valid_options;
template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD_CUDA>::valid_options;
template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD_SYCL>::valid_options;

using CPUOffloadVendorChooser = PlatformChooser<ChooserKind::CPU_OFFLOAD_CUDA>;

}
#endif
