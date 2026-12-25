

#include "PlatformChooser.hpp"
#include <config.h>
#include <stdexcept>

namespace simlib
{

template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD>::valid_options{"", "yes", "no",
                                                                                               "device_math", "cpu"};

template<>
BackendKind PlatformChooser<ChooserKind::CPU_OFFLOAD>::resolvePlatform(std::string_view value)
{
  if (value.empty() || value == "yes" || value == "device_math")
    return BackendKind::OPENMP_OFFLOAD;
  else
    return BackendKind::CPU;
}

template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD_CUDA>::valid_options{"",          "yes",
                                                                                                    "no",        "cuda",
                                                                                                    "device_math", "cpu"};

template<>
BackendKind PlatformChooser<ChooserKind::CPU_OFFLOAD_CUDA>::resolvePlatform(std::string_view value)
{
  if (value.empty() || value == "yes" || value == "cuda")
    return BackendKind::CUDA;
  else if (value == "device_math")
    return BackendKind::OPENMP_OFFLOAD;
  else
    return BackendKind::CPU;
}

template<>
const std::vector<std::string> PlatformChooser<ChooserKind::CPU_OFFLOAD_SYCL>::valid_options{"",          "yes",
                                                                                                    "no",        "sycl",
                                                                                                    "device_math", "cpu"};

template<>
BackendKind PlatformChooser<ChooserKind::CPU_OFFLOAD_SYCL>::resolvePlatform(std::string_view value)
{
  if (value == "sycl")
    throw std::runtime_error("Cannot access PORTABLE_STANDARD code path. Executables are built with ENABLE_SYCL=OFF.");
  if (value.empty() || value == "yes" || value == "device_math")
    return BackendKind::OPENMP_OFFLOAD;
  else
    return BackendKind::CPU;
}

}
