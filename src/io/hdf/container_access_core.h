

#ifndef SIMLIB_CONTAINER_ACCESS_CORE_H
#define SIMLIB_CONTAINER_ACCESS_CORE_H

#include <sstream>
#include "container_access.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/CoreArray.h"

namespace simlib
{
template<typename T, class MEMPOOL>
struct container_access<Vector<T, MEMPOOL>>
{
  using element_type = T;
  using CT           = Vector<T, MEMPOOL>;

  template<typename I>
  inline static void resize(CT& ref, I* n, int d)
  {
    size_t nt = d > 0 ? 1 : 0;
    for (int i = 0; i < d; ++i)
      nt *= n[i];
    ref.resize(nt);
  }

  inline static size_t elementCount(const CT& ref) { return ref.size(); }

  inline static auto dataPointer(CT& ref) { return ref.data(); }
};

template<typename T, class MEMPOOL>
struct container_access<Table2D<T, MEMPOOL>>
{
  using element_type = T;
  using CT           = Table2D<T, MEMPOOL>;

  template<typename I>
  inline static void resize(CT& ref, I* n, int d)
  {
    if (d != 2)
    {
      std::ostringstream failure_message;
      failure_message << "Table2D cannot be resized. Requested num_dims = " << d << std::endl;
      throw std::runtime_error(failure_message.str());
    }
    ref.resize(n[0], n[1]);
  }

  inline static size_t elementCount(const CT& ref) { return ref.size(); }

  inline static auto dataPointer(CT& ref) { return ref.data(); }
};

template<typename T, unsigned D>
struct container_access<NdArray<T, D>>
{
  using element_type = T;
  using CT           = NdArray<T, D>;

  template<typename I>
  inline static void resize(CT& ref, I* n, int d)
  {
    if (d != D)
    {
      std::ostringstream failure_message;
      failure_message << "NdArray<T, " << D << "> cannot be resized. Requested num_dims = " << d << std::endl;
      throw std::runtime_error(failure_message.str());
    }
    ref.resize(n);
  }

  inline static size_t elementCount(const CT& ref) { return ref.size(); }

  inline static auto dataPointer(CT& ref) { return ref.data(); }
};

}
#endif
