

#ifndef CORE_FIXED_META_H
#define CORE_FIXED_META_H


namespace simlib
{

template<class T, unsigned D>
struct FixedVector;
template<class T, unsigned D>
class FullTensor;
template<class T, unsigned D>
class SymmetricTensor;
template<class T, unsigned D>
class SkewTensor;
template<class T, unsigned D1, unsigned D2>
class FixedTable2D;

template<class T1, class T2, class OP>
struct AssignDispatch
{};
template<class T1, class T2, class OP>
struct BinaryDispatch
{};

template<class T1, class T2>
struct DotDispatch
{};
}

#include <cassert>
#define DebugCheck(condition) assert(condition)
#include "CoreContainers/FixedVectorOps.h"
#include "CoreContainers/FullTensorOps.h"
#include "CoreContainers/FixedVectorFullTensorOps.h"
#include "CoreContainers/FixedTable2DOps.h"


#define CORE_META_BINARY_OPERATORS(TMPL, FUNC, TAG)                                                  \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  struct BinaryResult<TMPL<T1, D>, TMPL<T2, D>, TAG>                                                  \
  {                                                                                                   \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D>;                               \
  };                                                                                                  \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  inline typename BinaryResult<TMPL<T1, D>, TMPL<T2, D>, TAG>::Elem_t FUNC(const TMPL<T1, D>& v1,     \
                                                                           const TMPL<T2, D>& v2)     \
  {                                                                                                   \
    return BinaryDispatch<TMPL<T1, D>, TMPL<T2, D>, TAG>::apply(v1, v2, TAG());                             \
  }                                                                                                   \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  struct BinaryResult<TMPL<T1, D>, T2, TAG>                                                           \
  {                                                                                                   \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D>;                               \
  };                                                                                                  \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  struct BinaryResult<T1, TMPL<T2, D>, TAG>                                                           \
  {                                                                                                   \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D>;                               \
  };                                                                                                  \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  inline typename BinaryResult<TMPL<T1, D>, T2, TAG>::Elem_t FUNC(const TMPL<T1, D>& v1, const T2& x) \
  {                                                                                                   \
    return BinaryDispatch<TMPL<T1, D>, T2, TAG>::apply(v1, x, TAG());                                       \
  }                                                                                                   \
                                                                                                      \
  template<class T1, class T2, unsigned D>                                                            \
  inline typename BinaryResult<T1, TMPL<T2, D>, TAG>::Elem_t FUNC(const T1& x, const TMPL<T2, D>& v2) \
  {                                                                                                   \
    return BinaryDispatch<T1, TMPL<T2, D>, TAG>::apply(x, v2, TAG());                                       \
  }

#define CORE_META_ACCUM_OPERATORS(TMPL, FUNC, TAG)                \
                                                                   \
  template<class T1, class T2, unsigned D>                         \
  inline TMPL<T1, D>& FUNC(TMPL<T1, D>& v1, const TMPL<T2, D>& v2) \
  {                                                                \
    AssignDispatch<TMPL<T1, D>, TMPL<T2, D>, TAG>::apply(v1, v2, TAG()); \
    return v1;                                                     \
  }                                                                \
                                                                   \
  template<class T1, class T2, unsigned D>                         \
  inline TMPL<T1, D>& FUNC(TMPL<T1, D>& v1, const T2& v2)          \
  {                                                                \
    AssignDispatch<TMPL<T1, D>, T2, TAG>::apply(v1, v2, TAG());          \
    return v1;                                                     \
  }

#define CORE_FIXEDTAB_BINARY_OPERATORS(TMPL, FUNC, TAG)                                                          \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  struct BinaryResult<TMPL<T1, D1, D2>, TMPL<T2, D1, D2>, TAG>                                                   \
  {                                                                                                              \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D1, D2>;                                     \
  };                                                                                                             \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  inline typename BinaryResult<TMPL<T1, D1, D2>, TMPL<T2, D1, D2>, TAG>::Elem_t FUNC(const TMPL<T1, D1, D2>& v1, \
                                                                                     const TMPL<T2, D1, D2>& v2) \
  {                                                                                                              \
    return BinaryDispatch<TMPL<T1, D1, D2>, TMPL<T2, D1, D2>, TAG>::apply(v1, v2, TAG());                              \
  }                                                                                                              \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  struct BinaryResult<TMPL<T1, D1, D2>, T2, TAG>                                                                 \
  {                                                                                                              \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D1, D2>;                                     \
  };                                                                                                             \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  struct BinaryResult<T1, TMPL<T2, D1, D2>, TAG>                                                                 \
  {                                                                                                              \
    using Elem_t = TMPL<typename BinaryResult<T1, T2, TAG>::Elem_t, D1, D2>;                                     \
  };                                                                                                             \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  inline typename BinaryResult<TMPL<T1, D1, D2>, T2, TAG>::Elem_t FUNC(const TMPL<T1, D1, D2>& v1, const T2& x)  \
  {                                                                                                              \
    return BinaryDispatch<TMPL<T1, D1, D2>, T2, TAG>::apply(v1, x, TAG());                                             \
  }                                                                                                              \
                                                                                                                 \
  template<class T1, class T2, unsigned D1, unsigned D2>                                                         \
  inline typename BinaryResult<T1, TMPL<T2, D1, D2>, TAG>::Elem_t FUNC(const T1& x, const TMPL<T2, D1, D2>& v2)  \
  {                                                                                                              \
    return BinaryDispatch<T1, TMPL<T2, D1, D2>, TAG>::apply(x, v2, TAG());                                             \
  }

#define CORE_FIXEDTAB_ACCUM_OPERATORS(TMPL, FUNC, TAG)                            \
                                                                                  \
  template<class T1, class T2, unsigned D1, unsigned D2>                          \
  inline TMPL<T1, D1, D2>& FUNC(TMPL<T1, D1, D2>& v1, const TMPL<T2, D1, D2>& v2) \
  {                                                                               \
    AssignDispatch<TMPL<T1, D1, D2>, TMPL<T2, D1, D2>, TAG>::apply(v1, v2, TAG());      \
    return v1;                                                                    \
  }                                                                               \
                                                                                  \
  template<class T1, class T2, unsigned D1, unsigned D2>                          \
  inline TMPL<T1, D1, D2>& FUNC(TMPL<T1, D1, D2>& v1, const T2& v2)               \
  {                                                                               \
    AssignDispatch<TMPL<T1, D1, D2>, T2, TAG>::apply(v1, v2, TAG());                    \
    return v1;                                                                    \
  }

#endif
