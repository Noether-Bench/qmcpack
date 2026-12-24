


#ifndef CORE_POSARRAY_OPS_H
#define CORE_POSARRAY_OPS_H

#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"

namespace simlib
{
template<class T1, class T2, unsigned D>
struct TinyVecDot
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, D>& lhs, const FixedVector<std::complex<T2>, D>& rhs)
  {
    Elem_t res = lhs[0].real() * rhs[0].real() - lhs[0].imag() * rhs[0].imag();
    for (unsigned d = 1; d < D; ++d)
      res += lhs[d].real() * rhs[d].real() - lhs[d].imag() * rhs[d].imag();
    return res;
  }

  inline static std::complex<Elem_t> complex_pair_mul(const FixedVector<std::complex<T1>, D>& lhs,
                                                const FixedVector<std::complex<T2>, D>& rhs)
  {
    std::complex<Elem_t> res = lhs[0] * rhs[0];
    for (unsigned d = 1; d < D; ++d)
      res += lhs[d] * rhs[d];
    return res;
  }
};

template<class T1, class T2, unsigned D>
struct TinyVecConjDot
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, D>& lhs, const FixedVector<std::complex<T2>, D>& rhs)
  {
    Elem_t res = lhs[0].real() * rhs[0].real() + lhs[0].imag() * rhs[0].imag();
    for (unsigned d = 1; d < D; ++d)
      res += lhs[d].real() * rhs[d].real() + lhs[d].imag() * rhs[d].imag();
    return res;
  }
};

template<class T1, class T2>
struct TinyVecDot<T1, T2, 3>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, 3>& lhs, const FixedVector<std::complex<T2>, 3>& rhs)
  {
    return lhs[0].real() * rhs[0].real() - lhs[0].imag() * rhs[0].imag() + lhs[1].real() * rhs[1].real() -
        lhs[1].imag() * rhs[1].imag() + lhs[2].real() * rhs[2].real() - lhs[2].imag() * rhs[2].imag();
  }

  inline static std::complex<Elem_t> complex_pair_mul(const FixedVector<std::complex<T1>, 3>& lhs,
                                                const FixedVector<std::complex<T2>, 3>& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  }
};

template<class T1, class T2>
struct TinyVecConjDot<T1, T2, 3>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, 3>& lhs, const FixedVector<std::complex<T2>, 3>& rhs)
  {
    return lhs[0].real() * rhs[0].real() + lhs[0].imag() * rhs[0].imag() + lhs[1].real() * rhs[1].real() +
        lhs[1].imag() * rhs[1].imag() + lhs[2].real() * rhs[2].real() + lhs[2].imag() * rhs[2].imag();
  }
};

template<class T, unsigned D>
void scaleByWeight(Vector<FixedVector<T, D>>& pa)
{
  T inv_norm = Dot(pa, pa);
  inv_norm   = 1.0 / sqrt(inv_norm);
  pa *= inv_norm;
}

template<typename T, unsigned D>
inline T Dot(const Vector<FixedVector<T, D>>& pa, const Vector<FixedVector<T, D>>& pb)
{
  T sum = 0;
  for (int i = 0; i < pa.size(); i++)
  {
    sum += dot(pa[i], pb[i]);
  }
  return sum;
}

template<typename T, unsigned D>
inline T Dot(const Vector<FixedVector<std::complex<T>, D>>& pa, const Vector<FixedVector<std::complex<T>, D>>& pb)
{
  T sum = 0;
  for (int i = 0; i < pa.size(); i++)
  {
    sum += TinyVecDot<T, T, D>::apply(pa[i], pb[i]);
  }
  return sum;
}

template<typename T, unsigned D>
inline std::complex<T> ComplexDot(const Vector<FixedVector<std::complex<T>, D>>& pa,
                               const Vector<FixedVector<std::complex<T>, D>>& pb)
{
  std::complex<T> sum(0.0, 0.0);
  for (int i = 0; i < pa.size(); i++)
  {
    sum += TinyVecDot<T, T, D>::complex_pair_mul(pa[i], pb[i]);
  }
  return sum;
}

template<unsigned D>
inline double RealDotProd(const Vector<FixedVector<std::complex<double>, D>>& pa,
                     const Vector<FixedVector<std::complex<double>, D>>& pb)
{
  double sum = 0;
  for (int i = 0; i < pa.size(); i++)
  {
    sum += TinyVecConjDot<double, double, D>::apply(pa[i], pb[i]);
  }
  return sum;
}

template<typename T>
inline T Sum(const Vector<T>& pa)
{
  T sum = 0;
  for (int i = 0; i < pa.size(); i++)
  {
    sum += pa[i];
  }
  return sum;
}

template<typename T>
inline T Sum(const Vector<std::complex<T>>& pa)
{
  T sum = 0;
  for (int i = 0; i < pa.size(); i++)
  {
    sum += pa[i].real();
  }
  return sum;
}

template<typename T>
inline std::complex<T> ComplexSum(const Vector<std::complex<T>>& pa)
{
  std::complex<T> sum(0.0, 0.0);
  for (int i = 0; i < pa.size(); i++)
  {
    sum += pa[i];
  }
  return sum;
}

template<class T, unsigned D>
inline void CopyVector(const Vector<FixedVector<std::complex<T>, D>>& c, Vector<FixedVector<T, D>>& r)
{
  for (int i = 0; i < c.size(); i++)
  {
    for (int j = 0; j < D; j++)
      r[i][j] = c[i][j].real();
  }
}

template<class T, unsigned D>
inline void CopyVector(const Vector<FixedVector<T, D>>& c, Vector<FixedVector<T, D>>& r)
{
  r = c;
}


template<class T, unsigned D, class T1 = T>
struct PosArrayKernels
{};

template<class T, class T1>
struct PosArrayKernels<T, 3, T1>
{
  using component_type    = T;
  using complex_elem_type = std::complex<T>;
  using real_pos_type    = FixedVector<T, 3>;
  using image_pos_type    = FixedVector<T1, 3>;
  using complex_pos_type    = FixedVector<std::complex<T1>, 3>;

  static inline void add_scaled(T a, const Vector<complex_pos_type>& pa, Vector<real_pos_type>& pb)
  {
    for (int i = 0; i < pa.size(); ++i)
    {
      pb[i][0] += a * pa[i][0].real();
      pb[i][1] += a * pa[i][1].real();
      pb[i][2] += a * pa[i][2].real();
    }
  }

  static inline void add_scaled(T a, const Vector<image_pos_type>& pa, Vector<real_pos_type>& pb)
  {
    for (int i = 0; i < pa.size(); ++i)
    {
      pb[i][0] += a * pa[i][0];
      pb[i][1] += a * pa[i][1];
      pb[i][2] += a * pa[i][2];
    }
  }

  static inline void add_scaled(T a, const Vector<complex_pos_type>& pa, const Vector<image_pos_type>& pb, Vector<real_pos_type>& py)
  {
    for (int i = 0; i < pa.size(); ++i)
    {
      py[i][0] = a * pa[i][0].real() + pb[i][0];
      py[i][1] = a * pa[i][1].real() + pb[i][1];
      py[i][2] = a * pa[i][2].real() + pb[i][2];
    }
  }

  static inline void add_scaled(T a, const Vector<image_pos_type>& pa, const Vector<image_pos_type>& pb, Vector<real_pos_type>& py)
  {
    for (int i = 0; i < pa.size(); ++i)
    {
      py[i][0] = a * pa[i][0] + pb[i][0];
      py[i][1] = a * pa[i][1] + pb[i][1];
      py[i][2] = a * pa[i][2] + pb[i][2];
    }
  }

  static inline void scale(T a, const Vector<complex_pos_type>& pa, Vector<real_pos_type>& pb)
  {
    for (int i = 0; i < pa.size(); i++)
    {
      pb[i][0] = a * pa[i][0].real();
      pb[i][1] = a * pa[i][1].real();
      pb[i][2] = a * pa[i][2].real();
    }
  }

  static inline void scale(T a, const Vector<image_pos_type>& pa, Vector<real_pos_type>& pb) { pb = a * pa; }

  static inline void copy(const Vector<image_pos_type>& px, Vector<real_pos_type>& py) { py = px; }

  static inline void copy(const Vector<complex_pos_type>& px, Vector<real_pos_type>& py)
  {
    for (int i = 0; i < px.size(); ++i)
    {
      py[i][0] = px[i][0].real();
      py[i][1] = px[i][1].real();
      py[i][2] = px[i][2].real();
    }
  }
};
}
#endif
