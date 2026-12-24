

#ifndef CORE_FIXEDVECTORFULLTENSOR_OPERATORS_H
#define CORE_FIXEDVECTORFULLTENSOR_OPERATORS_H

namespace simlib
{


template<class T1, class T2, unsigned D>
struct DotDispatch<FullTensor<T1, D>, FixedVector<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FullTensor<T1, D>& lhs, const FixedVector<T2, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
    {
      Elem_t sum = lhs(i, 0) * rhs[0];
      for (unsigned int j = 1; j < D; ++j)
        sum += lhs(i, j) * rhs[j];
      ret[i] = sum;
    }
    return ret;
  }
};


template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 1>, FixedVector<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const FullTensor<T1, 1>& lhs, const FixedVector<T2, 1>& rhs)
  {
    return FixedVector<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 2>, FixedVector<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FullTensor<T1, 2>& lhs, const FixedVector<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs[0] * rhs[0] + lhs[1] * rhs[1], lhs[2] * rhs[0] + lhs[3] * rhs[1]);
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FullTensor<T1, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2],
                                 lhs[3] * rhs[0] + lhs[4] * rhs[1] + lhs[5] * rhs[2],
                                 lhs[6] * rhs[0] + lhs[7] * rhs[1] + lhs[8] * rhs[2]);
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 4>, FixedVector<T2, 4>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 4> apply(const FullTensor<T1, 4>& lhs, const FixedVector<T2, 4>& rhs)
  {
    return FixedVector<Elem_t, 4>(lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3],
                                 lhs[4] * rhs[0] + lhs[5] * rhs[1] + lhs[6] * rhs[2] + lhs[7] * rhs[3],
                                 lhs[8] * rhs[0] + lhs[9] * rhs[1] + lhs[10] * rhs[2] + lhs[11] * rhs[3],
                                 lhs[12] * rhs[0] + lhs[13] * rhs[1] + lhs[14] * rhs[2] + lhs[15] * rhs[3]);
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<FixedVector<T1, D>, FullTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T2, D>& lhs, const FullTensor<T1, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
    {
      Elem_t sum = lhs[0] * rhs(0, i);
      for (unsigned int j = 1; j < D; ++j)
        sum += lhs[j] * rhs(j, i);
      ret[i] = sum;
    }
    return ret;
  }
};


template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 1>, FullTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const FixedVector<T1, 1>& lhs, const FullTensor<T2, 1>& rhs)
  {
    return FixedVector<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 2>, FullTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FixedVector<T1, 2>& lhs, const FullTensor<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs[0] * rhs(0, 0) + lhs[1] * rhs(1, 0), lhs[0] * rhs(0, 1) + lhs[1] * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 3>, FullTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& lhs, const FullTensor<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs[0] * rhs[0] + lhs[1] * rhs[3] + lhs[2] * rhs[6],
                                 lhs[0] * rhs[1] + lhs[1] * rhs[4] + lhs[2] * rhs[7],
                                 lhs[0] * rhs[2] + lhs[1] * rhs[5] + lhs[2] * rhs[8]);
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 4>, FullTensor<T2, 4>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 4> apply(const FixedVector<T1, 4>& lhs, const FullTensor<T2, 4>& rhs)
  {
    return FixedVector<Elem_t, 4>(lhs[0] * rhs[0] + lhs[1] * rhs[4] + lhs[2] * rhs[8] + lhs[3] * rhs[12],
                                 lhs[0] * rhs[1] + lhs[1] * rhs[5] + lhs[2] * rhs[9] + lhs[3] * rhs[13],
                                 lhs[0] * rhs[2] + lhs[1] * rhs[6] + lhs[2] * rhs[10] + lhs[3] * rhs[14],
                                 lhs[0] * rhs[3] + lhs[1] * rhs[7] + lhs[2] * rhs[11] + lhs[3] * rhs[15]);
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<SymmetricTensor<T1, D>, FixedVector<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, const FixedVector<T2, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
    {
      Elem_t sum     = lhs.HL(i, 0) * rhs[0];
      unsigned int j = 1;
      for (; j < i; ++j)
        sum += lhs.HL(i, j) * rhs[j];
      for (; j < D; ++j)
        sum += lhs.HL(j, i) * rhs[j];
      ret[i] = sum;
    }
    return ret;
  }
};


template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 1>, FixedVector<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const SymmetricTensor<T1, 1>& lhs, const FixedVector<T2, 1>& rhs)
  {
    return FixedVector<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 2>, FixedVector<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const SymmetricTensor<T1, 2>& lhs, const FixedVector<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs(0, 0) * rhs[0] + lhs(0, 1) * rhs[1], lhs(1, 0) * rhs[0] + lhs(1, 1) * rhs[1]);
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const SymmetricTensor<T1, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs(0, 0) * rhs[0] + lhs(0, 1) * rhs[1] + lhs(0, 2) * rhs[2],
                                 lhs(1, 0) * rhs[0] + lhs(1, 1) * rhs[1] + lhs(1, 2) * rhs[2],
                                 lhs(2, 0) * rhs[0] + lhs(2, 1) * rhs[1] + lhs(2, 2) * rhs[2]);
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<FixedVector<T1, D>, SymmetricTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T2, D>& lhs, const SymmetricTensor<T1, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
    {
      Elem_t sum     = lhs[0] * rhs[i * (i + 1) / 2];
      unsigned int j = 1;
      for (; j < i; ++j)
        sum += lhs[j] * rhs[i * (i + 1) / 2 + j];
      for (; j < D; ++j)
        sum += lhs[j] * rhs[j * (j + 1) / 2 + i];
      ret[i] = sum;
    }
    return ret;
  }
};


template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 1>, SymmetricTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const FixedVector<T1, 1>& lhs, const SymmetricTensor<T2, 1>& rhs)
  {
    return FixedVector<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 2>, SymmetricTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FixedVector<T1, 2>& lhs, const SymmetricTensor<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs[0] * rhs(0, 0) + lhs[1] * rhs(1, 0), lhs[0] * rhs(0, 1) + lhs[1] * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 3>, SymmetricTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& lhs, const SymmetricTensor<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs[0] * rhs(0, 0) + lhs[1] * rhs(1, 0) + lhs[2] * rhs(2, 0),
                                 lhs[0] * rhs(0, 1) + lhs[1] * rhs(1, 1) + lhs[2] * rhs(2, 1),
                                 lhs[0] * rhs(0, 2) + lhs[1] * rhs(1, 2) + lhs[2] * rhs(2, 2));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<SymmetricTensor<T1, D>, FullTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, const FullTensor<T2, D>& rhs)
  {
    FullTensor<Elem_t, D> res = FullTensor<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
      for (unsigned int j = 0; j < D; ++j)
      {
        Elem_t sum     = lhs.HL(i, 0) * rhs(0, j);
        unsigned int k = 1;
        for (; k < i; ++k)
          sum += lhs.HL(i, k) * rhs(k, j);
        for (; k < D; ++k)
          sum += lhs.HL(k, i) * rhs(k, j);
        res(i, j) = sum;
      }
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 1>, FullTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const SymmetricTensor<T1, 1>& lhs, const FullTensor<T2, 1>& rhs)
  {
    return FullTensor<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 2>, FullTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const SymmetricTensor<T1, 2>& lhs, const FullTensor<T2, 2>& rhs)
  {
    return FullTensor<Elem_t, 2>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 3>, FullTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const SymmetricTensor<T1, 3>& lhs, const FullTensor<T2, 3>& rhs)
  {
    return FullTensor<Elem_t, 3>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1) + lhs(0, 2) * rhs(2, 1),
                             lhs(0, 0) * rhs(0, 2) + lhs(0, 1) * rhs(1, 2) + lhs(0, 2) * rhs(2, 2),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0) + lhs(1, 2) * rhs(2, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1) + lhs(1, 2) * rhs(2, 1),
                             lhs(1, 0) * rhs(0, 2) + lhs(1, 1) * rhs(1, 2) + lhs(1, 2) * rhs(2, 2),
                             lhs(2, 0) * rhs(0, 0) + lhs(2, 1) * rhs(1, 0) + lhs(2, 2) * rhs(2, 0),
                             lhs(2, 0) * rhs(0, 1) + lhs(2, 1) * rhs(1, 1) + lhs(2, 2) * rhs(2, 1),
                             lhs(2, 0) * rhs(0, 2) + lhs(2, 1) * rhs(1, 2) + lhs(2, 2) * rhs(2, 2));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<FullTensor<T1, D>, SymmetricTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const FullTensor<T1, D>& lhs, const SymmetricTensor<T2, D>& rhs)
  {
    FullTensor<Elem_t, D> res = FullTensor<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
      for (unsigned int j = 0; j < D; ++j)
      {
        Elem_t sum     = lhs(i, 0) * rhs.HL(j, 0);
        unsigned int k = 1;
        for (; k < j; ++k)
          sum += lhs(i, k) * rhs.HL(j, k);
        for (; k < D; ++k)
          sum += lhs(i, k) * rhs.HL(k, j);
        res[i * D + j] = sum;
      }
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 1>, SymmetricTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const FullTensor<T1, 1>& lhs, const SymmetricTensor<T2, 1>& rhs)
  {
    return FullTensor<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 2>, SymmetricTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const FullTensor<T1, 2>& lhs, const SymmetricTensor<T2, 2>& rhs)
  {
    return FullTensor<Elem_t, 2>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 3>, SymmetricTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const FullTensor<T1, 3>& lhs, const SymmetricTensor<T2, 3>& rhs)
  {
    return FullTensor<Elem_t, 3>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1) + lhs(0, 2) * rhs(2, 1),
                             lhs(0, 0) * rhs(0, 2) + lhs(0, 1) * rhs(1, 2) + lhs(0, 2) * rhs(2, 2),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0) + lhs(1, 2) * rhs(2, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1) + lhs(1, 2) * rhs(2, 1),
                             lhs(1, 0) * rhs(0, 2) + lhs(1, 1) * rhs(1, 2) + lhs(1, 2) * rhs(2, 2),
                             lhs(2, 0) * rhs(0, 0) + lhs(2, 1) * rhs(1, 0) + lhs(2, 2) * rhs(2, 0),
                             lhs(2, 0) * rhs(0, 1) + lhs(2, 1) * rhs(1, 1) + lhs(2, 2) * rhs(2, 1),
                             lhs(2, 0) * rhs(0, 2) + lhs(2, 1) * rhs(1, 2) + lhs(2, 2) * rhs(2, 2));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<FixedVector<T1, D>, SkewTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T2, D>& lhs, const SkewTensor<T1, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int j = 0; j < D; ++j)
    {
      Elem_t sum = 0;
      for (int i = 0; i < j; i++)
        sum -= lhs[i] * rhs[((j - 1) * j / 2) + i];
      for (int i = j + 1; i < D; ++i)
        sum += lhs[i] * rhs[((i - 1) * i / 2) + j];
      ret[j] = sum;
    }
    return ret;
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 2>, SkewTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FixedVector<T1, 2>& lhs, const SkewTensor<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs[0] * rhs(0, 0) + lhs[1] * rhs(1, 0), lhs[0] * rhs(0, 1) + lhs[1] * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 3>, SkewTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& lhs, const SkewTensor<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs[0] * rhs(0, 0) + lhs[1] * rhs(1, 0) + lhs[2] * rhs(2, 0),
                                 lhs[0] * rhs(0, 1) + lhs[1] * rhs(1, 1) + lhs[2] * rhs(2, 1),
                                 lhs[0] * rhs(0, 2) + lhs[1] * rhs(1, 2) + lhs[2] * rhs(2, 2));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<SkewTensor<T1, D>, FixedVector<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const SkewTensor<T1, D>& lhs, const FixedVector<T2, D>& rhs)
  {
    FixedVector<Elem_t, D> ret = FixedVector<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
    {
      Elem_t sum = 0;
      for (unsigned int j = 0; j < i; ++j)
        sum += lhs[((i - 1) * i / 2) + j] * rhs[j];
      for (unsigned int j = i + 1; j < D; ++j)
        sum -= lhs[((j - 1) * j / 2) + i] * rhs[j];
      ret[i] = sum;
    }
    return ret;
  }
};


template<class T1, class T2>
struct DotDispatch<SkewTensor<T1, 1>, FixedVector<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const SkewTensor<T1, 1>& lhs, const FixedVector<T2, 1>& rhs)
  {
    return FixedVector<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<SkewTensor<T1, 2>, FixedVector<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const SkewTensor<T1, 2>& lhs, const FixedVector<T2, 2>& rhs)
  {
    return FixedVector<Elem_t, 2>(lhs(0, 0) * rhs[0] + lhs(0, 1) * rhs[1], lhs(1, 0) * rhs[0] + lhs(1, 1) * rhs[1]);
  }
};

template<class T1, class T2>
struct DotDispatch<SkewTensor<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const SkewTensor<T1, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return FixedVector<Elem_t, 3>(lhs(0, 0) * rhs[0] + lhs(0, 1) * rhs[1] + lhs(0, 2) * rhs[2],
                                 lhs(1, 0) * rhs[0] + lhs(1, 1) * rhs[1] + lhs(1, 2) * rhs[2],
                                 lhs(2, 0) * rhs[0] + lhs(2, 1) * rhs[1] + lhs(2, 2) * rhs[2]);
  }
};



template<class T1, class T2>
struct DyadicDispatch
{};


template<class T1, class T2, unsigned D>
struct DyadicDispatch<FixedVector<T1, D>, FixedVector<T2, D>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D>;
  inline static Result_t apply(const FixedVector<T1, D>& a, const FixedVector<T2, D>& b) { return Result_t(); }
};

template<class T1, class T2>
struct DyadicDispatch<FixedVector<T1, 2>, FixedVector<T2, 2>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, 2>;
  inline static Result_t apply(const FixedVector<T1, 2>& a, const FixedVector<T2, 2>& b)
  {
    return Result_t(a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]);
  }
};

template<class T1, class T2>
struct DyadicDispatch<FixedVector<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, 3>;
  inline static Result_t apply(const FixedVector<T1, 3>& a, const FixedVector<T2, 3>& b)
  {
    return Result_t(a[0] * b[0], a[0] * b[1], a[0] * b[2], a[1] * b[0], a[1] * b[1], a[1] * b[2], a[2] * b[0],
                    a[2] * b[1], a[2] * b[2]);
  }
};

}
#endif
