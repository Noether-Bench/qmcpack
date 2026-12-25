

#ifndef CORE_PARTICLE_POS_TRANSFORMS_H
#define CORE_PARTICLE_POS_TRANSFORMS_H

#include "CPU/VECTORIZED/vector_math.hpp"

namespace simlib
{
template<class T1, class T2, unsigned D>
struct ConvertPosFrame
{};

template<class T>
struct ConvertPosFrame<ParticleArray<FixedVector<T, 3>>, FullTensor<T, 3>, 3>
{
  using Storage_t       = ParticleArray<FixedVector<T, 3>>;
  using FrameMatrix_t = FullTensor<T, 3>;

  inline static void apply(const Storage_t& pin, const FrameMatrix_t& X, Storage_t& pos_out, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x02 = X[2], x10 = X[3], x11 = X[4], x12 = X[5], x20 = X[6], x21 = X[7], x22 = X[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      pos_out[i][0] = pin[i][0] * x00 + pin[i][1] * x10 + pin[i][2] * x20;
      pos_out[i][1] = pin[i][0] * x01 + pin[i][1] * x11 + pin[i][2] * x21;
      pos_out[i][2] = pin[i][0] * x02 + pin[i][1] * x12 + pin[i][2] * x22;
    }
  }

  inline static void apply(const FrameMatrix_t& X, const Storage_t& pin, Storage_t& pos_out, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x02 = X[2], x10 = X[3], x11 = X[4], x12 = X[5], x20 = X[6], x21 = X[7], x22 = X[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      pos_out[i][0] = pin[i][0] * x00 + pin[i][1] * x01 + pin[i][2] * x02;
      pos_out[i][1] = pin[i][0] * x10 + pin[i][1] * x11 + pin[i][2] * x12;
      pos_out[i][2] = pin[i][0] * x20 + pin[i][1] * x21 + pin[i][2] * x22;
    }
  }

  inline static void apply(Storage_t& positions_inplace, const FrameMatrix_t& X, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x02 = X[2], x10 = X[3], x11 = X[4], x12 = X[5], x20 = X[6], x21 = X[7], x22 = X[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T _x(positions_inplace[i][0]), _y(positions_inplace[i][1]), _z(positions_inplace[i][2]);
      positions_inplace[i][0] = _x * x00 + _y * x10 + _z * x20;
      positions_inplace[i][1] = _x * x01 + _y * x11 + _z * x21;
      positions_inplace[i][2] = _x * x02 + _y * x12 + _z * x22;
    }
  }

  inline static void apply(const FrameMatrix_t& X, Storage_t& positions_inplace, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x02 = X[2], x10 = X[3], x11 = X[4], x12 = X[5], x20 = X[6], x21 = X[7], x22 = X[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T _x(positions_inplace[i][0]), _y(positions_inplace[i][1]), _z(positions_inplace[i][2]);
      positions_inplace[i][0] = _x * x00 + _y * x01 + _z * x02;
      positions_inplace[i][1] = _x * x10 + _y * x11 + _z * x12;
      positions_inplace[i][2] = _x * x20 + _y * x21 + _z * x22;
    }
  }
};


template<class T>
struct ConvertPosFrame<ParticleArray<FixedVector<T, 2>>, FullTensor<T, 2>, 2>
{
  using Storage_t       = ParticleArray<FixedVector<T, 2>>;
  using FrameMatrix_t = FullTensor<T, 2>;

  inline static void apply(const Storage_t& pin, const FrameMatrix_t& X, Storage_t& pos_out, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x10 = X[2], x11 = X[3];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      pos_out[i][0] = pin[i][0] * x00 + pin[i][1] * x10;
      pos_out[i][1] = pin[i][0] * x01 + pin[i][1] * x11;
    }
  }

  inline static void apply(const FrameMatrix_t& X, const Storage_t& pin, Storage_t& pos_out, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x10 = X[2], x11 = X[3];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      pos_out[i][0] = pin[i][0] * x00 + pin[i][1] * x01;
      pos_out[i][1] = pin[i][0] * x10 + pin[i][1] * x11;
    }
  }

  inline static void apply(Storage_t& positions_inplace, const FrameMatrix_t& X, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x10 = X[2], x11 = X[3];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T _x(positions_inplace[i][0]), _y(positions_inplace[i][1]);
      positions_inplace[i][0] = _x * x00 + _y * x10;
      positions_inplace[i][1] = _x * x01 + _y * x11;
    }
  }

  inline static void apply(const FrameMatrix_t& X, Storage_t& positions_inplace, int first, int last)
  {
    T x00 = X[0], x01 = X[1], x10 = X[2], x11 = X[3];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T _x(positions_inplace[i][0]), _y(positions_inplace[i][1]);
      positions_inplace[i][0] = _x * x00 + _y * x01;
      positions_inplace[i][1] = _x * x10 + _y * x11;
    }
  }
};

#define BOX_EDGE_LIMITS(T)                     \
  const T epsilon  = -std::numeric_limits<T>::epsilon(); \
  const T period_len = 1.0


#define WRAP_3D_BLOCK(X, Y, Z, EPS, PERIOD_LEN) \
  if (X < EPS)                                          \
    X += PERIOD_LEN;                                       \
  else if (X >= PERIOD_LEN)                                \
    X -= PERIOD_LEN;                                       \
  if (Y < EPS)                                          \
    Y += PERIOD_LEN;                                       \
  else if (Y >= PERIOD_LEN)                                \
    Y -= PERIOD_LEN;                                       \
  if (Z < EPS)                                          \
    Z += PERIOD_LEN;                                       \
  else if (Z >= PERIOD_LEN)                                \
  Z -= PERIOD_LEN

#define WRAP_2D_BLOCK(X, Y, EPS, PERIOD_LEN) \
  if (X < EPS)                                     \
    X += PERIOD_LEN;                                  \
  else if (X >= PERIOD_LEN)                           \
    X -= PERIOD_LEN;                                  \
  if (Y < EPS)                                     \
    Y += PERIOD_LEN;                                  \
  else if (Y >= PERIOD_LEN)                           \
  Y -= PERIOD_LEN


template<class T1, class T2, unsigned D>
struct ApplyBoundaryFold
{};

template<class T>
struct ApplyBoundaryFold<ParticleArray<FixedVector<T, 3>>, FullTensor<T, 3>, 3>
{
  using Storage_t       = ParticleArray<FixedVector<T, 3>>;
  using ExpComponent_t   = typename Storage_t::Elem_t;
  using FrameMatrix_t = FullTensor<T, 3>;

  inline static void CartesianRewrap(const Storage_t& pin,
                               const FrameMatrix_t& G,
                               const FrameMatrix_t& R,
                               Storage_t& pos_out,
                               int first,
                               int last)
  {
    BOX_EDGE_LIMITS(T);
    T g00 = G[0], g01 = G[1], g02 = G[2], g10 = G[3], g11 = G[4], g12 = G[5], g20 = G[6], g21 = G[7], g22 = G[8];
    T r00 = R[0], r01 = R[1], r02 = R[2], r10 = R[3], r11 = R[4], r12 = R[5], r20 = R[6], r21 = R[7], r22 = R[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(pin[i][0] * g00 + pin[i][1] * g10 + pin[i][2] * g20);
      T y(pin[i][0] * g01 + pin[i][1] * g11 + pin[i][2] * g21);
      T z(pin[i][0] * g02 + pin[i][1] * g12 + pin[i][2] * g22);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      pos_out[i][0] = x * r00 + y * r10 + z * r20;
      pos_out[i][1] = x * r01 + y * r11 + z * r21;
      pos_out[i][2] = x * r02 + y * r12 + z * r22;
    }
  }

  inline static void CartesianToFrac(const Storage_t& pin, const FrameMatrix_t& G, Storage_t& pos_out, int first, int last)
  {
    BOX_EDGE_LIMITS(T);
    T g00 = G[0], g01 = G[1], g02 = G[2], g10 = G[3], g11 = G[4], g12 = G[5], g20 = G[6], g21 = G[7], g22 = G[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(pin[i][0] * g00 + pin[i][1] * g10 + pin[i][2] * g20);
      T y(pin[i][0] * g01 + pin[i][1] * g11 + pin[i][2] * g21);
      T z(pin[i][0] * g02 + pin[i][1] * g12 + pin[i][2] * g22);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      pos_out[i][0] = x;
      pos_out[i][1] = y;
      pos_out[i][2] = z;
    }
  }

  inline static void FracToCartesian(const Storage_t& pin, const FrameMatrix_t& R, Storage_t& pos_out, int first, int last)
  {
    BOX_EDGE_LIMITS(T);
    T r00 = R[0], r01 = R[1], r02 = R[2], r10 = R[3], r11 = R[4], r12 = R[5], r20 = R[6], r21 = R[7], r22 = R[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(pin[i][0]), y(pin[i][1]), z(pin[i][2]);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      pos_out[i][0] = x * r00 + y * r10 + z * r20;
      pos_out[i][1] = x * r01 + y * r11 + z * r21;
      pos_out[i][2] = x * r02 + y * r12 + z * r22;
    }
  }

  inline static void FracRewrap(const Storage_t& pin, Storage_t& pos_out, int first, int last)
  {
    BOX_EDGE_LIMITS(T);
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(pin[i][0]), y(pin[i][1]), z(pin[i][2]);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      pos_out[i][0] = x;
      pos_out[i][1] = y;
      pos_out[i][2] = z;
    }
  }

  inline static void FracRewrap(Storage_t& positions_inplace, int first, int last)
  {
    BOX_EDGE_LIMITS(T);
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(positions_inplace[i][0]), y(positions_inplace[i][1]), z(positions_inplace[i][2]);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      positions_inplace[i][0] = x;
      positions_inplace[i][1] = y;
      positions_inplace[i][2] = z;
    }
  }

  inline static void CartesianRewrap(Storage_t& positions_inplace, const FrameMatrix_t& G, const FrameMatrix_t& R, int first, int last)
  {
    BOX_EDGE_LIMITS(T);
    T g00 = G[0], g01 = G[1], g02 = G[2], g10 = G[3], g11 = G[4], g12 = G[5], g20 = G[6], g21 = G[7], g22 = G[8];
    T r00 = R[0], r01 = R[1], r02 = R[2], r10 = R[3], r11 = R[4], r12 = R[5], r20 = R[6], r21 = R[7], r22 = R[8];
#pragma vec_nodep_hint
    for (int i = first; i < last; i++)
    {
      T x(positions_inplace[i][0] * g00 + positions_inplace[i][1] * g10 + positions_inplace[i][2] * g20);
      T y(positions_inplace[i][0] * g01 + positions_inplace[i][1] * g11 + positions_inplace[i][2] * g21);
      T z(positions_inplace[i][0] * g02 + positions_inplace[i][1] * g12 + positions_inplace[i][2] * g22);
      WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
      positions_inplace[i][0] = x * r00 + y * r10 + z * r20;
      positions_inplace[i][1] = x * r01 + y * r11 + z * r21;
      positions_inplace[i][2] = x * r02 + y * r12 + z * r22;
    }
  }

  static inline ExpComponent_t FracRewrap(const ExpComponent_t& pos)
  {
    BOX_EDGE_LIMITS(T);
    T x(pos[0]), y(pos[1]), z(pos[2]);
    WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
    return FixedVector<T, 3>(x, y, z);
  }

  static inline ExpComponent_t CartesianToFrac(const ExpComponent_t& pos, const FrameMatrix_t& G)
  {
    BOX_EDGE_LIMITS(T);
    T x(pos[0] * G[0] + pos[1] * G[3] + pos[2] * G[6]), y(pos[0] * G[1] + pos[1] * G[4] + pos[2] * G[7]),
        z(pos[0] * G[2] + pos[1] * G[5] + pos[2] * G[8]);
    WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
    return ExpComponent_t(x, y, z);
  }

  static inline ExpComponent_t FracToCartesian(const ExpComponent_t& pos, const FrameMatrix_t& R)
  {
    BOX_EDGE_LIMITS(T);
    T x(pos[0]), y(pos[1]), z(pos[2]);
    WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
    return ExpComponent_t(x * R[0] + y * R[3] + z * R[6], x * R[1] + y * R[4] + z * R[7], x * R[2] + y * R[5] + z * R[8]);
  }

  static inline ExpComponent_t CartesianRewrap(const ExpComponent_t& pos, const FrameMatrix_t& G, const FrameMatrix_t& R)
  {
    BOX_EDGE_LIMITS(T);
    T x(pos[0] * G[0] + pos[1] * G[3] + pos[2] * G[6]), y(pos[0] * G[1] + pos[1] * G[4] + pos[2] * G[7]),
        z(pos[0] * G[2] + pos[1] * G[5] + pos[2] * G[8]);
    WRAP_3D_BLOCK(x, y, z, epsilon, period_len);
    return ExpComponent_t(x * R[0] + y * R[3] + z * R[6], x * R[1] + y * R[4] + z * R[7], x * R[2] + y * R[5] + z * R[8]);
  }
};

template<typename T, unsigned D>
inline void fold_into_box(ParticleArray<FixedVector<T, D>>& pos_inplace)
{
  simd::remainder(&(pos_inplace[0][0]), pos_inplace.size() * D);
}

template<typename T, unsigned D>
inline void fold_into_box(const ParticleArray<FixedVector<T, D>>& in, ParticleArray<FixedVector<T, D>>& out)
{
  simd::remainder(&(in[0][0]), &(out[0][0]), in.size() * D);
}
}
#endif
