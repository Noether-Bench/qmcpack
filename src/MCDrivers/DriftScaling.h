

#ifndef SIMLIB_DRIFTSCALING_H
#define SIMLIB_DRIFTSCALING_H
#include "type_traits/CoerceToReal.h"
#include "CPU/PosArrayOps.h"
#include "ParticleCommon/RandomFiller.h"
namespace simlib
{
template<class T, class TG, unsigned D>
inline T computeDriftScale(T tau, const Vector<FixedVector<TG, D>>& ga)
{
  T vsq = Dot(ga, ga);
  return (vsq < std::numeric_limits<T>::epsilon()) ? tau : ((-1.0 + std::sqrt(1.0 + 2.0 * tau * vsq)) / vsq);
}

template<class Tt, class TG, class T, unsigned D>
inline void scaleForceToDrift(Tt tau, const FixedVector<TG, D>& qf, FixedVector<T, D>& log_grad)
{
  coerceToReal(qf, log_grad);
  T vsq = dot(log_grad, log_grad);
  T sc  = (vsq < std::numeric_limits<T>::epsilon()) ? tau : ((-1.0 + std::sqrt(1.0 + 2.0 * tau * vsq)) / vsq);
  log_grad *= sc;
}

template<class Tt, class TG, class T, unsigned D>
inline void computeTensorScaledDrift(const FullTensor<T, D>& DiffTensor,
                             FixedVector<T, D>& DriftShift,
                             Tt tau,
                             const FixedVector<TG, D>& qf,
                             FixedVector<T, D>& log_grad)
{
  coerceToReal(qf, log_grad);
  log_grad = dot(DiffTensor, log_grad) - DriftShift;
  T vsq = dot(log_grad, log_grad);
  T sc  = (vsq < std::numeric_limits<T>::epsilon()) ? tau : ((-1.0 + std::sqrt(1.0 + 2.0 * tau * vsq)) / vsq);
  log_grad *= sc;
}

template<class Tt, class TG, class T, unsigned D>
inline void computeUnscaledDrift(Tt tau, const FixedVector<TG, D>& qf, FixedVector<T, D>& log_grad)
{
  coerceToReal(qf, log_grad);
  log_grad *= tau;
}

template<class T, class T1, unsigned D>
inline T storeNodeCorrectedDrift(T tau, const Vector<FixedVector<T1, D>>& qf, Vector<FixedVector<T, D>>& log_grad)
{
  T norm = 0.0, scaled_sq_sum = 0.0, tau_sq = tau * tau;
  for (int iat = 0; iat < qf.size(); ++iat)
  {
    coerceToReal(qf[iat], log_grad[iat]);
    T vsq = dot(log_grad[iat], log_grad[iat]);
    T sc  = (vsq < std::numeric_limits<T>::epsilon()) ? tau : ((-1.0 + std::sqrt(1.0 + 2.0 * tau * vsq)) / vsq);
    scaled_sq_sum += vsq * sc * sc;
    norm += vsq * tau_sq;
    log_grad[iat] *= sc;
  }
  return std::sqrt(scaled_sq_sum / norm);
}

template<class T, class T1, unsigned D>
inline T storeNodeCorrectedDrift(T tau_atomic,
                                       const std::vector<T>& inverse_mass,
                                       const Vector<FixedVector<T1, D>>& qf,
                                       Vector<FixedVector<T, D>>& log_grad)
{
  T norm = 0.0, scaled_sq_sum = 0.0;
  for (int iat = 0; iat < inverse_mass.size(); ++iat)
  {
    T tau_per_mass = tau_atomic * inverse_mass[iat];
    coerceToReal(qf[iat], log_grad[iat]);
    T vsq = dot(log_grad[iat], log_grad[iat]);
    T sc = (vsq < std::numeric_limits<T>::epsilon()) ? tau_per_mass
                                                     : (-1.0 + std::sqrt(1.0 + 2.0 * tau_per_mass * vsq)) / vsq;
    log_grad[iat] *= sc;

    scaled_sq_sum += vsq * sc * sc;
    norm += vsq * tau_per_mass * tau_per_mass;
  }
  return std::sqrt(scaled_sq_sum / norm);
}


template<class T, class TG, unsigned D>
inline void storeScaledDrift(T tau, const Vector<FixedVector<TG, D>>& qf, Vector<FixedVector<T, D>>& log_grad)
{
  T s = computeDriftScale(tau, qf);
  PosArrayKernels<T, D, TG>::scale(s, qf, log_grad);
}

template<class T, unsigned D>
inline void storeScaledDrift(T tau, Vector<FixedVector<T, D>>& log_grad)
{
  T s = computeDriftScale(tau, log_grad);
  log_grad *= s;
}


template<class T, class TG, unsigned D>
inline void storeScaledDrift(T tau, const Vector<FixedVector<std::complex<TG>, D>>& qf, Vector<FixedVector<T, D>>& log_grad)
{
  for (int iat = 0; iat < qf.size(); ++iat)
    coerceToReal(qf[iat], log_grad[iat]);

  T s = computeDriftScale(tau, log_grad);
  log_grad *= s;
}

template<class T, class TG, unsigned D>
inline void scaleDriftInto(T s, const Vector<FixedVector<TG, D>>& ga, Vector<FixedVector<T, D>>& da)
{
  PosArrayKernels<T, D, TG>::scale(s, ga, da);
}

template<class T, class TG, unsigned D>
inline void scaleDriftInto(T s, const Vector<FixedVector<std::complex<TG>, D>>& ga, Vector<FixedVector<T, D>>& da)
{
  PosArrayKernels<T, D, TG>::scale(s, ga, da);
}

template<class T, class T1, unsigned D>
inline void scaleDriftInto(T tau_atomic,
                        const std::vector<T>& inverse_mass,
                        const Vector<FixedVector<T1, D>>& qf,
                        Vector<FixedVector<T, D>>& log_grad)
{
  for (int iat = 0; iat < inverse_mass.size(); ++iat)
  {
    T tau_per_mass = tau_atomic * inverse_mass[iat];
    scaleForceToDrift(tau_per_mass, qf[iat], log_grad[iat]);
  }
}

}
#endif
