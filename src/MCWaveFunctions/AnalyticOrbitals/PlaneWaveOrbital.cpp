#include "PlaneWaveOrbital.h"
#include "CPU/math.hpp"

namespace simlib
{

static auto countKpointOrbitals(size_t kpoint_capacity)
{
#ifdef MC_COMPLEX
  return kpoint_capacity;
#else
  return 2 * kpoint_capacity - 1;
#endif
}

PlaneWaveOrbital::PlaneWaveOrbital(const std::string& buffer_label, const std::vector<PointVec>& kvec_cartesian)
    : ORBITALSet(buffer_label, countKpointOrbitals(kvec_cartesian.size())),
      kpoint_vecs(kvec_cartesian),
#ifdef MC_COMPLEX
      min_k_index(0),
#else
      min_k_index(1),
#endif
      kpoint_capacity(kvec_cartesian.size())
{
  neg_sqnorm.resize(kpoint_capacity);
  for (int ik = 0; ik < kpoint_capacity; ik++)
    neg_sqnorm[ik] = -dot(kpoint_vecs[ik], kpoint_vecs[ik]);
}

PlaneWaveOrbital::~PlaneWaveOrbital() {}

void PlaneWaveOrbital::evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& orb_vals, OrbitalGradients& orb_grads, OrbitalValues& orb_laplace)
{
  const PointVec& r = P.effectivePos(iat);
  WorkFloatType sin_phase, cos_phase;
  for (int ik = min_k_index; ik < kpoint_capacity; ik++)
  {
    sincos(dot(kpoint_vecs[ik], r), &sin_phase, &cos_phase);
#ifdef MC_COMPLEX
    orb_vals[ik]   = ValueType(cos_phase, sin_phase);
    orb_grads[ik]  = ValueType(-sin_phase, cos_phase) * kpoint_vecs[ik];
    orb_laplace[ik] = ValueType(neg_sqnorm[ik] * cos_phase, neg_sqnorm[ik] * sin_phase);
#else
    const int j2 = 2 * ik;
    const int j1 = j2 - 1;
    orb_vals[j1]     = cos_phase;
    orb_vals[j2]     = sin_phase;
    orb_grads[j1]    = -sin_phase * kpoint_vecs[ik];
    orb_grads[j2]    = cos_phase * kpoint_vecs[ik];
    orb_laplace[j1]   = neg_sqnorm[ik] * cos_phase;
    orb_laplace[j2]   = neg_sqnorm[ik] * sin_phase;
#endif
  }
#ifndef MC_COMPLEX
  orb_vals[0]   = 1.0;
  orb_grads[0]  = 0.0;
  orb_laplace[0] = 0.0;
#endif
}

void PlaneWaveOrbital::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& orb_vals)
{
  const PointVec& r = P.effectivePos(iat);
  WorkFloatType sin_phase, cos_phase;
  for (int ik = min_k_index; ik < kpoint_capacity; ik++)
  {
    sincos(dot(kpoint_vecs[ik], r), &sin_phase, &cos_phase);
#ifdef MC_COMPLEX
    orb_vals[ik] = ValueType(cos_phase, sin_phase);
#else
    const int j2 = 2 * ik;
    const int j1 = j2 - 1;
    orb_vals[j1]     = cos_phase;
    orb_vals[j2]     = sin_phase;
#endif
  }
#ifndef MC_COMPLEX
  orb_vals[0] = 1.0;
#endif
}

void PlaneWaveOrbital::evaluate_by_particle(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       OrbitalValueTable& phi,
                                       OrbitalGradTable& phi_gradients,
                                       OrbitalValueTable& laplacian_val)
{
  for (int iat = first, i = 0; iat < last; iat++, i++)
  {
    OrbitalValues p(phi[i], OrbitalSetExtent);
    OrbitalGradients dp(phi_gradients[i], OrbitalSetExtent);
    OrbitalValues d2p(laplacian_val[i], OrbitalSetExtent);
    evaluateVdl(P, iat, p, dp, d2p);
  }
}

void PlaneWaveOrbital::evaluate_by_particle(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       OrbitalValueTable& phi,
                                       OrbitalGradTable& phi_gradients,
                                       SecondDerivMatrix& phi_hessian_mat)
{
  WorkFloatType sin_phase, cos_phase;
  ValueType plane_wave_val;
  for (int iat = first, i = 0; iat < last; iat++, i++)
  {
    OrbitalValues p(phi[i], OrbitalSetExtent);
    OrbitalGradients dp(phi_gradients[i], OrbitalSetExtent);
    SecondDerivVector pair_hessian(phi_hessian_mat[i], OrbitalSetExtent);

    const PointVec& r = P.effectivePos(iat);
    for (int ik = min_k_index; ik < kpoint_capacity; ik++)
    {
      sincos(dot(kpoint_vecs[ik], r), &sin_phase, &cos_phase);
#ifdef MC_COMPLEX
      plane_wave_val = ValueType(cos_phase, sin_phase);
      p[ik]    = plane_wave_val;
      dp[ik] = ValueType(-sin_phase, cos_phase) * kpoint_vecs[ik];
      for (int la = 0; la < CORE_DIM; la++)
      {
        pair_hessian[ik](la, la) = -plane_wave_val * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        for (int lb = la + 1; lb < CORE_DIM; lb++)
        {
          pair_hessian[ik](la, lb) = -plane_wave_val * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[ik](lb, la) = pair_hessian[ik](la, lb);
        }
      }
#else
      const int j2 = 2 * ik;
      const int j1 = j2 - 1;
      p[j1]        = cos_phase;
      p[j2]        = sin_phase;
      dp[j1]       = -sin_phase * kpoint_vecs[ik];
      dp[j2]       = cos_phase * kpoint_vecs[ik];
      for (int la = 0; la < CORE_DIM; la++)
      {
        pair_hessian[j1](la, la) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        pair_hessian[j2](la, la) = -sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        for (int lb = la + 1; lb < CORE_DIM; lb++)
        {
          pair_hessian[j1](la, lb) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[j2](la, lb) = -sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[j1](lb, la) = pair_hessian[j1](la, lb);
          pair_hessian[j2](lb, la) = pair_hessian[j2](la, lb);
        }
      }
#endif
    }
#ifndef MC_COMPLEX
    p[0]    = 1.0;
    dp[0]   = 0.0;
    pair_hessian[0] = 0.0;
#endif
  }
}

void PlaneWaveOrbital::evaluate_by_particle(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       OrbitalValueTable& phi,
                                       OrbitalGradTable& phi_gradients,
                                       SecondDerivMatrix& phi_hessian_mat,
                                       TripleDerivMatrix& third_phi)
{
  WorkFloatType sin_phase, cos_phase;
  ValueType plane_wave_val;
  for (int iat = first, i = 0; iat < last; iat++, i++)
  {
    OrbitalValues p(phi[i], OrbitalSetExtent);
    OrbitalGradients dp(phi_gradients[i], OrbitalSetExtent);
    SecondDerivVector pair_hessian(phi_hessian_mat[i], OrbitalSetExtent);
    TripleDerivVector ggg(third_phi[i], OrbitalSetExtent);

    const PointVec& r = P.effectivePos(iat);
    for (int ik = min_k_index; ik < kpoint_capacity; ik++)
    {
      sincos(dot(kpoint_vecs[ik], r), &sin_phase, &cos_phase);
#ifdef MC_COMPLEX
      const ValueType imag_unit(0, 1);
      plane_wave_val = ValueType(cos_phase, sin_phase);
      p[ik]    = plane_wave_val;
      dp[ik]   = imag_unit * plane_wave_val * kpoint_vecs[ik];
      for (int la = 0; la < CORE_DIM; la++)
      {
        pair_hessian[ik](la, la) = -plane_wave_val * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        for (int lb = la + 1; lb < CORE_DIM; lb++)
        {
          pair_hessian[ik](la, lb) = -plane_wave_val * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[ik](lb, la) = pair_hessian[ik](la, lb);
        }
      }
      for (int la = 0; la < CORE_DIM; la++)
      {
        ggg[ik][la] = imag_unit * (kpoint_vecs[ik])[la] * pair_hessian[ik];
      }
#else
      const int j2 = 2 * ik;
      const int j1 = j2 - 1;
      p[j1]        = cos_phase;
      p[j2]        = sin_phase;
      dp[j1]       = -sin_phase * kpoint_vecs[ik];
      dp[j2]       = cos_phase * kpoint_vecs[ik];
      for (int la = 0; la < CORE_DIM; la++)
      {
        pair_hessian[j1](la, la)    = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        pair_hessian[j2](la, la)    = -sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        ggg[j1][la](la, la) = sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        ggg[j2][la](la, la) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[la];
        for (int lb = la + 1; lb < CORE_DIM; lb++)
        {
          pair_hessian[j1](la, lb)    = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[j2](la, lb)    = -sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb];
          pair_hessian[j1](lb, la)    = pair_hessian[j1](la, lb);
          pair_hessian[j2](lb, la)    = pair_hessian[j2](la, lb);
          ggg[j1][la](lb, la) = sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[la];
          ggg[j2][la](lb, la) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[la];
          ggg[j1][la](la, lb) = ggg[j1][la](lb, la);
          ggg[j2][la](la, lb) = ggg[j2][la](lb, la);
          ggg[j1][lb](la, la) = ggg[j1][la](lb, la);
          ggg[j2][lb](la, la) = ggg[j2][la](lb, la);
          ggg[j1][la](lb, lb) = sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[lb];
          ggg[j2][la](lb, lb) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[lb];
          ggg[j1][lb](la, lb) = ggg[j1][la](lb, lb);
          ggg[j2][lb](la, lb) = ggg[j2][la](lb, lb);
          ggg[j1][lb](lb, la) = ggg[j1][la](lb, lb);
          ggg[j2][lb](lb, la) = ggg[j2][la](lb, lb);
          for (int lc = lb + 1; lc < CORE_DIM; lc++)
          {
            ggg[j1][la](lb, lc) = sin_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[lc];
            ggg[j2][la](lb, lc) = -cos_phase * (kpoint_vecs[ik])[la] * (kpoint_vecs[ik])[lb] * (kpoint_vecs[ik])[lc];
            ggg[j1][la](lc, lb) = ggg[j1][la](lb, lc);
            ggg[j2][la](lc, lb) = ggg[j2][la](lb, lc);
            ggg[j1][lb](la, lc) = ggg[j1][la](lb, lc);
            ggg[j2][lb](la, lc) = ggg[j2][la](lb, lc);
            ggg[j1][lb](lc, la) = ggg[j1][la](lb, lc);
            ggg[j2][lb](lc, la) = ggg[j2][la](lb, lc);
            ggg[j1][lc](la, lb) = ggg[j1][la](lb, lc);
            ggg[j2][lc](la, lb) = ggg[j2][la](lb, lc);
            ggg[j1][lc](lb, la) = ggg[j1][la](lb, lc);
            ggg[j2][lc](lb, la) = ggg[j2][la](lb, lc);
          }
        }
      }
#endif
    }
#ifndef MC_COMPLEX
    p[0]    = 1.0;
    dp[0]   = 0.0;
    pair_hessian[0] = 0.0;
    ggg[0]  = 0.0;
#endif
  }
}

void PlaneWaveOrbital::print_report(const std::string& pad) const
{
  run_log() << pad << "PlaneWaveOrbital summary" << std::endl;
  for (int ik = 0; ik < kpoint_vecs.size(); ik++)
  {
    run_log() << pad << ik << " " << kpoint_vecs[ik] << std::endl;
  }
  run_log() << pad << "end PlaneWaveOrbital summary" << std::endl;
  run_log().flush();
}
}
