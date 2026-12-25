

#ifndef SIMLIB_LONGRANGEJASTROW_PARTITIONUTILITIES_H
#define SIMLIB_LONGRANGEJASTROW_PARTITIONUTILITIES_H

#include "RadialEvaluator.h"

namespace simlib
{
template<class T = double>
struct ScreenedPartition
{
  T Rs;
  T SqrtWignerRadius;
  T InvSqrtWignerRadius;
  T FourierScale;
  inline ScreenedPartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale    = 4.0 * M_PI / ref.cellLattice().CellMeasure;
    T NumberDensity     = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs            = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    SqrtWignerRadius        = std::sqrt(Rs);
    InvSqrtWignerRadius = 1.0 / SqrtWignerRadius;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    FourierScale = 4.0 * M_PI / ref.cellLattice().CellMeasure;
    Rs            = rs;
    SqrtWignerRadius        = std::sqrt(Rs);
    InvSqrtWignerRadius = 1.0 / SqrtWignerRadius;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return FourierScale / kk; }

  inline T operator()(T r, T inv_radius) const
  {
    if (r < std::numeric_limits<T>::epsilon())
      return SqrtWignerRadius - 0.5 * r;
    else
      return Rs * inv_radius * (1.0 - std::exp(-r * InvSqrtWignerRadius));
  }

  inline T df(T r) const
  {
    if (r < std::numeric_limits<T>::epsilon())
      return -0.5 + r * InvSqrtWignerRadius / 3.0;
    else
    {
      T inv_radius        = 1.0 / r;
      T screen_decay = std::exp(-r * InvSqrtWignerRadius);
      return -Rs * inv_radius * inv_radius * (1.0 - screen_decay) + screen_decay * inv_radius * SqrtWignerRadius;
    }
  }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T cos_phase    = std::cos(k * rc);
    T sin_phase    = std::sin(k * rc);
    T invWavenum = 1.0 / k;
    return -FourierScale * Rs *
        (cos_phase * invWavenum * invWavenum -
         std::exp(-rc * InvSqrtWignerRadius) * (cos_phase - InvSqrtWignerRadius * sin_phase * invWavenum) / (k * k + 1.0 / Rs));
  }

  inline T Uk(T kk) const { return FourierScale * Rs / kk; }
};

template<class T = double>
struct DerivRandomPhasePartition
{
  T Rs;
  T Kf;
  T NumberDensity;
  T FourierScale;
  inline DerivRandomPhasePartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity    = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs         = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs      = rs;
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return 0.0; }

  inline T operator()(T r, T inv_radius) const { return 0.0; }

  inline T df(T r) const { return 0.0; }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T y = 0.5 * k / Kf;
    T Sy;
    if (y >= 1.0)
    {
      Sy = 1.0;
    }
    else
    {
      Sy = 1.5 * y - 0.5 * y * y * y;
    };
    return FourierScale * 3.0 /
        ((k * k * k * k * Rs * Rs * Rs * Rs *
          (std::pow(1.0 / (Sy * Sy) + 12.0 / (k * k * k * k * Rs * Rs * Rs), 0.5))));
  }

  inline T Uk(T kk) const { return FourierScale * Rs / kk; }
};


template<class T = double>
struct RandomPhasePartition
{
  T Rs;
  T Kf;
  T NumberDensity;
  T FourierScale;
  inline RandomPhasePartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity    = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs         = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs      = rs;
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return 0.0; }

  inline T operator()(T r, T inv_radius) const { return 0.0; }

  inline T df(T r) const { return 0.0; }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T y = 0.5 * k / Kf;
    T Sy;
    if (y >= 1.0)
    {
      Sy = 1.0;
    }
    else
    {
      Sy = 1.5 * y - 0.5 * y * y * y;
    };
    return FourierScale * (0.5 * (-1.0 / Sy + std::pow(1.0 / (Sy * Sy) + 12.0 / (k * k * k * k * Rs * Rs * Rs), 0.5)));
  }

  inline T Uk(T kk) const { return FourierScale * Rs / kk; }
};


template<class T = double>
struct DerivScreenedPartition
{
  T Rc;
  T Rs;
  T SqrtWignerRadius;
  T InvSqrtWignerRadius;
  T FourierScale;
  T InvSqrtWignerCubed;
  T InvWignerRadius;
  T DerivExpansionCoef;
  T n2;

  inline DerivScreenedPartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale            = 4.0 * M_PI / ref.cellLattice().CellMeasure;
    T NumberDensity             = ref.particleCount() / ref.cellLattice().CellMeasure;
    n2                    = ref.particleCount();
    Rs                    = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    SqrtWignerRadius                = std::sqrt(Rs);
    InvSqrtWignerRadius         = 1.0 / SqrtWignerRadius;
    InvSqrtWignerCubed        = std::pow(InvSqrtWignerRadius, 3.0);
    InvWignerRadius             = 1.0 / Rs;
    DerivExpansionCoef = (1.0 / 12.0) * InvSqrtWignerCubed;
    Rc                    = ref.cellLattice().real_radius;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    Rs                    = rs;
    FourierScale            = 4.0 * M_PI / ref.cellLattice().CellMeasure;
    n2                    = ref.particleCount();
    SqrtWignerRadius                = std::sqrt(Rs);
    InvSqrtWignerRadius         = 1.0 / SqrtWignerRadius;
    InvSqrtWignerCubed        = std::pow(InvSqrtWignerRadius, 3.0);
    InvWignerRadius             = 1.0 / Rs;
    DerivExpansionCoef = (1.0 / 12.0) * InvSqrtWignerCubed;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T operator()(T r, T inv_radius) const
  {
    if (r < std::numeric_limits<T>::epsilon())
      return 0.5 * InvSqrtWignerRadius * (1.0 - r * InvSqrtWignerRadius);
    else
    {
      return 0.5 * InvSqrtWignerRadius * std::exp(-r * InvSqrtWignerRadius);
    }
  }

  inline T df(T r) const
  {
    if (r < std::numeric_limits<T>::epsilon())
      return -0.5 * InvWignerRadius * (1.0 - r * InvSqrtWignerRadius);
    else
    {
      return -0.5 * InvWignerRadius * std::exp(-r * InvSqrtWignerRadius);
    }
  }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T Rc       = rc;
    T cos_phase    = std::cos(k * Rc);
    T sin_phase    = std::sin(k * Rc);
    T invWavenum = 1.0 / k;
    T Val      = (-0.5 * FourierScale * InvSqrtWignerRadius * invWavenum) *
        (1.0 / ((1.0 + k * k * Rs) * (1.0 + k * k * Rs)) * std::exp(-rc * InvSqrtWignerRadius) * SqrtWignerRadius *
         (k * SqrtWignerRadius * (rc + 2.0 * SqrtWignerRadius + k * k * rc * Rs) * cos_phase +
          (rc + k * k * rc * Rs + SqrtWignerRadius * (1.0 - k * k * Rs)) * sin_phase));
    return Val;
  }
};

template<class T = double>
struct ElecIonPartition
{
  T Rs;
  T Kf;
  T NumberDensity;
  T FourierScale;
  inline ElecIonPartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity    = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs         = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs      = rs;
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return 0.0; }

  inline T operator()(T r, T inv_radius) const { return 0.0; }

  inline T df(T r) const { return 0.0; }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T y = 0.5 * k / Kf;
    T Sy;
    if (y >= 1.0)
    {
      Sy = 1.0;
    }
    else
    {
      Sy = 1.5 * y - 0.5 * y * y * y;
    };
    T val = 12.0 / (k * k * k * k * Rs * Rs * Rs);
    return -0.5 * FourierScale * val * std::pow(1.0 / (Sy * Sy) + val, -0.5);
  }

  inline T Uk(T kk) const { return FourierScale * Rs / kk; }
};

template<class T = double>
struct derivElecIonPartition
{
  T Rs;
  T Kf;
  T NumberDensity;
  T FourierScale;
  inline derivElecIonPartition() {}

  void reset(ParticleSystem& ref)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity    = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs         = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  void reset(ParticleSystem& ref, T rs)
  {
    FourierScale = 1.0 / ref.particleCount();
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs      = rs;
    Kf = std::pow(2.25 * M_PI, 1.0 / 3.0) / Rs;
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return 0.0; }

  inline T operator()(T r, T inv_radius) const { return 0.0; }

  inline T df(T r) const { return 0.0; }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T y = 0.5 * k / Kf;
    T Sy;
    if (y >= 1.0)
    {
      Sy = 1.0;
    }
    else
    {
      Sy = 1.5 * y - 0.5 * y * y * y;
    };
    T val = 12.0 / (k * k * k * k * Rs * Rs * Rs);
    T uk  = val * std::pow(1.0 / (Sy * Sy) + val, -0.5);
    return -0.5 * FourierScale * (uk / Rs) * (1.0 - 0.5 * val / (1.0 / (Sy * Sy) + val));
  }

  inline T Uk(T kk) const { return FourierScale * Rs / kk; }
};

template<typename T>
struct ShortRangeAdapter : RadialEvaluator<T>
{
  using ParentTable        = RadialEvaluator<T>;
  using component_type   = typename ParentTable::component_type;
  using PartitionHandlerType = PeriodicHandlerBase;

  explicit ShortRangeAdapter(PartitionHandlerType* source_handler) : OffsetValue(0), partitionHandler(source_handler) {}
  RadialEvaluator<T>* makeReplica() const override { return new ShortRangeAdapter<T>(*this); }
  inline void reset() override {}
  inline void setRadialLimit(component_type rm) { OffsetValue = partitionHandler->tally_walker_energies(rm, 1.0 / rm); }
  void registerVariablesExclusive(TunableParamSet& active) override {}
  inline component_type tally_walker_energies(component_type r) const override { return partitionHandler->tally_walker_energies(r, 1.0 / r) - OffsetValue; }
  bool put(xmlNodePtr cur) override { return true; }
  void syncVariableIndices(const TunableParamSet& active) override {}
  void applyParamValuesExclusive(const TunableParamSet& variableSet) override {}
  inline component_type f(component_type r) override { return tally_walker_energies(r); }
  inline component_type df(component_type r) override { return partitionHandler->shortDeriv(r, 1.0 / r); }
  component_type OffsetValue;
  PartitionHandlerType* partitionHandler;
};


template<class T = double>
struct SpinRandomPhasePartition
{
  T Rs;
  T kf;
  T kfm[2];
  T NumberDensity;
  T box_volume;
  T kinetic_prefactor;
  int elec_population;
  int spin_group_count;
  int spin_elec_count[2];
  inline SpinRandomPhasePartition() {}

  void reset(ParticleSystem& ref)
  {
    box_volume = ref.cellLattice().CellMeasure;
    spin_group_count  = ref.species_total();
    for (int i = 0; i < spin_group_count; ++i)
      spin_elec_count[i] = ref.last(i) - ref.first(i);
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    Rs      = std::pow(3.0 / (4.0 * M_PI * NumberDensity), 1.0 / 3.0);
    elec_population   = ref.particleCount();
    kinetic_prefactor   = 0.5;
    kf      = 0.0;
    kfm[0] = kfm[1] = 0.0;
    for (int i = 0; i < spin_group_count; i++)
    {
      T a3   = 3.0 * box_volume / (4.0 * M_PI * spin_elec_count[i]);
      kfm[i] = std::pow(9.0 * M_PI / (2.0 * a3), 1.0 / CORE_DIM);
      kf += kfm[i] * spin_elec_count[i] / ref.particleCount();
    }
  }

  void reset(ParticleSystem& ref, T rs)
  {
    NumberDensity = ref.particleCount() / ref.cellLattice().CellMeasure;
    box_volume  = ref.cellLattice().CellMeasure;
    spin_group_count   = ref.species_total();
    for (int i = 0; i < spin_group_count; ++i)
      spin_elec_count[i] = ref.last(i) - ref.first(i);
    Rs     = rs;
    elec_population  = ref.particleCount();
    kinetic_prefactor  = 0.5;
    kf     = 0.0;
    kfm[0] = kfm[1] = 0.0;
    for (int i = 0; i < spin_group_count; i++)
    {
      T a3   = 3.0 * box_volume / (4.0 * M_PI * spin_elec_count[i]);
      kfm[i] = std::pow(9.0 * M_PI / (2.0 * a3), 1.0 / CORE_DIM);
      kf += kfm[i] * spin_elec_count[i] / ref.particleCount();
    }
  }

  inline T antiderivative_r(T rc) const { return 0.0; }

  inline T potRsDerivative(T kk) const { return 0.0; }

  T GasResponseDeriv(T q, T w) const
  {
    T xd1, xd2, tiny_threshold = 0.00000001, partial_term, rq1, rq2;
    T res = 0.0;
    for (int i = 0; i < spin_group_count; i++)
    {
      if (kfm[i] > 0.0)
      {
        T xq = q / kfm[i];
        if (xq < tiny_threshold)
          xq = tiny_threshold;
        T om = w / (kfm[i] * kfm[i] * kinetic_prefactor * 2.0);
        xd1  = om / xq - xq / 2.0;
        xd2  = om / xq + xq / 2.0;
        if (std::abs(xd1 - 1.0) <= tiny_threshold)
        {
          if (xd1 >= 1.0)
            xd1 = 1.0 + tiny_threshold;
          else
            xd1 = 1.0 - tiny_threshold;
        }
        else if (std::abs(xd2 - 1.0) <= tiny_threshold)
        {
          if (xd2 >= 1.0)
            xd2 = 1.0 + tiny_threshold;
          else
            xd2 = 1.0 - tiny_threshold;
        }
        rq1    = std::log(std::abs(1.0 + xd1) / std::abs(1.0 - xd1));
        rq2    = std::log(std::abs(1.0 + xd2) / std::abs(1.0 - xd2));
        partial_term = -xd1 / (xq * kfm[i] * kfm[i] * 2.0 * kinetic_prefactor) * rq1 + xd2 / (xq * kfm[i] * kfm[i] * 2.0 * kinetic_prefactor) * rq2;
        partial_term *= kfm[i] / (8.0 * M_PI * M_PI * kinetic_prefactor * xq);
        res += partial_term;
      }
    }
    return res;
  }

  inline T operator()(T r, T inv_radius) const { return 0.0; }

  inline T df(T r) const { return 0.0; }

  inline T Fk(T k, T rc) const { return -Xk(k, rc); }

  inline T Xk(T k, T rc) const
  {
    T u    = fourier_potential(k) * box_volume / elec_population;
    T eq   = k * k * kinetic_prefactor;
    T vlr  = u * u * 2.0 * NumberDensity * eq;
    T vq   = (2.0 * M_PI * (CORE_DIM - 1.0)) / (std::pow(k, CORE_DIM - 1.0));
    T eff_potential = vq - vlr;
    T op2  = NumberDensity * 2.0 * vq * eq;
    T op = (op2 + 1.2 * (kfm[0] * kfm[0] + kfm[1] * kfm[1]) * eq * kinetic_prefactor + eq * eq);
    op      = std::sqrt(op);
    T denom = 1.0 / eff_potential - GasResponse(k, -eq);
    T dp    = -GasResponseDeriv(k, -eq);
    T s0 = 0.0, ss = 0.0;
    for (int i = 0; i < spin_group_count; i++)
    {
      if (spin_elec_count[i] > 0)
      {
        T y = 0.5 * k / kfm[i];
        if (y < 1.0)
        {
          ss = 0.5 * y * (3.0 - y * y);
        }
        else
        {
          ss = 1.0;
        }
        s0 += spin_elec_count[i] * ss / elec_population;
      }
    }
    T yq = s0 * s0 / (4.0 * k * k) * (1.0 / (eq * denom) + dp / (denom * denom)) +
        2.0 * kinetic_prefactor * vlr / (op * (std::sqrt(op2) + eq));
    return yq / box_volume;
  }

  inline T Uk(T kk) const { return 0.0; }

  T fourier_potential(T q) const
  {
    T a = 0.0, bare_coulomb;
    if (q > 0.0)
    {
      bare_coulomb = 4.0 * M_PI / (q * q);
      a      = 2.0 * NumberDensity * bare_coulomb / (kinetic_prefactor * q * q);
    }
    return -0.5 + 0.5 * std::sqrt(1.0 + a);
  }

  T GasResponse(T q, T w) const
  {
    T xd1, xd2, tiny_threshold = 0.00000001, partial_term, rq1, rq2;
    T res = 0.0;
    for (int i = 0; i < spin_group_count; i++)
    {
      if (kfm[i] > 0.0)
      {
        T xq = q / kfm[i];
        if (xq < tiny_threshold)
          xq = tiny_threshold;
        T om = w / (kfm[i] * kfm[i] * kinetic_prefactor * 2.0);
        xd1  = om / xq - xq / 2.0;
        xd2  = om / xq + xq / 2.0;
        if (std::abs(xd1 - 1.0) <= tiny_threshold)
        {
          if (xd1 >= 1.0)
            xd1 = 1.0 + tiny_threshold;
          else
            xd1 = 1.0 - tiny_threshold;
        }
        else if (std::abs(xd2 - 1.0) <= tiny_threshold)
        {
          if (xd2 >= 1.0)
            xd2 = 1.0 + tiny_threshold;
          else
            xd2 = 1.0 - tiny_threshold;
        }
        rq1    = std::log(std::abs(1.0 + xd1) / std::abs(1.0 - xd1));
        rq2    = std::log(std::abs(1.0 + xd2) / std::abs(1.0 - xd2));
        partial_term = -1.0 + 0.5 * (1.0 - xd1 * xd1) / xq * rq1 - 0.50 * (1.0 - xd2 * xd2) / xq * rq2;
        partial_term *= kfm[i] / (8.0 * M_PI * M_PI * kinetic_prefactor);
        res += partial_term;
      }
    }
    return res;
  }
};

}
#endif
