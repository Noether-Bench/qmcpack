

#ifndef SIMLIB_PERIODICBASIS_H
#define SIMLIB_PERIODICBASIS_H

#include "SpatialSets/ParticleSystem.h"
#include "Arenas/PackedBuffer.h"
#include "precision_types.h"

namespace simlib
{

struct PeriodicBasis
{
  DECLARE_PRECISION_TYPES

  int ElemTotal;
  fullPrecisionReal m_cutoff;

  using LatticeType = simlib::PeriodicCell;

  LatticeType PeriodicCell;

public:
  PeriodicBasis(const LatticeType& ref) : m_cutoff(0.0), PeriodicCell(ref)
  {
  }

  virtual ~PeriodicBasis() = default;

  inline int BasisDimension() const { return ElemTotal; }

  virtual fullPrecisionReal h(int n, fullPrecisionReal r) const = 0;
  virtual fullPrecisionReal radialInt(int n) const         = 0;
  virtual fullPrecisionReal slope_dr(int n, fullPrecisionReal r) const { return 0.0; };
  virtual fullPrecisionReal c(int m, fullPrecisionReal k) const = 0;
  virtual fullPrecisionReal coef_deriv_k(int m, fullPrecisionReal k) const { return 0.0; };


  inline fullPrecisionReal df(int m, fullPrecisionReal r) const { return slope_dr(m, r); };



  inline fullPrecisionReal f(fullPrecisionReal r, const std::vector<fullPrecisionReal>& param_vec) const
  {
    fullPrecisionReal f = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      f += param_vec[n] * h(n, r);
    return f;
  }


  inline fullPrecisionReal radial_deriv(fullPrecisionReal r, const std::vector<fullPrecisionReal>& param_vec) const
  {
    fullPrecisionReal df = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      df += param_vec[n] * slope_dr(n, r);
    return df;
  }



  inline fullPrecisionReal fk(fullPrecisionReal k, const std::vector<fullPrecisionReal> param_vec) const
  {
    fullPrecisionReal fk = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      fk += param_vec[n] * c(n, k);
    return fk;
  }


  inline fullPrecisionReal kspace_deriv(fullPrecisionReal k, const std::vector<fullPrecisionReal> param_vec) const
  {
    fullPrecisionReal dfk = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      dfk += param_vec[n] * coef_deriv_k(n, k);
    return dfk;
  }

  virtual void set_cutoff(fullPrecisionReal rc) = 0;
  inline fullPrecisionReal get_cutoff() const { return m_cutoff; }
  inline fullPrecisionReal get_cell_volume() const { return PeriodicCell.CellMeasure; }
  inline void set_cell_lattice(const LatticeType& ref) { PeriodicCell = ref; }
  inline const LatticeType& get_cell_lattice() const { return PeriodicCell; }
};

}

#endif
