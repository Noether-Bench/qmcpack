

#ifndef CORE_CRYSTALLATTICE_H
#define CORE_CRYSTALLATTICE_H
#include <limits>
#include <iostream>
#include "config/stdlib/MathDefs.h"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"
#include "LongRangeSplitParams.h"

namespace simlib
{
enum
{
  CELL_NONPERIODIC = 0,
  CELL_WIRE = 1,
  CELL_SLAB = 3,
  SUPERCELL_PERIODIC = 7,
  LAYOUT_OFFSET     = 32
};

template<class T, unsigned D>
struct BravaisCell : public LongRangeSplitParams<T, D>
{
public:
  using WorkFloat = T;
  using ParentTable = LongRangeSplitParams<T, D>;

  enum
  {
    DIM = D
  };
  using ScalarReal = T;
  using ParticlePoint = FixedVector<T, D>;
  using BaseTensor = FullTensor<T, D>;

  BravaisCell();

  const auto& getPeriodicDims() const { return periodic_dims; }
  const auto& getRecipMat() const { return G; }
  const auto& getRecipVecs() const { return Gv; }
  int getCellType() const { return periodicity_kind; }
  const auto& getCellMatrix() const { return R; };
  const auto& getInvAxisLength() const { return inv_axis_length; }
  const auto& getAxisLength() const { return extents; }
  const auto& getRealCutoffs() const { return Rv; }
  const auto& getVacuumFactor() const { return vacuum_factor; }
  bool getExplicitlyGiven() const { return explicitly_given; }
  auto& getCellMatrix() { return R; };
  auto getCellVolume() const { return CellMeasure; }
  auto getCellCenter() const { return cell_center; }
  auto getImageSafeRadiusSq() const { return image_safe_radius_sq; }
  auto getEqualVolumeRadius() const { return equal_volume_radius; }
  auto getEqualVolumeRadius_G() const { return equal_volume_radius_G; }
  auto getImageSafeRadius() const { return image_safe_radius; }
  void setPeriodicDims(FixedVector<int, D> bbc)
  {
    periodic_dims = bbc;
    reset();
  }

  void setVacuumFactor(WorkFloat volume_factor)
  {
    vacuum_factor = volume_factor;
    reset();
  }

  bool isDiagonal() const { return is_diagonal; }

  bool is_diagonal;
  int periodicity_kind;
  FixedVector<int, D> periodic_dims{false, false, false};
  T vacuum_factor = 1.0;
  ScalarReal CellMeasure;
  ScalarReal equal_volume_radius;
  ScalarReal image_safe_radius;
  ScalarReal image_safe_radius_sq;
  ScalarReal equal_volume_radius_G;
  BaseTensor R;
  BaseTensor G;
  BaseTensor Gt;
  BaseTensor M;
  BaseTensor Mg;
  ParticlePoint extents;
  ParticlePoint inv_axis_length;
  ParticlePoint cell_center;
  FixedVector<ParticlePoint, D> Rv;
  FixedVector<ParticlePoint, D> Gv;
  ParticlePoint ABC;
  bool explicitly_given = false;

  inline bool isInCell(const FixedVector<T, D>& u) const
  {
    bool in_cell = true;
    for (int dim = 0; dim < D; dim++)
      in_cell &= (periodic_dims[dim] || (u[dim] >= T(0) && u[dim] < T(1)));
    return in_cell;
  }

  inline ParticlePoint a(int i) const { return Rv[i]; }

  inline ParticlePoint b(int i) const { return Gv[i]; }

  template<class T1>
  inline ParticlePoint toLattice(const FixedVector<T1, D>& r) const
  {
    return dot(r, G);
  }

  template<class T1>
  inline ParticlePoint toLatticeWrapped(const FixedVector<T1, D>& r) const
  {
    ParticlePoint frac_coords;
    frac_coords = toLattice(r);
    for (int i = 0; i < D; i++)
      if (-std::numeric_limits<T1>::epsilon() < frac_coords[i] && frac_coords[i] < 0)
        frac_coords[i] = T1(0.0);
      else
        frac_coords[i] -= std::floor(frac_coords[i]);
    return frac_coords;
  }

  template<class T1>
  inline ParticlePoint toEuclidean(const FixedVector<T1, D>& c) const
  {
    return dot(c, R);
  }

  bool isOutsideCell(const FixedVector<T, D>& u) const;

  template<typename T1>
  BravaisCell<T, D>& operator=(const BravaisCell<T1, D>& rhs)
  {
    ParentTable::product_cutoff         = rhs.product_cutoff;
    ParentTable::LR_recip_cutoff                 = rhs.LR_recip_cutoff;
    ParentTable::real_radius                 = rhs.real_radius;
    ParentTable::grid_point_count = rhs.grid_point_count;
    ParentTable::ndim                  = rhs.ndim;

    explicitly_given = rhs.explicitly_given;
    periodic_dims          = rhs.periodic_dims;
    periodicity_kind      = rhs.getCellType();
    vacuum_factor        = rhs.vacuum_factor;
    R                  = rhs.R;
    reset();
    return *this;
  }

  template <typename PT>
  inline void minImageWrap(FixedVector<PT, D>& c) const
  {
    if (periodicity_kind)
    {
      FixedVector<T, D> u = dot(c, G);
      for (int i = 0; i < D; ++i)
        u[i] = u[i] - round(u[i]);
      c = dot(u, R);
    }
  }

  inline T Dot(const ParticlePoint& ra, const ParticlePoint& rb) const { return dot(ra, dot(M, rb)); }

  inline ParticlePoint frac_k_to_cart(const ParticlePoint& kin) const { return TWO_PI_RAD * dot(G, kin); }

  inline ParticlePoint k_lattice(const ParticlePoint& kin) const { return dot(R, kin) / TWO_PI_RAD; }

  inline T ksq(const ParticlePoint& kin) const { return dot(kin, dot(Mg, kin)); }

  BravaisCell<T, D>& operator*=(T sc);

  template<class TT>
  void set(const FullTensor<TT, D>& lat);

  void reset();


  void print(std::ostream&, int level = 2) const;

  template<class TT, unsigned DD>
  friend struct BravaisCell;

  friend class LatticeReader;
};

extern template struct BravaisCell<double, CORE_DIM>;
extern template void BravaisCell<double, CORE_DIM>::set(const FullTensor<double, CORE_DIM>& cell_matrix);
extern template void BravaisCell<double, CORE_DIM>::set(const FullTensor<float, CORE_DIM>& cell_matrix);

extern template struct BravaisCell<float, CORE_DIM>;
extern template void BravaisCell<float, CORE_DIM>::set(const FullTensor<double, CORE_DIM>& cell_matrix);
extern template void BravaisCell<float, CORE_DIM>::set(const FullTensor<float, CORE_DIM>& cell_matrix);

}

#endif
