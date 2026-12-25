

#ifndef SIMLIB_CELL_ANALYZER_H
#define SIMLIB_CELL_ANALYZER_H
#include "CoreContainers/FixedVector.h"
#include "BravaisCell.h"

namespace simlib
{
enum
{
  BULK_CORNER = SUPERCELL_PERIODIC,
  BULK_NOCORNER = SUPERCELL_PERIODIC + 1,
  BULK_ORTHO = SUPERCELL_PERIODIC + 2,
  BULK_EXT = SUPERCELL_PERIODIC + 3,
  SLAB_CORNER = CELL_SLAB,
  SLAB_NOCORNER = CELL_SLAB + 1,
  SLAB_ORTHO = CELL_SLAB + 2,
  SLAB_EXT = CELL_SLAB + 3
};


template<typename T, unsigned D>
struct CellAnalyzer
{};

template<typename T>
struct CellAnalyzer<T, 3>
{
  using ParticlePoint = FixedVector<T, 3>;
  using BaseTensor          = FullTensor<T, 3>;
  int cell_code;

  inline ParticlePoint calcCellAngles(const FixedVector<ParticlePoint, 3>& Rv,
                                           const ParticlePoint& inv_axis_length)
  {
    const T angle_scale_deg = 180.0 / M_PI;
    return ParticlePoint(angle_scale_deg * std::acos(dot(Rv[0], Rv[1]) * inv_axis_length[0] * inv_axis_length[1]),
                             angle_scale_deg * std::acos(dot(Rv[1], Rv[2]) * inv_axis_length[1] * inv_axis_length[2]),
                             angle_scale_deg * std::acos(dot(Rv[2], Rv[0]) * inv_axis_length[2] * inv_axis_length[0]));
  }

  inline T calcEqualVolumeRadius(FixedVector<ParticlePoint, 3>& a)
  {
    T min_sq_dist = 0.5 * std::numeric_limits<T>::max();
    if (cell_code == SUPERCELL_PERIODIC || cell_code == SUPERCELL_PERIODIC + LAYOUT_OFFSET)
    {
      for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
          for (int k = -1; k <= 1; k++)
            if (i || j || k)
            {
              ParticlePoint L = (static_cast<T>(i) * a[0] + static_cast<T>(j) * a[1] + static_cast<T>(k) * a[2]);
              min_sq_dist                = std::min(min_sq_dist, dot(L, L));
            }
    }
    else if (cell_code == CELL_SLAB || cell_code == CELL_SLAB + LAYOUT_OFFSET)
    {
      for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
          if (i || j)
          {
            ParticlePoint L = (static_cast<T>(i) * a[0] + static_cast<T>(j) * a[1]);
            min_sq_dist                = std::min(min_sq_dist, dot(L, L));
          }
    }
    else if (cell_code == CELL_WIRE || cell_code == CELL_WIRE + LAYOUT_OFFSET)
    {
      min_sq_dist = dot(a[0], a[0]);
    }
    return 0.5 * std::sqrt(min_sq_dist);
  }

  inline T calcImageSafeRadius(FixedVector<ParticlePoint, 3>& a)
  {
    T scr = 0.5 * std::numeric_limits<T>::max();
    for (int i = 0; i < 3; ++i)
    {
      ParticlePoint A   = a[i];
      ParticlePoint B   = a[(i + 1) % 3];
      ParticlePoint C   = a[(i + 2) % 3];
      ParticlePoint BxC = vectorProduct(B, C);
      T pair_separation                = 0.5 * std::abs(dot(A, BxC)) / std::sqrt(dot(BxC, BxC));
      scr                   = std::min(scr, pair_separation);
    }
    return scr;
  }

  inline bool isDiagonalCell(const BaseTensor& R) const
  {
    T abs_off_sum = std::abs(R(0, 1)) + std::abs(R(0, 2)) + std::abs(R(1, 0)) + std::abs(R(1, 2)) + std::abs(R(2, 0)) +
        std::abs(R(2, 1));
    return (abs_off_sum < std::numeric_limits<T>::epsilon());
  }

  inline int operator()(const FixedVector<int, 3>& box) { return cell_code = box[0] + 2 * (box[1] + box[2] * 2); }
};

template<typename T>
struct CellAnalyzer<T, 2>
{
  using ParticlePoint = FixedVector<T, 2>;
  using BaseTensor          = FullTensor<T, 2>;

  inline ParticlePoint calcCellAngles(const FixedVector<ParticlePoint, 2>& Rv,
                                           const ParticlePoint& inv_axis_length)
  {
    const T angle_scale_deg = 180.0 / M_PI;
    return ParticlePoint(angle_scale_deg * std::acos(dot(Rv[0], Rv[1]) * inv_axis_length[0] * inv_axis_length[1]), 0.0);
  }

  inline T calcEqualVolumeRadius(FixedVector<ParticlePoint, 2>& a)
  {
    T min_sq_dist;
    T innerProductValue               = dot(a[0], a[1]);
    ParticlePoint L0 = a[0] - innerProductValue * a[1];
    ParticlePoint L1 = a[1] - innerProductValue * a[0];
    min_sq_dist                 = 0.5 * std::min(std::sqrt(dot(L0, L0)), std::sqrt(dot(L1, L1)));
    return min_sq_dist;
  }

  inline T calcImageSafeRadius(FixedVector<ParticlePoint, 2>& a)
  {
    T first_norm  = std::sqrt(dot(a[0], a[0]));
    T second_norm  = std::sqrt(dot(a[1], a[1]));
    T inter_angle = std::acos(dot(a[0], a[1]) / (first_norm * second_norm));
    T supp_angle = M_PI - inter_angle;
    T theta  = std::min(inter_angle, supp_angle);
    T pair_separation   = std::min(first_norm, second_norm);
    return 0.5 * std::sin(theta) * pair_separation;
  }

  inline bool isDiagonalCell(const FullTensor<T, 2>& R) const
  {
    T abs_off_sum = std::abs(R(0, 1)) + std::abs(R(1, 0));
    return (abs_off_sum < std::numeric_limits<T>::epsilon());
  }

  inline int operator()(const FixedVector<int, 2>& box)
  {
    return (box[0] + 2 * box[1]) ? SUPERCELL_PERIODIC : CELL_NONPERIODIC;
  }
};

template<typename T>
struct CellAnalyzer<T, 1>
{
  using ParticlePoint = FixedVector<T, 1>;
  inline T calcEqualVolumeRadius(FixedVector<ParticlePoint, 1>& a) { return a[0] * 0.5; }

  inline bool isDiagonalCell(const FullTensor<T, 1>& R) const { return true; }

  inline int operator()(const FixedVector<int, 1>& box) { return (box[0]) ? SUPERCELL_PERIODIC : CELL_NONPERIODIC; }
};

template<typename T>
inline bool has_shorter_vector(FixedVector<FixedVector<T, 3>, 3>& rb)
{
  const T eps = 10.0 * std::numeric_limits<T>::epsilon();
  int hi_idx    = 0;
  T max_sq_radius     = dot(rb[0], rb[0]);
  for (int i = 1; i < 3; i++)
  {
    T r2 = dot(rb[i], rb[i]);
    if ((r2 - max_sq_radius) > eps)
    {
      max_sq_radius = r2;
      hi_idx  = i;
    }
  }

  T outermost_radius = std::sqrt(max_sq_radius);
  T tol  = 4.0 * outermost_radius * eps;

  FixedVector<FixedVector<T, 3>, 4> trial_basis;
  trial_basis[0] = rb[0] + rb[1] - rb[2];
  trial_basis[1] = rb[0] + rb[2] - rb[1];
  trial_basis[2] = rb[1] + rb[2] - rb[0];
  trial_basis[3] = rb[0] + rb[1] + rb[2];
  for (int i = 0; i < 4; ++i)
  {
    T r2 = dot(trial_basis[i], trial_basis[i]);
    if ((r2 - max_sq_radius) < -tol)
    {
      rb[hi_idx] = trial_basis[i];
      return true;
    }
  }
  return false;
}
template<typename T>
inline void reduce_basis_vectors(FixedVector<FixedVector<T, 3>, 3>& rb)
{
  int iterationCap = 10000;

  for (int count = 0; count < iterationCap; count++)
  {
    FixedVector<FixedVector<T, 3>, 3> sample_record(rb);
    bool lr_box_scaled = false;
    for (int i = 0; i < 3; ++i)
    {
      rb[i]   = 0.0;
      lr_box_scaled = has_shorter_vector(rb);
      rb[i]   = sample_record[i];
      if (lr_box_scaled)
        break;
    }
    if (!lr_box_scaled && !has_shorter_vector(rb))
      return;
  }

  throw std::runtime_error("Reduced basis not found in permitted number of iterations. "
                           "Check units cell or contact a developer.");
}

}
#endif
