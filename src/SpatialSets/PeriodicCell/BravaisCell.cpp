

#include "CellAnalyzer.h"

namespace simlib
{
template<class T, unsigned D>
BravaisCell<T, D>::BravaisCell()
{
  explicitly_given = false;
  periodic_dims          = 0;
  vacuum_factor        = 1.0;
  R.setDiagonal(1e10);
  G      = R;
  M      = R;
  CellMeasure = 1;
  reset();
}

template<class T, unsigned D>
bool BravaisCell<T, D>::isOutsideCell(const FixedVector<T, D>& u) const
{
  for (int i = 0; i < D; ++i)
    if (std::abs(u[i]) > 0.5)
      return true;
  return false;
}


template<class T, unsigned D>
template<class TT>
void BravaisCell<T, D>::set(const FullTensor<TT, D>& lat)
{
  explicitly_given = true;
  R                  = lat;
  reset();
}

template<class T, unsigned D>
void BravaisCell<T, D>::reset()
{
  G      = invert_tensor(R);
  Gt     = swapped_axes(G);
  CellMeasure = std::abs(det(R));
  M   = dot(R, swapped_axes(R));
  T t = TWO_PI_RAD * TWO_PI_RAD;
  Mg  = t * dot(swapped_axes(G), G);
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      Rv[i][j] = R(i, j);
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      Gv[i][j] = G(j, i);
  for (int i = 0; i < D; ++i)
  {
    extents[i]        = std::sqrt(dot(Rv[i], Rv[i]));
    inv_axis_length[i] = 1.0 / extents[i];
  }
  cell_center = 0.0;
  for (int i = 0; i < D; ++i)
    cell_center += Rv[i];
  cell_center *= .5;
  CellAnalyzer<T, D> analyzer;
  periodicity_kind        = analyzer(periodic_dims);
  is_diagonal         = analyzer.isDiagonalCell(R);
  ABC                  = analyzer.calcCellAngles(Rv, inv_axis_length);
  equal_volume_radius    = analyzer.calcEqualVolumeRadius(Rv);
  equal_volume_radius_G  = analyzer.calcEqualVolumeRadius(Gv);
  image_safe_radius = analyzer.calcImageSafeRadius(Rv);
  if (equal_volume_radius > image_safe_radius &&
      equal_volume_radius - image_safe_radius <= equal_volume_radius * std::numeric_limits<float>::epsilon() * 2)
    equal_volume_radius = image_safe_radius;
  image_safe_radius_sq = image_safe_radius * image_safe_radius;
}

template<class T, unsigned D>
BravaisCell<T, D>& BravaisCell<T, D>::operator*=(T sc)
{
  R *= sc;
  reset();
  return *this;
}

template<class T, unsigned D>
void BravaisCell<T, D>::print(std::ostream& os, int level) const
{
  std::string length_unit_label = "length_unit";

  std::string cell_label = "  PeriodicCell (" + length_unit_label + "):";
  std::string pad(cell_label.length(), ' ');
  os << cell_label;
  for (int i = 0; i < D; ++i)
  {
    if (i > 0)
    {
      os << pad;
    }
    os << Rv[i] << std::endl;
  }
  if (level > 0)
  {
    os << std::endl;
    os << "  Boundary Conditions: ";
    for (int i = 0; i < D; ++i)
    {
      if (periodic_dims[i])
        os << " p ";
      else
        os << " n ";
    }
    os << std::endl;
    if (vacuum_factor != 1.0)
      os << "  Vacuum scale: " << vacuum_factor << std::endl;
  }
  if (level > 1)
  {
    os << std::endl;
    os << "  Volume (Bohr^3) = " << CellMeasure << std::endl;
    os << std::endl;
    os << "  Reciprocal vectors without 2*pi.\n";
    for (int i = 0; i < D; ++i)
      os << "    g_" << i + 1 << " = " << Gv[i] << std::endl;
    os << std::endl;
    os << "  Metric tensor in real-space.\n";
    for (int i = 0; i < D; ++i)
    {
      os << "    h_" << i + 1 << " = ";
      for (int j = 0; j < D; ++j)
      {
        os << M(i, j) << " ";
      }
      os << std::endl;
    }
    os << std::endl;
    os << "  Metric tensor in g-space.\n";
    for (int i = 0; i < D; ++i)
    {
      os << "    h_" << i + 1 << " = ";
      for (int j = 0; j < D; ++j)
      {
        os << Mg(i, j) << " ";
      }
      os << std::endl;
    }
  }
}

template<class T, unsigned D>
inline bool operator==(const BravaisCell<T, D>& lhs, const BravaisCell<T, D>& rhs)
{
  for (int i = 0; i < D * D; ++i)
    if (std::abs(lhs.R[i] - rhs.R[i]) > std::numeric_limits<T>::epsilon())
      return false;
  return true;
}

template<class T, unsigned D>
inline bool operator!=(const BravaisCell<T, D>& lhs, const BravaisCell<T, D>& rhs)
{
  return !(lhs == rhs);
}

template struct BravaisCell<double, CORE_DIM>;
template void BravaisCell<double, CORE_DIM>::set(const FullTensor<double, CORE_DIM>& cell_matrix);
template void BravaisCell<double, CORE_DIM>::set(const FullTensor<float, CORE_DIM>& cell_matrix);

template struct BravaisCell<float, CORE_DIM>;
template void BravaisCell<float, CORE_DIM>::set(const FullTensor<double, CORE_DIM>& cell_matrix);
template void BravaisCell<float, CORE_DIM>::set(const FullTensor<float, CORE_DIM>& cell_matrix);


}
