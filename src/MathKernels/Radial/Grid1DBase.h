

#ifndef SIMLIB_GRID1D_BASE
#define SIMLIB_GRID1D_BASE


#include <algorithm>
#include <cmath>
#include <memory>
#include "CoreContainers/CoreVector.h"
#include "MathKernels/Radial/GridElemTraits.h"
#include "uspline/spline_base.h"

namespace simlib
{
template<class T, class CT = Vector<T>>
struct Grid1DBase
{
  using value_type = T;
  using Storage_t    = CT;


  int GridKind;
  int node_count;
  value_type lower_bound;
  value_type upper_bound;
  value_type NodeSpacing;
  double StepInv;

  Storage_t X;


  inline Grid1DBase() : GridKind(0), node_count(0), lower_bound(0), upper_bound(0), NodeSpacing(0), StepInv(0.) {}

  virtual std::unique_ptr<Grid1DBase<T, CT>> makeReplica() const = 0;

  virtual ~Grid1DBase() = default;

  inline int getGridKind() const { return GridKind; }

  inline int resolveSlot(T r) const
  {
    int k;
    int klo = 0;
    int khi = this->size();
    while (khi - klo > 1)
    {
      k = (khi + klo) >> 1;
      if (X[k] > r)
        khi = k;
      else
        klo = k;
    }
    return klo;
  }

  inline T& operator[](int i) { return X[i]; }
  inline T& operator()(int i) { return X[i]; }
  inline T operator[](int i) const { return X[i]; }
  inline T operator()(int i) const { return X[i]; }

  inline const T* data() const { return &(X[0]); }
  inline T* data() { return &(X[0]); }

  inline T dh() const { return NodeSpacing; }
  inline T r(int i) const { return X[i]; }
  inline T dr(int i) const { return X[i + 1] - X[i]; }
  inline int size() const { return node_count; }
  inline T sample_coord_min() const { return lower_bound; }
  inline T outermost_radius() const { return upper_bound; }

  template<typename T1>
  inline int locateWithOffset(T r, T1& pair_separation) const
  {
    int Loc = findCell(r);
    pair_separation    = (r - X[Loc]);
    return Loc;
  }

  virtual int findCell(T r) const = 0;

  virtual void set(T ri, T rf, int n) = 0;
};

template<class T, class CT = Vector<T>>
struct UniformGrid : public Grid1DBase<T, CT>
{
  using Grid1DBase<T, CT>::GridKind;
  using Grid1DBase<T, CT>::node_count;
  using Grid1DBase<T, CT>::lower_bound;
  using Grid1DBase<T, CT>::upper_bound;
  using Grid1DBase<T, CT>::NodeSpacing;
  using Grid1DBase<T, CT>::StepInv;
  using Grid1DBase<T, CT>::X;

  std::unique_ptr<Grid1DBase<T, CT>> makeReplica() const override
  {
    return std::make_unique<UniformGrid<T, CT>>(*this);
  }

  inline int findCell(T r) const override { return static_cast<int>((static_cast<double>(r) - X[0]) * StepInv); }

  inline void set(T ri, T rf, int n) override
  {
    GridKind     = UNIFORM_1DGRID;
    lower_bound = ri;
    upper_bound = rf;
    node_count  = n;
    X.resize(n);
    double step_double = (static_cast<double>(rf) - static_cast<double>(ri)) / static_cast<double>(n - 1);
    NodeSpacing           = step_double;
    StepInv        = 1.0 / step_double;
    for (int i = 0; i < n; i++)
      X[i] = ri + step_double * i;
  }

  inline UniformAxis uspline_grid()
  {
    UniformAxis bin_counts;
    bin_counts.start     = lower_bound;
    bin_counts.end       = upper_bound;
    bin_counts.num       = node_count;
    bin_counts.delta     = NodeSpacing;
    bin_counts.inv_step = StepInv;

    return bin_counts;
  }
};

template<class T, class CT = Vector<T>>
struct GeometricGrid : public Grid1DBase<T, CT>
{
  using Grid1DBase<T, CT>::GridKind;
  using Grid1DBase<T, CT>::node_count;
  using Grid1DBase<T, CT>::lower_bound;
  using Grid1DBase<T, CT>::upper_bound;
  using Grid1DBase<T, CT>::NodeSpacing;
  using Grid1DBase<T, CT>::X;
  T InvLogStep;

  std::unique_ptr<Grid1DBase<T, CT>> makeReplica() const override { return std::make_unique<GeometricGrid<T, CT>>(*this); }

  inline int findCell(T r) const override { return static_cast<int>(std::log(r / X[0]) * InvLogStep); }

  inline void set(T ri, T rf, int n) override
  {
    GridKind     = GEOMETRIC_1DGRID;
    lower_bound = ri;
    upper_bound = rf;
    node_count  = n;
    double ratio      = rf / ri;
    double log_span  = std::log(ratio);
    double log_grid_spacing = log_span / static_cast<double>(n - 1);
    X.resize(n);
    X[0] = ri;
    for (int i = 1; i < n; i++)
      X[i] = ri * std::exp(i * log_grid_spacing);
    NodeSpacing           = log_grid_spacing;
    InvLogStep = 1.0 / log_grid_spacing;
  }
};

template<class T, class CT = Vector<T>>
struct GeometricOriginGrid : public Grid1DBase<T, CT>
{
  using Grid1DBase<T, CT>::GridKind;
  using Grid1DBase<T, CT>::node_count;
  using Grid1DBase<T, CT>::lower_bound;
  using Grid1DBase<T, CT>::upper_bound;
  using Grid1DBase<T, CT>::NodeSpacing;
  using Grid1DBase<T, CT>::X;
  T InvLower;
  T InvUpper;

  std::unique_ptr<Grid1DBase<T, CT>> makeReplica() const override
  {
    return std::make_unique<GeometricOriginGrid<T, CT>>(*this);
  }

  inline int findCell(T r) const override { return static_cast<int>(std::log(r * InvUpper + 1.0) * InvLower); }

  inline void set(T ri, T rf, int n) override
  {
    GridKind     = GEOMETRIC_ORIGIN_1DGRID;
    lower_bound = ri;
    upper_bound = rf;
    node_count  = n;
    InvLower    = 1.0 / ri;
    InvUpper    = 1.0 / rf;
    X.resize(n);
    for (int i = 0; i < n; i++)
      X[i] = rf * (std::exp(ri * i) - 1.0);
    NodeSpacing = 0.0;
  }
};

template<class T, class CT = Vector<T>>
struct TabulatedGrid : public Grid1DBase<T, CT>
{
  using Grid1DBase<T, CT>::GridKind;
  using Grid1DBase<T, CT>::node_count;
  using Grid1DBase<T, CT>::lower_bound;
  using Grid1DBase<T, CT>::upper_bound;
  using Grid1DBase<T, CT>::NodeSpacing;
  using Grid1DBase<T, CT>::X;

  TabulatedGrid() { GridKind = TABULATED_1DGRID; }

  template<class VA>
  TabulatedGrid(const VA& nv)
  {
    GridKind = TABULATED_1DGRID;
    assign(nv.begin(), nv.end());
  }

  std::unique_ptr<Grid1DBase<T, CT>> makeReplica() const override
  {
    return std::make_unique<TabulatedGrid<T, CT>>(*this);
  }


  template<class IT>
  void assign(IT first_it, IT last_it)
  {
    node_count = last_it - first_it;
    X.resize(node_count);
    copy(first_it, last_it, X.begin());
    lower_bound = X[0];
    upper_bound = X[node_count - 1];
    int nf      = node_count / 2;
    NodeSpacing       = X[nf] - X[nf - 1];
  }

  inline void resize(int n)
  {
    if (X.size() != n)
      X.resize(n);
  }

  inline int findCell(T r) const override
  {
    int k;
    int klo = 0;
    int khi = node_count;
    while (khi - klo > 1)
    {
      k = (khi + klo) >> 1;
      if (X[k] > r)
        khi = k;
      else
        klo = k;
    }
    return klo;
  }

  inline void set(T ri, T rf, int n) override
  {
    lower_bound = ri;
    upper_bound = rf;
    node_count  = n;
  }
};

template<class T>
std::ostream& operator<<(std::ostream& out, const Grid1DBase<T>& rhs)
{
  for (int i = 0; i < rhs.size(); i++)
    out << i << " " << rhs.r(i) << " " << rhs.dr(i) << std::endl;
  return out;
}

}
#endif
