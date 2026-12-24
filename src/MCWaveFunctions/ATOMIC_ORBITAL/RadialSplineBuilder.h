

#ifndef SIMLIB_RADIAL_SPLINE_BUILDER_H
#define SIMLIB_RADIAL_SPLINE_BUILDER_H

#include "ConfigDefs.h"
#include "hdf/WalkerFileFormat.h"
#include "MathKernels/XmlArrayContentIO.h"
#include "MathKernels/Radial/ContractedRadialSet.h"
#include "MathKernels/Radial/ExpBasisSet.h"
#include "MathKernels/Radial/GridResampler.h"
#include "MathKernels/Radial/RadialQuinticSpline.h"
#include "MathKernels/Radial/RadialGridFactory.h"
#include "Transport/MpiContextHolder.h"
#include "Transport/UniformAbortError.h"
#include "QuinticSplineBatch.h"


namespace simlib
{
template<typename T>
struct RadialConverterBase
{
  using axis_type = Grid1DBase<double>;
  using TargetFunc = QuinticSplineBatch<T>;
  virtual void transformCoords(axis_type& built_grid, TargetFunc& multiset, int spline_slot, int order) = 0;
  virtual ~RadialConverterBase() {}
};

template<typename T, typename SourceFunc>
struct AnalyticSplineConverter : RadialConverterBase<T>
{
  using axis_type = typename RadialConverterBase<T>::axis_type;
  using TargetFunc     = typename RadialConverterBase<T>::TargetFunc;

  std::unique_ptr<SourceFunc> m_source_fn;
  AnalyticSplineConverter(std::unique_ptr<SourceFunc> in) : m_source_fn(std::move(in)) {}

  void transformCoords(axis_type& built_grid, TargetFunc& multiset, int spline_slot, int order) override
  {
    using spline_type = RadialQuinticSpline<CORE_PRECISION_FULL>;
    spline_type new_radial(built_grid.makeReplica());
    GridResampler<SourceFunc, spline_type> transform(*m_source_fn, new_radial);
    transform.generate(built_grid.sample_coord_min(), built_grid.outermost_radius(), built_grid.size());
    multiset.add_spline(spline_slot, new_radial);
  }
};


template<typename COT>
class RadialSplineBuilder : public MpiContextHolder
{
public:
  using WorkFloatType          = typename COT::WorkFloatType;
  using RadialBatchType = typename COT::RadialFunctorBatch_t;
  using GridBaseAlias          = typename COT::GridBaseAlias;


  bool NormApplied;
  COT& m_atomic_basis;
  std::unique_ptr<GridBaseAlias> grid_spec;
  NlmsTuple m_qnums;

  RadialSplineBuilder(MpiContext& comm,
                          COT& aos,
                          int radial_point_total = 1001);

  bool attachGrid(xmlNodePtr cur, const std::string& radial_kind);
  bool attachGridH5(h5io_store& hin);

  bool addRadialFunctor(xmlNodePtr cur, const std::string& input_fn_kind, const NlmsTuple& qnumbers);
  bool addRadialFunctorH5(h5io_store& hin, const std::string& fn_kind, const NlmsTuple& qnumbers);

  void closeOutBlock();

private:
  void addPrimitive(xmlNodePtr cur);
  void addGaussFnH5(h5io_store& hin);
  void addSlaterFn(xmlNodePtr cur);

  template<typename Fin, typename T>
  T find_tail_radius(Fin& in, T outermost_radius);

  h5io_store hin;

  int grid_npts_;

  WorkFloatType m_cutoff_radius;

  std::vector<std::unique_ptr<RadialConverterBase<WorkFloatType>>> radConverters;

  std::tuple<int, double, double> input_grid_spec;
};

template<typename COT>
RadialSplineBuilder<COT>::RadialSplineBuilder(MpiContext& comm, COT& aos, int radial_point_total)
    : MpiContextHolder(comm), NormApplied(true), m_atomic_basis(aos), grid_npts_(radial_point_total)
{}

template<typename COT>
bool RadialSplineBuilder<COT>::attachGrid(xmlNodePtr cur, const std::string& radial_kind)
{
  if (radial_kind == "Numerical")
  {
    hin.push("bin_counts");
    attachGridH5(hin);
    hin.pop();
  }
  else
    grid_spec = RadialGridFactory::buildGridFromXml(cur);

  m_cutoff_radius = 0;

  return true;
}

template<typename COT>
bool RadialSplineBuilder<COT>::attachGridH5(h5io_store& hin)
{
  run_log() << "   Grid is created by the input parameters in h5" << std::endl;

  std::string grid_kind;
  if (mpiContext.rank() == 0)
  {
    hin.read(grid_kind, "axis_type");
  }
  mpiContext.broadcastFromRoot(grid_kind);

  int grid_point_total    = 0;
  WorkFloatType ri = 0.0, rf = 10.0, safe_radius = 10;
  if (mpiContext.rank() == 0)
  {
    double tt = 0;
    hin.read(tt, "grid_rmin");
    ri = tt;
    hin.read(tt, "grid_rmax");
    rf = tt;
    hin.read(grid_point_total, "radial_node_total");
  }
  mpiContext.broadcastFromRoot(ri);
  mpiContext.broadcastFromRoot(rf);
  mpiContext.broadcastFromRoot(safe_radius);
  mpiContext.broadcastFromRoot(grid_point_total);

  if (grid_kind.empty())
    throw UniformAbortError("Grid type is not specified.");

  if (grid_kind == "log")
  {
    run_log() << "    Using log grid ri = " << ri << " rf = " << rf << " grid_point_total = " << grid_point_total << std::endl;
    grid_spec = std::make_unique<GeometricGrid<WorkFloatType>>();
  }
  else if (grid_kind == "linear")
  {
    run_log() << "    Using linear grid ri = " << ri << " rf = " << rf << " grid_point_total = " << grid_point_total << std::endl;
    grid_spec = std::make_unique<UniformGrid<WorkFloatType>>();
  }

  grid_spec->set(ri, rf, grid_point_total);

  m_cutoff_radius = 0;

  return true;
}

template<typename COT>
bool RadialSplineBuilder<COT>::addRadialFunctor(xmlNodePtr cur,
                                                    const std::string& input_fn_kind,
                                                    const NlmsTuple& qnumbers)
{
  std::string fn_kind(input_fn_kind);
  CoreAttributeSet xml_option_set;
  xml_option_set.add(fn_kind, "type");
  xml_option_set.put(cur);
  m_qnums = qnumbers;
  if (fn_kind == "Gaussian" || fn_kind == "GTO")
    addPrimitive(cur);
  else if (fn_kind == "ExpRadial" || fn_kind == "STO")
    addSlaterFn(cur);
  else
    throw UniformAbortError("Purely numerical atomic orbitals are not supported any longer.");
  return true;
}

template<typename COT>
bool RadialSplineBuilder<COT>::addRadialFunctorH5(h5io_store& hin,
                                                      const std::string& basis_fn_kind,
                                                      const NlmsTuple& qnumbers)
{
  std::string fn_kind(basis_fn_kind);
  if (mpiContext.rank() == 0)
    hin.read(fn_kind, "type");
  mpiContext.broadcastFromRoot(fn_kind);

  m_qnums = qnumbers;
  if (fn_kind == "Gaussian" || fn_kind == "GTO")
    addGaussFnH5(hin);
  else if (fn_kind == "ExpRadial" || fn_kind == "STO")
    throw UniformAbortError(
        " RadType: Exponential. Any type other than Gaussian not implemented in H5 format. Please contact developers.");
  else
    throw UniformAbortError(
        " RadType: Numerical. Any type other than Gaussian not implemented in H5 format. Please contact developers.");
  return true;
}


template<typename COT>
void RadialSplineBuilder<COT>::addPrimitive(xmlNodePtr cur)
{
  int L          = m_qnums[1];
  using gauss_fn_type = SqExpContraction<CORE_PRECISION_FULL>;
  auto gaussian_terms      = std::make_unique<gauss_fn_type>(L, NormApplied);
  gaussian_terms->loadBasisGroup(cur);
  WorkFloatType r0 = find_tail_radius(*gaussian_terms, 100.);
  m_cutoff_radius = std::max(m_cutoff_radius, r0);
  radConverters.push_back(std::make_unique<AnalyticSplineConverter<WorkFloatType, gauss_fn_type>>(std::move(gaussian_terms)));
  m_atomic_basis.RadialIdMap.push_back(m_qnums);
}


template<typename COT>
void RadialSplineBuilder<COT>::addGaussFnH5(h5io_store& hin)
{
  int L          = m_qnums[1];
  using gauss_fn_type = SqExpContraction<CORE_PRECISION_FULL>;
  auto gaussian_terms      = std::make_unique<gauss_fn_type>(L, NormApplied);
  gaussian_terms->loadBasisGroupH5(hin, mpiContext);
  WorkFloatType r0 = find_tail_radius(*gaussian_terms, 100.);
  m_cutoff_radius = 6 * std::max(m_cutoff_radius, r0);
  radConverters.push_back(std::make_unique<AnalyticSplineConverter<WorkFloatType, gauss_fn_type>>(std::move(gaussian_terms)));
  m_atomic_basis.RadialIdMap.push_back(m_qnums);
}


template<typename COT>
void RadialSplineBuilder<COT>::closeOutBlock()
{
  std::unique_ptr<Grid1DBase<CORE_PRECISION_FULL>> fine_grid;
  fine_grid = std::make_unique<GeometricGrid<CORE_PRECISION_FULL>>();
  fine_grid->set(1.e-6, m_cutoff_radius, 1001);

  auto& multiset  = m_atomic_basis.RadialSplineSet;
  const int orbitals_in_set = radConverters.size();
  multiset.initialize(*fine_grid, orbitals_in_set);

  for (int ib = 0; ib < orbitals_in_set; ++ib)
    radConverters[ib]->transformCoords(*fine_grid, multiset, ib, 5);

  multiset.closeOutBlock();

  run_log() << "  Setting cutoff radius " << m_cutoff_radius << std::endl << std::endl;
  m_atomic_basis.setRadialLimit(static_cast<WorkFloatType>(m_cutoff_radius));
}

template<typename COT>
void RadialSplineBuilder<COT>::addSlaterFn(xmlNodePtr cur)
{
  using slater_fn_type = ExpLinearCombo<CORE_PRECISION_FULL>;
  auto gaussian_terms      = std::make_unique<slater_fn_type>(m_qnums[1], NormApplied);

  gaussian_terms->loadBasisGroup(cur);

  m_cutoff_radius = std::max(m_cutoff_radius, static_cast<WorkFloatType>(100));
  radConverters.push_back(std::make_unique<AnalyticSplineConverter<WorkFloatType, slater_fn_type>>(std::move(gaussian_terms)));
  m_atomic_basis.RadialIdMap.push_back(m_qnums);
}


template<typename COT>
template<typename Fin, typename T>
T RadialSplineBuilder<COT>::find_tail_radius(Fin& in, T outermost_radius)
{
  LogSpacingParams<CORE_PRECISION_FULL> built_grid;
  const CORE_PRECISION_FULL eps = 1e-6;
  bool tail_significant                 = true;
  built_grid.set(eps, outermost_radius, RadialSplineBuilder<COT>::grid_npts_);
  int i = grid_npts_ - 1;
  T r   = outermost_radius;
  while (tail_significant && i > 0)
  {
    r         = built_grid(i--);
    T x       = in.f(r);
    tail_significant = (std::abs(x) < eps);
  }
  return static_cast<CORE_PRECISION_FULL>(r);
}

}
#endif
