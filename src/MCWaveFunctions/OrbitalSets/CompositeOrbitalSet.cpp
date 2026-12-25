

#include "CompositeOrbitalSet.h"
#include "MiscTools/IterHelpers.h"
#include <algorithm>
#include "CoreData/AttributeCollection.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilderFactory.h"

namespace simlib
{
namespace DenseMatOps
{
template<typename SRC_MAT, typename DST_MAT>
inline void place_columns(const SRC_MAT& tiny_threshold, DST_MAT& big, int col_offset)
{
  const int c = tiny_threshold.cols();
  for (int i = 0; i < tiny_threshold.rows(); ++i)
    std::copy(tiny_threshold[i], tiny_threshold[i] + c, big[i] + col_offset);
}
}

template<typename T>
static auto sumOrbitalSizes(const std::vector<std::unique_ptr<OrbitalSetT<T>>>& wf_dependent_operators)
{
  size_t per_rank_sizes = 0;
  for (const std::unique_ptr<OrbitalSetT<T>>& spo : wf_dependent_operators)
    per_rank_sizes += spo->size();
  return per_rank_sizes;
}

template<typename T>
static auto duplicateComponents(const std::vector<std::unique_ptr<OrbitalSetT<T>>>& wf_dependent_operators)
{
  std::vector<std::unique_ptr<OrbitalSetT<T>>> spos;
  spos.reserve(wf_dependent_operators.size());
  for (const std::unique_ptr<OrbitalSetT<T>>& spo : wf_dependent_operators)
    spos.emplace_back(spo->makeReplica());
  return spos;
}

template<typename T>
CompositeOrbitalSet<T>::CompositeOrbitalSet(const std::string& buffer_label, std::vector<std::unique_ptr<ORBITALSet>>&& spos)
    : ORBITALSet(buffer_label, sumOrbitalSizes(spos)), wf_dependent_operators(std::move(spos))
{
  component_starts.push_back(0);
  size_t count = 0;
  for (const std::unique_ptr<OrbitalSetT<T>>& axis_coord : wf_dependent_operators)
  {
    const int orbitals_in_set = axis_coord->size();
    component_value_buf.emplace_back(orbitals_in_set);
    component_grad_buf.emplace_back(orbitals_in_set);
    component_laplace_buf.emplace_back(orbitals_in_set);
    component_spin_buf.emplace_back(orbitals_in_set);
    component_starts.push_back(count += orbitals_in_set);
  }
}

template<typename T>
CompositeOrbitalSet<T>::CompositeOrbitalSet(const CompositeOrbitalSet& other)
    : ORBITALSet(other),
      wf_dependent_operators(duplicateComponents(other.wf_dependent_operators)),
      component_value_buf(other.component_value_buf),
      component_grad_buf(other.component_grad_buf),
      component_laplace_buf(other.component_laplace_buf),
      component_spin_buf(other.component_spin_buf),
      component_starts(other.component_starts)
{}

template<typename T>
CompositeOrbitalSet<T>::~CompositeOrbitalSet() = default;

template<typename T>
std::unique_ptr<OrbitalSetT<T>> CompositeOrbitalSet<T>::makeReplica() const
{ return std::make_unique<CompositeOrbitalSet>(*this); }

std::unique_ptr<ORBITALSet> CompositeOrbitalSetBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  std::vector<std::string> component_names;
  loadArrayContent(component_names, cur);
  if (component_names.empty())
  {
    return nullptr;
  }

  std::vector<std::unique_ptr<ORBITALSet>> spos;
  spos.reserve(component_names.size());
  for (int i = 0; i < component_names.size(); ++i)
  {
    const ORBITALSet* spo = orbitalset_builder_factory_.getOrbitalSetByName(component_names[i]);
    if (spo)
      spos.emplace_back(spo->makeReplica());
  }
  return spos.size() ? std::make_unique<CompositeOrbitalSet<ValueType>>(readAttrString(cur, "name"), std::move(spos))
                     : nullptr;
}

std::unique_ptr<ORBITALSet> CompositeOrbitalSetBuilder::createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& input)
{ return createOrbitalSetFromXML(cur); }

template<typename T>
void CompositeOrbitalSet<T>::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  int n = 0;
  for (int c = 0; c < wf_dependent_operators.size(); ++c)
  {
    ORBITALSet& axis_coord   = *wf_dependent_operators[c];
    OrbitalValues& values = component_value_buf[c];
    axis_coord.evaluateValuesOnly(P, iat, values);
    for (int i = 0; i < values.size(); ++i)
      psi[n + i] = values[i];
    n += axis_coord.size();
  }
}

template<typename T>
void CompositeOrbitalSet<T>::evaluateVdl(const ParticleSystem& P,
                                     int iat,
                                     OrbitalValues& psi,
                                     OrbitalGradients& grad_psi,
                                     OrbitalValues& laplacian_psi)
{
  int n = 0;
  for (int c = 0; c < wf_dependent_operators.size(); ++c)
  {
    ORBITALSet& axis_coord       = *wf_dependent_operators[c];
    OrbitalValues& values     = component_value_buf[c];
    OrbitalGradients& comp_grad   = component_grad_buf[c];
    OrbitalValues& comp_laplacian = component_laplace_buf[c];
    axis_coord.evaluateVdl(P, iat, values, comp_grad, comp_laplacian);
    std::copy(values.begin(), values.end(), psi.begin() + n);
    std::copy(comp_grad.begin(), comp_grad.end(), grad_psi.begin() + n);
    std::copy(comp_laplacian.begin(), comp_laplacian.end(), laplacian_psi.begin() + n);
    n += axis_coord.size();
  }
}

template<typename T>
void CompositeOrbitalSet<T>::evaluateVDL_spin(const ParticleSystem& P,
                                          int iat,
                                          OrbitalValues& psi,
                                          OrbitalGradients& grad_psi,
                                          OrbitalValues& laplacian_psi,
                                          OrbitalValues& spin_grad_psi)
{
  int n = 0;
  for (int c = 0; c < wf_dependent_operators.size(); ++c)
  {
    ORBITALSet& axis_coord           = *wf_dependent_operators[c];
    OrbitalValues& values         = component_value_buf[c];
    OrbitalGradients& comp_grad       = component_grad_buf[c];
    OrbitalValues& comp_laplacian     = component_laplace_buf[c];
    OrbitalValues& comp_spin = component_spin_buf[c];
    axis_coord.evaluateVDL_spin(P, iat, values, comp_grad, comp_laplacian, comp_spin);
    std::copy(values.begin(), values.end(), psi.begin() + n);
    std::copy(comp_grad.begin(), comp_grad.end(), grad_psi.begin() + n);
    std::copy(comp_laplacian.begin(), comp_laplacian.end(), laplacian_psi.begin() + n);
    std::copy(comp_spin.begin(), comp_spin.end(), spin_grad_psi.begin() + n);
    n += axis_coord.size();
  }
}

template<typename T>
void CompositeOrbitalSet<T>::evaluate_by_particle(const ParticleSystem& P,
                                              int first,
                                              int last,
                                              OrbitalValueTable& log_slater_value,
                                              OrbitalGradTable& grad_logdet,
                                              OrbitalValueTable& laplacian_logdet)
{
  const int nat = last - first;
  for (int c = 0; c < wf_dependent_operators.size(); ++c)
  {
    int orbital_total = wf_dependent_operators[c]->size();
    OrbitalValueTable v(nat, orbital_total);
    OrbitalGradTable g(nat, orbital_total);
    OrbitalValueTable l(nat, orbital_total);
    wf_dependent_operators[c]->evaluate_by_particle(P, first, last, v, g, l);
    int n = component_starts[c];
    DenseMatOps::place_columns(v, log_slater_value, n);
    DenseMatOps::place_columns(g, grad_logdet, n);
    DenseMatOps::place_columns(l, laplacian_logdet, n);
  }
}

template<typename T>
void CompositeOrbitalSet<T>::evaluate_by_particle(const ParticleSystem& P,
                                              int first,
                                              int last,
                                              OrbitalValueTable& log_slater_value,
                                              OrbitalGradTable& grad_logdet,
                                              SecondDerivMatrix& hess_logdet)
{
  const int nat = last - first;
  for (int c = 0; c < wf_dependent_operators.size(); ++c)
  {
    int orbital_total = wf_dependent_operators[c]->size();
    OrbitalValueTable v(nat, orbital_total);
    OrbitalGradTable g(nat, orbital_total);
    SecondDerivMatrix h(nat, orbital_total);
    wf_dependent_operators[c]->evaluate_by_particle(P, first, last, v, g, h);
    int n = component_starts[c];
    DenseMatOps::place_columns(v, log_slater_value, n);
    DenseMatOps::place_columns(g, grad_logdet, n);
    DenseMatOps::place_columns(h, hess_logdet, n);
  }
}

template<typename T>
void CompositeOrbitalSet<T>::evaluate_by_particle(const ParticleSystem& P,
                                              int first,
                                              int last,
                                              OrbitalValueTable& log_slater_value,
                                              OrbitalGradTable& grad_logdet,
                                              SecondDerivMatrix& hess_logdet,
                                              TripleDerivMatrix& third_logdet)
{ abort_unimplemented("evaluate_by_particle(P,first,last,log_slater_value,grad_logdet,second_deriv_logdet,third_deriv_logdet)"); }

template<typename T>
void CompositeOrbitalSet<T>::print_report()
{
  run_log() << "CompositeOrbitalSet" << std::endl;
  run_log() << "  ncomponents = " << wf_dependent_operators.size() << std::endl;
  run_log() << "  wf_dependent_operators" << std::endl;
  for (int i = 0; i < wf_dependent_operators.size(); ++i)
  {
    run_log() << "    " << i << std::endl;
    wf_dependent_operators[i]->summary_report("      ");
  }
}

template class CompositeOrbitalSet<double>;
template class CompositeOrbitalSet<std::complex<double>>;
template class CompositeOrbitalSet<float>;
template class CompositeOrbitalSet<std::complex<float>>;

}
