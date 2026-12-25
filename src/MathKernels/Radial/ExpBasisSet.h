

#ifndef SIMLIB_EXP_BASIS_SET_H
#define SIMLIB_EXP_BASIS_SET_H
#include "MathKernels/Radial/ExpOrbital.h"
#include "CoreData/AttributeCollection.h"
#include "hdf/h5io_store.h"

namespace simlib
{
template<class T>
struct ExpLinearCombo
{
  static_assert(std::is_floating_point<T>::value, "T must be a float point type");
  using component_type   = T;
  using ExpComponent_t = PowerExpOrbital<T>;

  int L;
  bool NormApplied;

  std::string radialNodeTag;
  std::string exponentAttr;
  std::string contractionAttr;
  std::vector<xmlNodePtr> InputNodes;
  std::vector<ExpComponent_t> term_list;
  component_type Y, dY, d2Y, d3Y;

  explicit ExpLinearCombo(int l                 = 0,
                       bool apply_norm       = true,
                       const char* radial_node_tag = "radial_table",
                       const char* exponent_attr  = "exponent",
                       const char* contraction_attr    = "radial_weight");

  inline component_type tally_walker_energies(component_type r, component_type inv_radius)
  {
    Y   = 0.0;
    dY  = 0.0;
    d2Y = 0.0;
    typename std::vector<ExpComponent_t>::iterator it(term_list.begin()), term_stop_iter(term_list.end());
    while (it != term_stop_iter)
    {
      Y += (*it).tally_walker_energies(r, inv_radius);
      ++it;
    }
    return Y;
  }

  inline void computeValueDerivs(component_type r, component_type inv_radius)
  {
    Y   = 0.0;
    dY  = 0.0;
    d2Y = 0.0;
    component_type du, d2u;
    typename std::vector<ExpComponent_t>::iterator it(term_list.begin()), term_stop_iter(term_list.end());
    while (it != term_stop_iter)
    {
      Y += (*it).tally_walker_energies(r, inv_radius, du, d2u);
      dY += du;
      d2Y += d2u;
      ++it;
    }
  }

  inline void computeUpToThirdDeriv(component_type r, component_type inv_radius)
  {
    Y   = 0.0;
    dY  = 0.0;
    d2Y = 0.0;
    d3Y = 0.0;
    component_type du, d2u, d3u;
    typename std::vector<ExpComponent_t>::iterator it(term_list.begin()), term_stop_iter(term_list.end());
    while (it != term_stop_iter)
    {
      Y += (*it).tally_walker_energies(r, inv_radius, du, d2u, d3u);
      dY += du;
      d2Y += d2u;
      d3Y += d3u;
      ++it;
    }
  }

  inline component_type f(component_type r)
  {
    component_type res = 0;
    typename std::vector<ExpComponent_t>::iterator it(term_list.begin());
    typename std::vector<ExpComponent_t>::iterator term_stop_iter(term_list.end());
    while (it != term_stop_iter)
    {
      res += (*it).f(r);
      ++it;
    }
    return res;
  }

  inline component_type df(component_type r)
  {
    component_type res = 0;
    typename std::vector<ExpComponent_t>::iterator it(term_list.begin());
    typename std::vector<ExpComponent_t>::iterator term_stop_iter(term_list.end());
    while (it != term_stop_iter)
    {
      res += (*it).df(r);
      ++it;
    }
    return res;
  }

  bool loadBasisGroup(xmlNodePtr cur);
  bool loadBasisGroupH5(h5io_store& hin, MpiContext& mpiContext)
  {
    RUN_ABORT(" Error: Exponential Orbitals with HDF5 not implemented. Please contact developers. Aborting.\n");
    return true;
  }
};

template<class T>
ExpLinearCombo<T>::ExpLinearCombo(int l, bool apply_norm, const char* radial_node_tag, const char* exponent_attr, const char* contraction_attr)
    : L(l), NormApplied(apply_norm), radialNodeTag(radial_node_tag), exponentAttr(exponent_attr), contractionAttr(contraction_attr)
{}

template<class T>
bool ExpLinearCombo<T>::loadBasisGroup(xmlNodePtr cur)
{
  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "radial_table" || cname == "Rnl")
    {
      component_type slater_decay_rate(1.0), c(1.0);
      int qN = 1;
      CoreAttributeSet radialAttrs;
      radialAttrs.add(slater_decay_rate, exponentAttr);
      radialAttrs.add(slater_decay_rate, "alpha");
      radialAttrs.add(c, contractionAttr);
      radialAttrs.add(slater_decay_rate, "c");
      radialAttrs.add(qN, "node");
      radialAttrs.add(qN, "n");
      radialAttrs.put(cur);
      if (NormApplied)
      {
        term_list.push_back(ExpComponent_t(qN - 1, slater_decay_rate, c));
        simlib::run_log() << " Exponential Component (n,slater_decay_rate,c)= " << qN - 1 << " " << slater_decay_rate << " " << c << std::endl;
      }
      else
      {
        ExpNormalizer<T> normalizer(qN);
        c *= normalizer(qN - 1, slater_decay_rate);
        term_list.push_back(ExpComponent_t(qN - L - 1, slater_decay_rate, c));
        simlib::run_log() << " Exponential Component (n,slater_decay_rate,c)= " << qN << " " << slater_decay_rate << " " << c << std::endl;
      }
    }
    cur = cur->next;
  }
  return true;
}

}
#endif
