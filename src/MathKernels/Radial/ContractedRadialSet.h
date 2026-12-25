

#ifndef SIMLIB_CONTRACTED_RADIAL_SET_H
#define SIMLIB_CONTRACTED_RADIAL_SET_H
#include "hdf/h5io_store.h"
#include "CoreData/AttributeCollection.h"
#include <cmath>
#include "Transport/CollectiveOps.h"
namespace simlib
{
template<class T>
struct SqExpContraction
{
  static_assert(std::is_floating_point<T>::value, "T must be a float point type");
  using component_type = T;
  component_type Y, dY, d2Y, d3Y;

  struct SqExpPrimitive
  {
    component_type Spread;
    component_type Amplitude;

    component_type NegSpread;
    component_type AmpDeriv1;
    component_type AmpDeriv2;
    component_type AmpDeriv3a;
    component_type AmpDeriv3b;
    SqExpPrimitive() : Spread(1.0), Amplitude(1.0) {}

    inline SqExpPrimitive(component_type sig, component_type c) { reset(sig, c); }

    inline void reset(component_type sig, component_type c)
    {
      Spread      = sig;
      NegSpread = -sig;
      Amplitude      = c;
      AmpDeriv1     = -2.0 * Spread * Amplitude;
      AmpDeriv2    = 4.0 * Spread * Spread * Amplitude;
      AmpDeriv3a  = 12.0 * Spread * Spread * Amplitude;
      AmpDeriv3b  = -8.0 * Spread * Spread * Spread * Amplitude;
    }

    inline void reset()
    {
      NegSpread = -Spread;
      AmpDeriv1     = -2.0 * Spread * Amplitude;
      AmpDeriv2    = 4.0 * Spread * Spread * Amplitude;
      AmpDeriv3a  = 12.0 * Spread * Spread * Amplitude;
      AmpDeriv3b  = -8.0 * Spread * Spread * Spread * Amplitude;
    }

    inline void setgridpoint(component_type r) {}

    inline component_type f(component_type rr) const { return Amplitude * std::exp(NegSpread * rr); }
    inline component_type df(component_type r, component_type rr) const { return AmpDeriv1 * r * std::exp(NegSpread * rr); }
    inline component_type tally_walker_energies(component_type r, component_type rr, component_type& du, component_type& d2u)
    {
      component_type v = std::exp(NegSpread * rr);
      du += AmpDeriv1 * r * v;
      d2u += (AmpDeriv1 + AmpDeriv2 * rr) * v;
      return Amplitude * v;
    }
    inline component_type tally_walker_energies(component_type r, component_type rr, component_type& du, component_type& d2u, component_type& d3u)
    {
      component_type v = std::exp(NegSpread * rr);
      du += AmpDeriv1 * r * v;
      d2u += (AmpDeriv1 + AmpDeriv2 * rr) * v;
      d3u += (AmpDeriv3a * r + AmpDeriv3b * r * rr) * v;
      return Amplitude * v;
    }
  };

  bool NormApplied;
  component_type L;
  component_type AngularNorm;
  component_type AlphaNormExp;
  std::string radialNodeTag;
  std::string exponentAttr;
  std::string contractionAttr;
  std::vector<SqExpPrimitive> gaussian_terms;

  explicit SqExpContraction(int l                 = 0,
                         bool apply_norm       = false,
                         const char* radial_node_tag = "radial_table",
                         const char* exponent_attr  = "exponent",
                         const char* contraction_attr    = "radial_weight");

  void reset();

  inline component_type tally_walker_energies(component_type r, component_type inv_radius)
  {
    Y            = 0.0;
    component_type rr = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin()), term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      Y += (*it).f(rr);
      ++it;
    }
    return Y;
  }

  inline void computeValueDerivs(component_type r, component_type inv_radius)
  {
    Y            = 0.0;
    dY           = 0.0;
    d2Y          = 0.0;
    component_type rr = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin()), term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      Y += (*it).tally_walker_energies(r, rr, dY, d2Y);
      ++it;
    }
  }

  inline void computeUpToThirdDeriv(component_type r, component_type inv_radius)
  {
    Y   = 0.0;
    dY  = 0.0;
    d2Y = 0.0, d3Y = 0.0;
    component_type rr = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin()), term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      Y += (*it).tally_walker_energies(r, rr, dY, d2Y, d3Y);
      ++it;
    }
  }

  inline int size() const { return gaussian_terms.size(); }

  inline component_type f(component_type r)
  {
    component_type res = 0;
    component_type r2  = r * r;
    typename std::vector<SqExpPrimitive>::const_iterator it(gaussian_terms.begin());
    typename std::vector<SqExpPrimitive>::const_iterator term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      res += (*it).f(r2);
      ++it;
    }
    return res;
  }

  inline component_type df(component_type r)
  {
    component_type res = 0;
    component_type r2  = r * r;
    typename std::vector<SqExpPrimitive>::const_iterator it(gaussian_terms.begin());
    typename std::vector<SqExpPrimitive>::const_iterator term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      res += (*it).df(r, r2);
      ++it;
    }
    return res;
  }



  bool put(xmlNodePtr cur);

  void addPrimitive(component_type c, component_type alpha);

  bool loadBasisGroup(xmlNodePtr cur);
  bool loadBasisGroupH5(h5io_store& hin, MpiContext& mpiContext);

  int DoubleFactorial(int num) { return (num < 2) ? 1 : num * DoubleFactorial(num - 2); }
};

template<class T>
SqExpContraction<T>::SqExpContraction(int l, bool apply_norm, const char* radial_node_tag, const char* exponent_attr, const char* contraction_attr)
    : NormApplied(apply_norm), radialNodeTag(radial_node_tag), exponentAttr(exponent_attr), contractionAttr(contraction_attr)
{
  L = static_cast<component_type>(l);
  const component_type pi = 4.0 * std::atan(1.0);
  AngularNorm =
      std::pow(2, L + 1) * std::sqrt(2.0 / static_cast<component_type>(DoubleFactorial(2 * l + 1))) * std::pow(2.0 / pi, 0.25);
  AlphaNormExp = 0.5 * (L + 1.0) + 0.25;
}

template<class T>
void SqExpContraction<T>::addPrimitive(component_type c, component_type alpha)
{
  if (!NormApplied)
  {
    c *= AngularNorm * std::pow(alpha, AlphaNormExp);
  }

  gaussian_terms.push_back(SqExpPrimitive(alpha, c));
}

template<class T>
void SqExpContraction<T>::reset()
{
  for (int i = 0; i < gaussian_terms.size(); i++)
    gaussian_terms[i].reset();
}

template<class T>
bool SqExpContraction<T>::put(xmlNodePtr cur)
{
  component_type alpha(1.0), c(1.0);
  CoreAttributeSet radialAttrs;
  radialAttrs.add(alpha, exponentAttr);
  radialAttrs.add(c, contractionAttr);
  radialAttrs.put(cur);
  addPrimitive(c, alpha);
  return true;
}

template<class T>
bool SqExpContraction<T>::loadBasisGroup(xmlNodePtr cur)
{
  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "radial_table")
    {
      put(cur);
    }
    cur = cur->next;
  }
  reset();
  return true;
}

template<class T>
bool SqExpContraction<T>::loadBasisGroupH5(h5io_store& hin, MpiContext& mpiContext)
{
  int NbRadialFunctions(0);
  if (mpiContext.rank() == 0)
  {
    hin.read(NbRadialFunctions, "NbRadialFunctions");
    hin.push("radial_functions");
  }
  mpiContext.broadcastFromRoot(NbRadialFunctions);

  for (int i = 0; i < NbRadialFunctions; i++)
  {
    component_type alpha(1.0), c(1.0);
    std::stringstream label_stream;
    std::string radial_data_prefix = "RadialEntry", radial_data_key;
    label_stream << radial_data_prefix << i;
    radial_data_key = label_stream.str();

    if (mpiContext.rank() == 0)
    {
      hin.push(radial_data_key.c_str());
      hin.read(alpha, "exponent");
      hin.read(c, "radial_weight");
    }

    mpiContext.broadcastFromRoot(alpha);
    mpiContext.broadcastFromRoot(c);

    if (!NormApplied)
      c *= AngularNorm * std::pow(alpha, AlphaNormExp);

    gaussian_terms.push_back(SqExpPrimitive(alpha, c));
    if (mpiContext.rank() == 0)
      hin.pop();
  }
  reset();
  if (mpiContext.rank() == 0)
    hin.pop();

  return true;
}
}
#endif
