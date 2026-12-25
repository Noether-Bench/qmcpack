

#ifndef SIMLIB_SQEXP_POWER_RADIAL_H
#define SIMLIB_SQEXP_POWER_RADIAL_H

#include "CoreData/CoreElementBase.h"
#include "CoreData/AttributeCollection.h"
#include <cmath>
#include <vector>

namespace simlib
{
template<class T>
struct SqExpPowerRadial
{
  using value_type = T;
  using component_type  = T;
  component_type Y, dY, d2Y;

  struct SqExpPrimitive
  {
    component_type Spread;
    component_type Amplitude;
    int RadialExponent;

    component_type NegSpread;
    component_type AmpDeriv1;
    component_type AmpDeriv2;
    component_type PowerAmp;

    inline SqExpPrimitive(component_type sig = 1.0, component_type c = 1.0, int p = 0) : Spread(sig), Amplitude(c), RadialExponent(p)
    {
      reset();
    }

    inline void resetPrimitive(component_type sig, component_type c, int p)
    {
      Spread = sig;
      Amplitude = c;
      RadialExponent = p;
      reset();
    }

    inline void reset()
    {
      NegSpread = -Spread;
      AmpDeriv1     = -2.0 * Spread * Amplitude;
      AmpDeriv2    = 4.0 * Spread * Spread * Amplitude;
      PowerAmp     = static_cast<T>(RadialExponent) * Amplitude;
    }

    inline void setgridpoint(component_type r) {}

    inline component_type f(component_type r, component_type rr)
    {
      if (RadialExponent == 0)
        return Amplitude * std::exp(NegSpread * rr);
      else if (RadialExponent == 1)
        return r * Amplitude * std::exp(NegSpread * rr);
      else
        return std::pow(r, RadialExponent) * Amplitude * std::exp(NegSpread * rr);
    }

    inline component_type df(component_type r, component_type rr)
    {
      if (RadialExponent == 0)
        return AmpDeriv1 * r * std::exp(NegSpread * rr);
      else if (RadialExponent == 1)
        return (Amplitude + AmpDeriv1 * r) * std::exp(NegSpread * rr);
      else
      {
        return std::pow(r, RadialExponent - 1) * (PowerAmp + AmpDeriv1 * rr) * std::exp(NegSpread * rr);
      }
    }

    inline component_type tally_walker_energies(component_type r, component_type rr, component_type& du, component_type& d2u)
    {
      T v = std::exp(NegSpread * rr);
      if (RadialExponent == 0)
      {
        du += AmpDeriv1 * r * v;
        d2u += (AmpDeriv1 + AmpDeriv2 * rr) * v;
        return Amplitude * v;
      }
      else
      {
        return std::pow(r, RadialExponent) * Amplitude * v;
      }
    }
  };

  int startPower;
  std::string radialNodeTag;
  std::string exponentAttr;
  std::string contractionAttr;
  std::string powerAttr;
  std::vector<xmlNodePtr> InputNodes;
  std::vector<SqExpPrimitive> gaussian_terms;

  explicit SqExpPowerRadial(const char* radial_node_tag = "radial_table",
                           const char* exponent_attr  = "exponent",
                           const char* contraction_attr    = "radial_weight",
                           const char* power_attr    = "radial_exponent")
      : startPower(0), radialNodeTag(radial_node_tag), exponentAttr(exponent_attr), contractionAttr(contraction_attr), powerAttr(power_attr)
  {}

  ~SqExpPowerRadial() = default;

  void reset();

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

  inline component_type tally_walker_energies(component_type r, component_type inv_radius)
  {
    Y            = 0.0;
    component_type rr = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin()), term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      Y += (*it).f(r, rr);
      ++it;
    }
    return Y;
  }

  inline int size() const { return gaussian_terms.size(); }

  inline component_type f(component_type r)
  {
    component_type res = 0;
    component_type r2  = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin());
    typename std::vector<SqExpPrimitive>::iterator term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      res += (*it).f(r, r2);
      ++it;
    }
    return res;
  }

  inline component_type df(component_type r)
  {
    component_type res = 0;
    component_type r2  = r * r;
    typename std::vector<SqExpPrimitive>::iterator it(gaussian_terms.begin());
    typename std::vector<SqExpPrimitive>::iterator term_stop_iter(gaussian_terms.end());
    while (it != term_stop_iter)
    {
      res += (*it).df(r, r2);
      ++it;
    }
    return res;
  }

  bool put(xmlNodePtr cur);

  bool loadBasisGroup(xmlNodePtr cur, int powerShift = 0);
};

template<class T>
void SqExpPowerRadial<T>::reset()
{
  if (InputNodes.empty())
  {
    for (int i = 0; i < gaussian_terms.size(); i++)
      gaussian_terms[i].reset();
  }
  else
  {
    int n = gaussian_terms.size();
    while (n < InputNodes.size())
    {
      gaussian_terms.push_back(SqExpPrimitive());
      n++;
    }
    for (int i = 0; i < InputNodes.size(); i++)
    {
      T alpha(1.0), c(1.0);
      int np(0);
      CoreAttributeSet radialAttrs;
      radialAttrs.add(alpha, exponentAttr);
      radialAttrs.add(c, contractionAttr);
      radialAttrs.add(np, powerAttr);
      radialAttrs.put(InputNodes[i]);
      gaussian_terms[i].resetPrimitive(alpha, c, np + startPower);
    }
  }
}

template<class T>
bool SqExpPowerRadial<T>::put(xmlNodePtr cur)
{
  InputNodes.push_back(cur);
  return true;
}

template<class T>
bool SqExpPowerRadial<T>::loadBasisGroup(xmlNodePtr cur, int powerShift)
{
  const std::string t(readAttrString(cur, "startPower"));
  if (!t.empty())
    startPower = std::stoi(t);
  startPower += powerShift;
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

}
#endif
