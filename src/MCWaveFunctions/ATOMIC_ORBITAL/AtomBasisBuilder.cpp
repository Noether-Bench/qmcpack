

#include "AtomBasisBuilder.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include "RadialSplineBuilder.h"
#include "CenterOrbitalSet.h"
#include "QuinticSplineBatch.h"
#include "RadialFunctorBatch.h"
#include "MathKernels/Angular/CartesianHarmonics.h"
#include "MathKernels/Angular/SphHarmTensor.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
template<typename COT>
AtomBasisBuilder<COT>::AtomBasisBuilder(const std::string& elemName, MpiContext& comm)
    : MpiContextHolder(comm),
      addMSign(false),
      ylmlayout(GAUSSIAN_LAYOUT),
      YlmScheme("gaussian"),
      sph("default"),
      basisKind("Numerical"),
      chemicalSymbol(elemName),
      NormApplied("yes")
{
  qnumber_ids["l"] = q_l;
  qnumber_ids["m"] = q_m;
}


template<typename COT>
std::unique_ptr<COT> AtomBasisBuilder<COT>::makeAtomSet(xmlNodePtr cur)
{
  ScopeTracer PRE("AtomicBasisBuilder", "makeAtomSet(xmlNodePtr)");
  run_log() << "  AO BasisSet for " << chemicalSymbol << "\n";

  if (ylmlayout != CARTESIAN_LAYOUT)
  {
    if (addMSign)
      run_log() << "   Spherical Harmonics contain (-1)^m factor" << std::endl;
    else
      run_log() << "   Spherical Harmonics  DO NOT contain (-1)^m factor" << std::endl;
  }

  switch (ylmlayout)
  {
  case (GAUSSIAN_LAYOUT):
    run_log() << "   Angular momentum m expanded according to Gaussian" << std::endl;
    break;
  case (NATURAL_LAYOUT):
    run_log() << "   Angular momentum m expanded as -l, ... ,l" << std::endl;
    break;
  case (MOD_NATURAL_LAYOUT):
    run_log() << "   Angular momentum m expanded as -l, ... ,l, with the exception of L=1 (1,-1,0)" << std::endl;
    break;
  case (CARTESIAN_LAYOUT):
    run_log() << "   Angular momentum expanded in cartesian functions x^lx y^ly z^lz according to Gamess" << std::endl;
    break;
  case (DIRAC_CARTESIAN_LAYOUT):
    run_log() << "   Angular momentum expanded in cartesian functions in DIRAC ordering" << std::endl;
    break;
  default:
    run_log() << "   Angular momentum m is explicitly given." << std::endl;
  }

  NlmsTuple qnumbers;
  std::string rnl;
  int MaxAngular(0);
  int num(0);
  std::vector<xmlNodePtr> radialNodes;
  xmlNodePtr inner_node = cur->xmlChildrenNode;
  xmlNodePtr gptr = 0;
  while (inner_node != NULL)
  {
    std::string child_name((const char*)(inner_node->name));
    if (child_name == "shellGroup")
    {
      radialNodes.push_back(inner_node);
      const int l = std::stoi(readAttrString(inner_node, "l"));
      MaxAngular        = std::max(MaxAngular, l);
      if (ylmlayout == CARTESIAN_LAYOUT || ylmlayout == DIRAC_CARTESIAN_LAYOUT)
        num += (l + 1) * (l + 2) / 2;
      else if (ylmlayout)
        num += 2 * l + 1;
      else
        num++;
    }
    else if (child_name == "bin_counts")
    {
      gptr = inner_node;
    }
    inner_node = inner_node->next;
  }

  auto aos = std::make_unique<COT>(MaxAngular, addMSign);
  aos->LM.resize(num);
  aos->NL.resize(num);

  RadialSplineBuilder<COT> radialBuilder(mpiContext, *aos);
  radialBuilder.NormApplied = (NormApplied == "yes");
  radialBuilder.attachGrid(gptr, basisKind);
  std::vector<xmlNodePtr>::iterator it(radialNodes.begin());
  std::vector<xmlNodePtr>::iterator term_stop_iter(radialNodes.end());
  std::vector<int> all_radial_ids;
  while (it != term_stop_iter)
  {
    inner_node           = (*it);
    xmlAttrPtr att = inner_node->properties;
    while (att != NULL)
    {
      std::string attribute_name((const char*)(att->name));
      if (attribute_name == "rid" || attribute_name == "id")
      {
        rnl = (const char*)(att->children->content);
      }
      else
      {
        std::map<std::string, int>::iterator iit = qnumber_ids.find(attribute_name);
        if (iit != qnumber_ids.end())
        {
          qnumbers[(*iit).second] = atoi((const char*)(att->children->content));
        }
      }
      att = att->next;
    }
    run_log() << "   R(n,l,m,s) " << qnumbers[0] << " " << qnumbers[1] << " " << qnumbers[2] << " " << qnumbers[3] << std::endl;
    std::map<std::string, int>::iterator radial_key_it = RadialIdMap.find(rnl);
    if (radial_key_it == RadialIdMap.end())
    {
      int nl = aos->RadialIdMap.size();
      if (radialBuilder.addRadialFunctor(inner_node, basisKind, qnumbers))
        RadialIdMap[rnl] = nl;
      all_radial_ids.push_back(nl);
    }
    else
    {
      all_radial_ids.push_back((*radial_key_it).second);
    }
    ++it;
  }

  if (harmonicExpansion(aos.get(), all_radial_ids, ylmlayout) != num)
    throw UniformAbortError("harmonicExpansion doesn't match the number of basis.");
  radialBuilder.closeOutBlock();
  aos->closeOutBlock();
  run_log() << "   Maximum Angular Momentum  = " << aos->Ylm.max_l() << std::endl
            << "   Number of Radial radial_function_ptrs = " << aos->RadialIdMap.size() << std::endl
            << "   BreakupRef size                = " << aos->getBasisCount() << "\n\n";
  return aos;
}


template<typename COT>
std::unique_ptr<COT> AtomBasisBuilder<COT>::makeAtomSetH5(h5io_store& hin)
{
  ScopeTracer PRE("AtomBasisBuilder:", "makeAtomSetH5(std::string)");
  run_log() << "  AO BasisSet for " << chemicalSymbol << "\n";

  if (ylmlayout != CARTESIAN_LAYOUT)
  {
    if (addMSign)
      run_log() << "   Spherical Harmonics contain (-1)^m factor" << std::endl;
    else
      run_log() << "   Spherical Harmonics  DO NOT contain (-1)^m factor" << std::endl;
  }

  switch (ylmlayout)
  {
  case (GAUSSIAN_LAYOUT):
    run_log() << "   Angular momentum m expanded according to Gaussian" << std::endl;
    break;
  case (NATURAL_LAYOUT):
    run_log() << "   Angular momentum m expanded as -l, ... ,l" << std::endl;
    break;
  case (MOD_NATURAL_LAYOUT):
    run_log() << "   Angular momentum m expanded as -l, ... ,l, with the exception of L=1 (1,-1,0)" << std::endl;
    break;
  case (CARTESIAN_LAYOUT):
    run_log() << "   Angular momentum expanded in cartesian functions x^lx y^ly z^lz according to Gamess" << std::endl;
    break;
  case (DIRAC_CARTESIAN_LAYOUT):
    run_log() << "   Angular momentum expanded in cartesian functions in DIRAC ordering" << std::endl;
    break;
  default:
    run_log() << "   Angular momentum m is explicitly given." << std::endl;
  }

  NlmsTuple qnumbers;
  std::string rnl;
  int MaxAngular(0);
  int num(0);

  int groupcount(0);
  if (mpiContext.rank() == 0)
  {
    if (!hin.loadValue(groupcount, "NbShellGroups"))
      PRE.error("Could not read NbShellGroups in H5; Probably Corrupt H5 file", true);
  }
  mpiContext.broadcastFromRoot(groupcount);

  for (int i = 0; i < groupcount; i++)
  {
    std::string groupLabel = "shellGroup" + std::to_string(i);
    int l(0);
    if (mpiContext.rank() == 0)
    {
      hin.push(groupLabel);
      hin.read(l, "l");
      hin.pop();
    }
    mpiContext.broadcastFromRoot(l);

    MaxAngular = std::max(MaxAngular, l);
    if (ylmlayout == CARTESIAN_LAYOUT || ylmlayout == DIRAC_CARTESIAN_LAYOUT)
      num += (l + 1) * (l + 2) / 2;
    else if (ylmlayout)
      num += 2 * l + 1;
    else
      num++;
  }

  auto aos = std::make_unique<COT>(MaxAngular, addMSign);
  aos->LM.resize(num);
  aos->NL.resize(num);

  RadialSplineBuilder<COT> radialBuilder(mpiContext, *aos);
  radialBuilder.NormApplied = (NormApplied == "yes");
  radialBuilder.attachGridH5(hin);
  std::vector<int> all_radial_ids;
  for (int i = 0; i < groupcount; i++)
  {
    std::string groupLabel = "shellGroup" + std::to_string(i);
    if (mpiContext.rank() == 0)
    {
      hin.push(groupLabel);
      hin.read(rnl, "rid");
      hin.read(qnumbers[0], "n");
      hin.read(qnumbers[1], "l");
    }
    mpiContext.broadcastFromRoot(rnl);
    mpiContext.broadcastFromRoot(qnumbers[0]);
    mpiContext.broadcastFromRoot(qnumbers[1]);

    run_log() << "   R(n,l,m,s) " << qnumbers[0] << " " << qnumbers[1] << " " << qnumbers[2] << " " << qnumbers[3] << std::endl;
    std::map<std::string, int>::iterator radial_key_it = RadialIdMap.find(rnl);
    if (radial_key_it == RadialIdMap.end())
    {
      int nl = aos->RadialIdMap.size();
      if (radialBuilder.addRadialFunctorH5(hin, basisKind, qnumbers))
        RadialIdMap[rnl] = nl;
      all_radial_ids.push_back(nl);
    }
    else
    {
      all_radial_ids.push_back((*radial_key_it).second);
    }

    if (mpiContext.rank() == 0)
      hin.pop();
  }

  if (harmonicExpansion(aos.get(), all_radial_ids, ylmlayout) != num)
    throw UniformAbortError("harmonicExpansion doesn't match the number of basis.");
  radialBuilder.closeOutBlock();
  aos->closeOutBlock();
  run_log() << "   Maximum Angular Momentum  = " << aos->Ylm.max_l() << std::endl
            << "   Number of Radial radial_function_ptrs = " << aos->RadialIdMap.size() << std::endl
            << "   BreakupRef size                = " << aos->getBasisCount() << "\n\n";
  return aos;
}


template<class COT>
bool AtomBasisBuilder<COT>::put(xmlNodePtr cur)
{
  ScopeTracer PRE("AtomicBasisBuilder", "put(xmlNodePtr)");
  CoreAttributeSet xml_option_set;
  xml_option_set.add(basisKind, "type");
  xml_option_set.add(sph, "azimuthal");
  xml_option_set.add(addMSign, "expM");
  xml_option_set.add(YlmScheme, "harmonicExpansion");
  xml_option_set.add(NormApplied, "apply_norm");
  xml_option_set.put(cur);
  PRE.dumpXml(cur);
  if (sph == "spherical")
    addMSign = 1;

  if (YlmScheme == "gaussian")
    ylmlayout = GAUSSIAN_LAYOUT;
  else if (YlmScheme == "natural")
    ylmlayout = NATURAL_LAYOUT;
  else if (YlmScheme == "no")
    ylmlayout = RAW_LAYOUT;
  else if (YlmScheme == "pyscf")
  {
    ylmlayout    = MOD_NATURAL_LAYOUT;
    addMSign = 1;
    if (sph != "spherical")
    {
      throw UniformAbortError(" Error: harmonicExpansion='pyscf' only compatible with azimuthal='spherical'. Aborting.\n");
    }
  }

  if (sph == "cartesian" || YlmScheme == "Gamess")
  {
    ylmlayout    = CARTESIAN_LAYOUT;
    addMSign = 0;
  }

  if (YlmScheme == "Dirac")
  {
    ylmlayout    = DIRAC_CARTESIAN_LAYOUT;
    addMSign = 0;
    if (sph != "cartesian")
      throw UniformAbortError(" Error: harmonicExpansion='Dirac' only compatible with azimuthal='cartesian'. Aborting\n");
  }

  if (basisKind == "Numerical")
    throw UniformAbortError("Purely numerical atomic orbitals are not supported any longer.");

  return true;
}


template<class COT>
bool AtomBasisBuilder<COT>::loadCenterH5(h5io_store& hin)
{
  ScopeTracer PRE("AtomicBasisBuilder", "loadCenterH5(hin)");
  std::string CenterLabel, basisLabel;

  if (mpiContext.rank() == 0)
  {
    hin.read(sph, "azimuthal");
    hin.read(CenterLabel, "chemicalSymbol");
    hin.read(NormApplied, "apply_norm");
    hin.read(YlmScheme, "harmonicExpansion");
    hin.read(basisLabel, "name");
  }

  mpiContext.broadcastFromRoot(sph);
  mpiContext.broadcastFromRoot(YlmScheme);
  mpiContext.broadcastFromRoot(CenterLabel);
  mpiContext.broadcastFromRoot(NormApplied);
  mpiContext.broadcastFromRoot(basisLabel);
  mpiContext.broadcastFromRoot(basisKind);
  mpiContext.broadcastFromRoot(addMSign);

  if (sph == "spherical")
    addMSign = 1;

  if (YlmScheme == "gaussian")
    ylmlayout = GAUSSIAN_LAYOUT;
  else if (YlmScheme == "natural")
    ylmlayout = NATURAL_LAYOUT;
  else if (YlmScheme == "no")
    ylmlayout = RAW_LAYOUT;
  else if (YlmScheme == "pyscf")
  {
    ylmlayout    = MOD_NATURAL_LAYOUT;
    addMSign = 1;
    if (sph != "spherical")
    {
      throw UniformAbortError(" Error: harmonicExpansion='pyscf' only compatible with azimuthal='spherical'. Aborting.\n");
    }
  }

  if (sph == "cartesian" || YlmScheme == "Gamess")
  {
    ylmlayout    = CARTESIAN_LAYOUT;
    addMSign = 0;
  }

  if (YlmScheme == "Dirac")
  {
    ylmlayout    = DIRAC_CARTESIAN_LAYOUT;
    addMSign = 0;
    if (sph != "cartesian")
      throw UniformAbortError(" Error: harmonicExpansion='Dirac' only compatible with azimuthal='cartesian'. Aborting\n");
  }
  run_log() << R"(<input node="centerBasis" name=")" << basisLabel << "\" harmonicExpansion=\"" << YlmScheme << "\" azimuthal=\""
            << sph << "\" chemicalSymbol=\"" << CenterLabel << "\" apply_norm=\"" << NormApplied << "\" type=\"" << basisKind
            << "\" expM=\"" << addMSign << "\" />" << std::endl;

  return true;
}


template<typename COT>
int AtomBasisBuilder<COT>::harmonicExpansion(COT* aos, std::vector<int>& all_radial_ids, int ylmlayout)
{
  int num = 0;
  if (ylmlayout == GAUSSIAN_LAYOUT)
  {
    run_log() << "Expanding Ylm according to Gaussian98" << std::endl;
    for (int nl = 0; nl < aos->RadialIdMap.size(); nl++)
    {
      int l = aos->RadialIdMap[nl][q_l];
      run_log() << "Adding " << 2 * l + 1 << " spherical orbitals for l= " << l << std::endl;
      switch (l)
      {
      case (0):
        aos->LM[num] = aos->Ylm.index(0, 0);
        aos->NL[num] = nl;
        num++;
        break;
      case (1):
        aos->LM[num] = aos->Ylm.index(1, 1);
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = aos->Ylm.index(1, -1);
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = aos->Ylm.index(1, 0);
        aos->NL[num] = nl;
        num++;
        break;
      default:
        aos->LM[num] = aos->Ylm.index(l, 0);
        aos->NL[num] = nl;
        num++;
        for (int tm = 1; tm <= l; tm++)
        {
          aos->LM[num] = aos->Ylm.index(l, tm);
          aos->NL[num] = nl;
          num++;
          aos->LM[num] = aos->Ylm.index(l, -tm);
          aos->NL[num] = nl;
          num++;
        }
        break;
      }
    }
  }
  else if (ylmlayout == MOD_NATURAL_LAYOUT)
  {
    run_log() << "Expanding Ylm as L=1 as (1,-1,0) and L>1 as -l,-l+1,...,l-1,l" << std::endl;
    for (int nl = 0; nl < aos->RadialIdMap.size(); nl++)
    {
      int l = aos->RadialIdMap[nl][q_l];
      run_log() << "   Adding " << 2 * l + 1 << " spherical orbitals" << std::endl;
      if (l == 1)
      {
        aos->LM[num] = aos->Ylm.index(1, 1);
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = aos->Ylm.index(1, -1);
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = aos->Ylm.index(1, 0);
        aos->NL[num] = nl;
        num++;
      }
      else
      {
        for (int tm = -l; tm <= l; tm++, num++)
        {
          aos->LM[num] = aos->Ylm.index(l, tm);
          aos->NL[num] = nl;
        }
      }
    }
  }
  else if (ylmlayout == NATURAL_LAYOUT)
  {
    run_log() << "Expanding Ylm as -l,-l+1,...,l-1,l" << std::endl;
    for (int nl = 0; nl < aos->RadialIdMap.size(); nl++)
    {
      int l = aos->RadialIdMap[nl][q_l];
      run_log() << "   Adding " << 2 * l + 1 << " spherical orbitals" << std::endl;
      for (int tm = -l; tm <= l; tm++, num++)
      {
        aos->LM[num] = aos->Ylm.index(l, tm);
        aos->NL[num] = nl;
      }
    }
  }
  else if (ylmlayout == CARTESIAN_LAYOUT)
  {
    run_log() << "Expanding Ylm (azimuthal function) according to Gamess using cartesian gaussians" << std::endl;
    for (int nl = 0; nl < aos->RadialIdMap.size(); nl++)
    {
      int l = aos->RadialIdMap[nl][q_l];
      run_log() << "Adding " << (l + 1) * (l + 2) / 2 << " cartesian gaussian orbitals for l= " << l << std::endl;
      int preceding_orbital_total = 0;
      for (int i = 0; i < l; i++)
        preceding_orbital_total += (i + 1) * (i + 2) / 2;
      for (int i = 0; i < (l + 1) * (l + 2) / 2; i++)
      {
        aos->LM[num] = preceding_orbital_total + i;
        aos->NL[num] = nl;
        num++;
      }
    }
  }
  else if (ylmlayout == DIRAC_CARTESIAN_LAYOUT)
  {
    run_log() << "Expanding Ylm (azimuthal function) according to DIRAC using cartesian gaussians" << std::endl;
    for (int nl = 0; nl < aos->RadialIdMap.size(); nl++)
    {
      int l = aos->RadialIdMap[nl][q_l];
      run_log() << "Adding " << (l + 1) * (l + 2) / 2 << " cartesian gaussian orbitals for l= " << l << std::endl;
      int preceding_orbital_total = 0;
      for (int i = 0; i < l; i++)
        preceding_orbital_total += (i + 1) * (i + 2) / 2;
      switch (l)
      {
      case (0):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        break;
      case (1):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      case (2):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 3;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 4;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 5;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      case (3):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 3;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 4;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 5;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 9;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 7;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 6;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 8;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      case (4):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 3;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 4;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 9;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 12;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 10;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 5;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 13;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 14;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 7;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 6;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 11;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 8;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      case (5):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 3;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 4;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 9;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 15;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 10;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 11;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 18;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 19;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 13;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 5;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 16;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 20;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 17;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 7;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 6;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 12;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 14;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 8;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      case (6):
        aos->LM[num] = preceding_orbital_total + 0;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 3;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 4;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 9;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 15;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 10;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 18;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 21;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 22;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 19;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 11;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 23;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 27;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 25;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 13;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 5;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 16;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 24;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 26;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 17;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 7;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 1;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 6;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 12;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 20;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 14;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 8;
        aos->NL[num] = nl;
        num++;
        aos->LM[num] = preceding_orbital_total + 2;
        aos->NL[num] = nl;
        num++;
        break;
      default:
        throw UniformAbortError("Euclidean FullTensor only defined up to MaxAngular=6. Aborting\n");
        break;
      }
    }
  }
  else
  {
    for (int ind = 0; ind < all_radial_ids.size(); ind++)
    {
      int nl = all_radial_ids[ind];
      int l  = aos->RadialIdMap[nl][q_l];
      int m  = aos->RadialIdMap[nl][q_m];
      aos->LM[num] = aos->Ylm.index(l, m);
      aos->NL[num] = nl;
      num++;
    }
  }
  return num;
}

template class AtomBasisBuilder<
    CenterOrbitalSet<QuinticSplineBatch<MCTraits::WorkFloatType>, CartesianHarmonics<MCTraits::WorkFloatType>>>;
template class AtomBasisBuilder<
    CenterOrbitalSet<QuinticSplineBatch<MCTraits::WorkFloatType>, SphHarmTensor<MCTraits::WorkFloatType>>>;
template class AtomBasisBuilder<CenterOrbitalSet<RadialFunctorBatch<SqExpContraction<MCTraits::WorkFloatType>>,
                                                CartesianHarmonics<MCTraits::WorkFloatType>>>;
template class AtomBasisBuilder<CenterOrbitalSet<RadialFunctorBatch<SqExpContraction<MCTraits::WorkFloatType>>,
                                                SphHarmTensor<MCTraits::WorkFloatType>>>;
template class AtomBasisBuilder<
    CenterOrbitalSet<RadialFunctorBatch<ExpLinearCombo<MCTraits::WorkFloatType>>, CartesianHarmonics<MCTraits::WorkFloatType>>>;
template class AtomBasisBuilder<
    CenterOrbitalSet<RadialFunctorBatch<ExpLinearCombo<MCTraits::WorkFloatType>>, SphHarmTensor<MCTraits::WorkFloatType>>>;

}
