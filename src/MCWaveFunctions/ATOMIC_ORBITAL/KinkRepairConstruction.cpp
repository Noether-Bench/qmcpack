

#include "KinkRepairConstruction.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "RadialSplineBasisSet.h"
#include "MiscTools/SplitEvenly.h"
#include "SoaAtomCenteredBasisSet.h"
#include "CenterOrbitalSet.h"
#include "QuinticSplineBatch.h"
#include "MathKernels/LineSearch1D.h"
#include "CoreData/AttributeCollection.h"
#include "CoreData/XmlDocWrapper.h"

namespace simlib
{
bool readKinkInfo(const std::string& kinkInfoFile,
                  const std::string& orbitalSetLabel,
                  int OrbitalSetExtent,
                  Table2D<KinkRepairParameters>& info)
{
  auto result_ok = true;
  int center_total  = info.rows();
  run_log() << "Reading cusp info from : " << kinkInfoFile << std::endl;
  XmlDocument xml_document;
  if (!xml_document.read_arguments(kinkInfoFile))
  {
    run_log() << "Could not find precomputed cusp data for spo set: " << orbitalSetLabel << std::endl;
    run_log() << "Recalculating data.\n";
    return false;
  }
  xmlNodePtr xml_scan_node = xml_document.getRootElement();
  xml_scan_node            = xml_scan_node->children;
  xmlNodePtr cur  = NULL, ctr;
  while (xml_scan_node != NULL)
  {
    std::string cname(lowerTagName(xml_scan_node));
    if (cname == "orbitalset")
    {
      std::string name;
      CoreAttributeSet orbitalAttrib;
      orbitalAttrib.add(name, "name");
      orbitalAttrib.put(xml_scan_node);
      if (name == orbitalSetLabel)
      {
        cur = xml_scan_node;
        break;
      }
    }
    xml_scan_node = xml_scan_node->next;
  }
  if (cur == NULL)
  {
    run_log() << "Could not find precomputed cusp data for spo set: " << orbitalSetLabel << std::endl;
    run_log() << "Recalculating data.\n";
    return false;
  }
  run_log() << "Found precomputed cusp data for spo set: " << orbitalSetLabel << std::endl;

  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname(lowerTagName(cur));
    if (cname == "trap_center")
    {
      int num = -1;
      CoreAttributeSet centerXmlAttrs;
      centerXmlAttrs.add(num, "num");
      centerXmlAttrs.put(cur);
      if (num < 0 || num >= center_total)
      {
        RUN_ABORT("Error with cusp info xml block. incorrect center ordinal. \n");
      }
      ctr = cur->children;
      while (ctr != NULL)
      {
        std::string cname(lowerTagName(ctr));
        if (cname == "cusp_entry")
        {
          int orb = -1;
          CoreAttributeSet orbXmlAttributes;
          MCTraits::WorkFloatType C(0.0), sg, rc, a1, a2, a3, a4, a5;
          orbXmlAttributes.add(orb, "num");
          orbXmlAttributes.add(C, "C");
          orbXmlAttributes.add(sg, "sg");
          orbXmlAttributes.add(rc, "rc");
          orbXmlAttributes.add(a1, "a1");
          orbXmlAttributes.add(a2, "a2");
          orbXmlAttributes.add(a3, "a3");
          orbXmlAttributes.add(a4, "a4");
          orbXmlAttributes.add(a5, "a5");
          orbXmlAttributes.put(ctr);
          if (orb < OrbitalSetExtent)
          {
            info(num, orb).C        = C;
            info(num, orb).sg       = sg;
            info(num, orb).Rc       = rc;
            info(num, orb).alpha[0] = a1;
            info(num, orb).alpha[1] = a2;
            info(num, orb).alpha[2] = a3;
            info(num, orb).alpha[3] = a4;
            info(num, orb).alpha[4] = a5;
          }
        }
        ctr = ctr->next;
      }
    }
    cur = cur->next;
  }
  return result_ok;
}

void saveKink(const std::string& filename, const Table2D<KinkRepairParameters>& info, const std::string& id)
{
  const int center_count      = info.rows();
  const int orbital_set_total = info.cols();
  xmlDocPtr doc              = xmlNewDoc((const xmlChar*)"1.0");
  xmlNodePtr kinkRoot        = xmlNewNode(NULL, BAD_CAST "mcsystem");
  xmlNodePtr spo             = xmlNewNode(NULL, (const xmlChar*)"orbitalset");
  xmlNewProp(spo, (const xmlChar*)"name", (const xmlChar*)id.c_str());
  xmlAddChild(kinkRoot, spo);
  xmlDocSetRootElement(doc, kinkRoot);

  for (int atom_index = 0; atom_index < center_count; atom_index++)
  {
    xmlNodePtr ctr = xmlNewNode(NULL, (const xmlChar*)"trap_center");
    std::ostringstream num;
    num << atom_index;
    xmlNewProp(ctr, (const xmlChar*)"num", (const xmlChar*)num.str().c_str());

    for (int mo_index = 0; mo_index < orbital_set_total; mo_index++)
    {
      std::ostringstream orbIndexStream, C, sg, rc, a1, a2, a3, a4, a5;
      xmlNodePtr orb = xmlNewNode(NULL, (const xmlChar*)"cusp_entry");
      orbIndexStream << mo_index;
      xmlNewProp(orb, (const xmlChar*)"num", (const xmlChar*)orbIndexStream.str().c_str());


      C.setf(std::ios::scientific, std::ios::floatfield);
      C.precision(14);
      C << info(atom_index, mo_index).C;
      sg.setf(std::ios::scientific, std::ios::floatfield);
      sg.precision(14);
      sg << info(atom_index, mo_index).sg;
      rc.setf(std::ios::scientific, std::ios::floatfield);
      rc.precision(14);
      rc << info(atom_index, mo_index).Rc;
      a1.setf(std::ios::scientific, std::ios::floatfield);
      a1.precision(14);
      a1 << info(atom_index, mo_index).alpha[0];
      a2.setf(std::ios::scientific, std::ios::floatfield);
      a2.precision(14);
      a2 << info(atom_index, mo_index).alpha[1];
      a3.setf(std::ios::scientific, std::ios::floatfield);
      a3.precision(14);
      a3 << info(atom_index, mo_index).alpha[2];
      a4.setf(std::ios::scientific, std::ios::floatfield);
      a4.precision(14);
      a4 << info(atom_index, mo_index).alpha[3];
      a5.setf(std::ios::scientific, std::ios::floatfield);
      a5.precision(14);
      a5 << info(atom_index, mo_index).alpha[4];
      xmlNewProp(orb, (const xmlChar*)"C", (const xmlChar*)C.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"sg", (const xmlChar*)sg.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"rc", (const xmlChar*)rc.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"a1", (const xmlChar*)a1.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"a2", (const xmlChar*)a2.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"a3", (const xmlChar*)a3.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"a4", (const xmlChar*)a4.str().c_str());
      xmlNewProp(orb, (const xmlChar*)"a5", (const xmlChar*)a5.str().c_str());
      xmlAddChild(ctr, orb);
    }
    xmlAddChild(spo, ctr);
  }

  run_log() << "Saving resulting cusp ThreadQuery xml block to: " << filename << std::endl;
  xmlSaveFormatFile(filename.c_str(), doc, 1);
  xmlFreeDoc(doc);
}

void broadcastKinkInfo(KinkRepairParameters& param, MpiContext& ParallelContext, int root)
{
}

void splitOrbSmooth(int trap_center, const std::vector<bool>& centerFlags, LinearComboOrbitalSet& Phi, LinearComboOrbitalSet& Eta)
{
  using WorkFloatType = MCTraits::WorkFloatType;

  std::vector<bool> s_type_flags(Phi.basisPtr->AoBasisSize, false);
  std::vector<bool> selected_center_mask(centerFlags.size(), false);
  selected_center_mask[trap_center] = centerFlags[trap_center];

  Phi.basisPtr->flagSTypeOrbitals(selected_center_mask, s_type_flags);

  int orbitalTotal = Phi.getOrbitalExtent();
  int bss   = Phi.getBasisCount();

  for (int i = 0; i < bss; i++)
  {
    if (s_type_flags[i])
    {
      auto& cref(*(Eta.C));
      for (int k = 0; k < orbitalTotal; k++)
        cref(k, i) = 0.0;
    }
    else
    {
      auto& cref(*(Phi.C));
      for (int k = 0; k < orbitalTotal; k++)
        cref(k, i) = 0.0;
    }
  }
}

void stripSTypeOrbitals(const std::vector<bool>& centerFlags, LinearComboOrbitalSet& Phi)
{
  using WorkFloatType = MCTraits::WorkFloatType;

  std::vector<bool> s_type_flags(Phi.basisPtr->AoBasisSize, false);

  Phi.basisPtr->flagSTypeOrbitals(centerFlags, s_type_flags);

  int orbitalTotal = Phi.getOrbitalExtent();
  int bss   = Phi.getBasisCount();

  for (int i = 0; i < bss; i++)
  {
    if (s_type_flags[i])
    {
      auto& cref(*(Phi.C));
      for (int k = 0; k < orbitalTotal; k++)
        cref(k, i) = 0.0;
    }
  }
}


void tabulateRadialOrbital(ParticleSystem* targetSampleSet,
                         ParticleSystem* sourceSystem,
                         ORBITALSet* Phi,
                         int curAtom_,
                         int curOrbIdx_,
                         const KinkRepairParameters& data,
                         Vector<MCTraits::WorkFloatType>& radial_sample_points,
                         Vector<MCTraits::WorkFloatType>& radial_vals)
{
  MolecularOrbitalProbe orbProbe(targetSampleSet, sourceSystem, Phi);
  orbProbe.selectAtomOrbital(curAtom_, curOrbIdx_);
  KinkRepair cusp_value(data);

  for (int i = 0; i < radial_sample_points.size(); i++)
  {
    radial_vals[i] = correctedOrbital(cusp_value, radial_sample_points[i], orbProbe);
  }
}

using WorkFloatType = MCTraits::WorkFloatType;

WorkFloatType idealEnergyAtRadius(WorkFloatType r, WorkFloatType Z, WorkFloatType idealEnergyOffset)
{
  WorkFloatType beta[7] = {3.25819, -15.0126, 33.7308, -42.8705, 31.2276, -12.1316, 1.94692};
  WorkFloatType idealEnergySum = idealEnergyOffset;
  WorkFloatType r1      = r * r;
  for (int i = 0; i < 7; i++)
  {
    idealEnergySum += beta[i] * r1;
    r1 *= r;
  }
  return idealEnergySum * Z * Z;
}

void fillIdealLocalEnergy(WorkFloatType Z, WorkFloatType Rc, WorkFloatType origLocalEnergyAtCut, const OrbitalValues& pos, OrbitalValues& idealLocalEnergy)
{
  WorkFloatType idealEnergyOffset = 0.0;
  WorkFloatType tmp   = idealEnergyAtRadius(Rc, Z, idealEnergyOffset);
  idealEnergyOffset          = (origLocalEnergyAtCut - tmp) / (Z * Z);
  for (int i = 0; i < pos.size(); i++)
  {
    idealLocalEnergy[i] = idealEnergyAtRadius(pos[i], Z, idealEnergyOffset);
  }
}

void buildFitInputs(WorkFloatType valAtCut,
           SpatialDeriv gradAtCut,
           ValueType lapAtCut,
           WorkFloatType Rc,
           WorkFloatType Z,
           WorkFloatType C,
           WorkFloatType valAtOrigin,
           WorkFloatType smoothAtOrigin,
           FixedVector<ValueType, 5>& X)
{
  X[0] = std::log(std::abs(valAtCut - C));
  X[1] = gradAtCut[0] / (valAtCut - C);
  X[2] = (lapAtCut - 2.0 * gradAtCut[0] / Rc) / (valAtCut - C);
  X[3] = -Z * (valAtOrigin + smoothAtOrigin) / (valAtOrigin - C);
  X[4] = std::log(std::abs(valAtOrigin - C));
}

void fitInputsToCoeffs(const FixedVector<ValueType, 5>& X, WorkFloatType Rc, FixedVector<ValueType, 5>& alpha)
{
  WorkFloatType invCutRadius = 1.0 / Rc, invCutRadiusSq = invCutRadius * invCutRadius;
  alpha[0] = X[4];
  alpha[1] = X[3];
  alpha[2] = 6.0 * X[0] * invCutRadiusSq - 3.0 * X[1] * invCutRadius + X[2] * 0.5 - 3.0 * X[3] * invCutRadius - 6.0 * X[4] * invCutRadiusSq -
      0.5 * X[1] * X[1];
  alpha[3] = -8.0 * X[0] * invCutRadiusSq * invCutRadius + 5.0 * X[1] * invCutRadiusSq - X[2] * invCutRadius + 3.0 * X[3] * invCutRadiusSq +
      8.0 * X[4] * invCutRadiusSq * invCutRadius + X[1] * X[1] * invCutRadius;
  alpha[4] = 3.0 * X[0] * invCutRadiusSq * invCutRadiusSq - 2.0 * X[1] * invCutRadiusSq * invCutRadius + 0.5 * X[2] * invCutRadiusSq - X[3] * invCutRadiusSq * invCutRadius -
      3.0 * X[4] * invCutRadiusSq * invCutRadiusSq - 0.5 * X[1] * X[1] * invCutRadiusSq;
}

WorkFloatType effectiveCharge(WorkFloatType Z, WorkFloatType smoothAtZero, WorkFloatType correctedValAtZero) { return Z * (1.0 + smoothAtZero / correctedValAtZero); }

WorkFloatType correctedOrbital(const KinkRepair& cusp_value, WorkFloatType r, MolecularOrbitalProbe& orbProbe)
{
  if (r <= cusp_value.adjustParams.Rc)
    return cusp_value.adjustParams.C + cusp_value.Rr(r);
  else
    return orbProbe.phi(r);
}

void fillCurrentLocalEnergy(KinkRepair& cusp_value,
                           MolecularOrbitalProbe& orbProbe,
                           WorkFloatType EffectiveCharge,
                           WorkFloatType Rc,
                           WorkFloatType origEnergyAtCut,
                           const OrbitalValues& pos,
                           OrbitalValues& curLocalEnergy)
{
  const auto [val_at_cut, gradient_at_cut, lap_at_cut] = orbProbe.eval_vdl(Rc);
  WorkFloatType dE = origEnergyAtCut - (-0.5 * lap_at_cut / val_at_cut - EffectiveCharge / Rc);
  for (int i = 0; i < pos.size(); i++)
  {
    WorkFloatType r = pos[i];
    WorkFloatType offset = 1e-12;
    if (!(r <= Rc)) {
      const auto [val, per_ion_gradient, lap] = orbProbe.eval_vdl(pos[i]);
      curLocalEnergy[i] = -0.5 * lap / val - EffectiveCharge / r + dE;
    } else {
      WorkFloatType dp = cusp_value.dpr(r);
      curLocalEnergy[i]   = -0.5 * cusp_value.Rr(r) * (2.0 * dp / r + cusp_value.logSecondDeriv(r) + dp * dp) / (offset + correctedOrbital(cusp_value, r, orbProbe)) -
          EffectiveCharge / r + dE;
    }
  }
}

WorkFloatType evalOrigLocalEnergy(const OrbitalValues& pos,
                                WorkFloatType EffectiveCharge,
                                WorkFloatType Rc,
                                MolecularOrbitalProbe& orbProbe,
                                OrbitalValues& origLocalEnergy)
{
  for (int i = 0; i < pos.size(); i++)
  {
    WorkFloatType r = pos[i];
    const auto [val, per_ion_gradient, lap] = orbProbe.eval_vdl(r);
    origLocalEnergy[i] = -0.5 * lap / val - EffectiveCharge / r;
  }

  const auto [val_at_cut, gradient_at_cut, lap_at_cut] = orbProbe.eval_vdl(Rc);
  return -0.5 * lap_at_cut / val_at_cut - EffectiveCharge / Rc;
}

WorkFloatType computeEnergyResidual(const OrbitalValues& curLocalEnergy, const OrbitalValues& idealLocalEnergy)
{
  assert(curLocalEnergy.size() == idealLocalEnergy.size());

  WorkFloatType fitResidual = 0.0;
  for (int i = 0; i < curLocalEnergy.size(); i++)
  {
    WorkFloatType gauss_step = curLocalEnergy[i] - idealLocalEnergy[i];
    fitResidual += gauss_step * gauss_step;
  }
  return fitResidual;
}

struct OrbitalPointSample
{
  ValueType val;
  SpatialDeriv per_ion_gradient;
  ValueType lap;
};

/// quantities held fixed while the value at the origin is varied
struct OriginFitTarget
{
  OrbitalPointSample orbSampleAtCut;
  WorkFloatType smoothAtZero;
  WorkFloatType origLocalEnergyAtCut;
  WorkFloatType Z;
};

WorkFloatType trialValueResidual(WorkFloatType orbAtOrigin,
                             OrbitalValues& pos,
                             OrbitalValues& curLocalEnergy,
                             OrbitalValues& idealLocalEnergy,
                             KinkRepair& cusp_value,
                             MolecularOrbitalProbe& orbProbe,
                             const OriginFitTarget& target)
{
  const OrbitalPointSample& sample = target.orbSampleAtCut;
  cusp_value.adjustParams.sg = (!(orbAtOrigin > 0.0) ? (-1.0) : (1.0));
  cusp_value.adjustParams.C  = (!((sample.val * orbAtOrigin < 0.0)) ? (0.0) : (1.5 * sample.val));
  FixedVector<ValueType, 5> X;
  buildFitInputs(sample.val, sample.per_ion_gradient, sample.lap, cusp_value.adjustParams.Rc, target.Z, cusp_value.adjustParams.C, orbAtOrigin,
                 target.smoothAtZero, X);
  fitInputsToCoeffs(X, cusp_value.adjustParams.Rc, cusp_value.adjustParams.alpha);
  WorkFloatType EffectiveCharge = effectiveCharge(target.Z, target.smoothAtZero, correctedOrbital(cusp_value, 0.0, orbProbe));
  fillCurrentLocalEnergy(cusp_value, orbProbe, EffectiveCharge, cusp_value.adjustParams.Rc, target.origLocalEnergyAtCut, pos, curLocalEnergy);
  WorkFloatType fitResidual = computeEnergyResidual(curLocalEnergy, idealLocalEnergy);
  return fitResidual;
}

WorkFloatType fitCorrectionAtOrigin(KinkRepair& cusp_value,
                              MolecularOrbitalProbe& orbProbe,
                              WorkFloatType Z,
                              WorkFloatType smoothAtOrigin,
                              OrbitalValues& pos,
                              OrbitalValues& curLocalEnergy,
                              OrbitalValues& idealLocalEnergy,
                              WorkFloatType startOrigVal)
{
  OrbitalPointSample vdlSampleAtCut;
  OrbitalValues scratch_pos(0);
  OrbitalValues origLocalEnergy(0);
  WorkFloatType EffectiveCharge = effectiveCharge(Z, smoothAtOrigin, correctedOrbital(cusp_value, 0.0, orbProbe));

  WorkFloatType origLocalEnergyAtCut = evalOrigLocalEnergy(scratch_pos, EffectiveCharge, cusp_value.adjustParams.Rc, orbProbe, origLocalEnergy);
  fillIdealLocalEnergy(Z, cusp_value.adjustParams.Rc, origLocalEnergyAtCut, pos, idealLocalEnergy);
  std::tie(vdlSampleAtCut.val, vdlSampleAtCut.per_ion_gradient, vdlSampleAtCut.lap) = orbProbe.eval_vdl(cusp_value.adjustParams.Rc);
  const OriginFitTarget target{vdlSampleAtCut, smoothAtOrigin, origLocalEnergyAtCut, Z};

  BracketTriple_t<WorkFloatType> bracket_triple(startOrigVal, 0.0, 0.0, false);
  try
  {
    bracket_triple = find_bracket(
        [&](WorkFloatType x) -> WorkFloatType {
          return trialValueResidual(x, pos, curLocalEnergy, idealLocalEnergy, cusp_value, orbProbe, target);
        },
        startOrigVal);
  }
  catch (const std::runtime_error& e)
  {
    RUN_ABORT("Bracketing minimum failed for finding orbAtOrigin. \n");
  }

  auto search_result = minimize_bracketed(
      [&](WorkFloatType x) -> WorkFloatType {
        return trialValueResidual(x, pos, curLocalEnergy, idealLocalEnergy, cusp_value, orbProbe, target);
      },
      bracket_triple);

  startOrigVal = search_result.first;

  return search_result.second;
}


void fitCutRadius(KinkRepair& cusp_value,
                   MolecularOrbitalProbe& orbProbe,
                   WorkFloatType Z,
                   WorkFloatType cut_radius_init,
                   WorkFloatType cut_radius_max,
                   WorkFloatType smoothAtOrigin,
                   OrbitalValues& pos,
                   OrbitalValues& curLocalEnergy,
                   OrbitalValues& idealLocalEnergy)
{
  BracketTriple_t<WorkFloatType> bracket_triple(cut_radius_init, 0.0, 0.0, false);
  WorkFloatType startOrigVal = orbProbe.phi(0.0);
  try
  {
    bracket_triple = find_bracket(
        [&](WorkFloatType x) -> WorkFloatType {
          cusp_value.adjustParams.Rc = x;
          return fitCorrectionAtOrigin(cusp_value, orbProbe, Z, smoothAtOrigin, pos, curLocalEnergy, idealLocalEnergy, startOrigVal);
        },
        cut_radius_init, cut_radius_max);
  }
  catch (const std::runtime_error& e)
  {
    RUN_ABORT("Bracketing minimum failed for finding rc. \n");
  }


  if (bracket_triple.result_ok)
  {
    auto search_result = minimize_bracketed(
        [&](WorkFloatType x) -> WorkFloatType {
          cusp_value.adjustParams.Rc = x;
          return fitCorrectionAtOrigin(cusp_value, orbProbe, Z, smoothAtOrigin, pos, curLocalEnergy, idealLocalEnergy, startOrigVal);
        },
        bracket_triple);
  }
  else
  {
    cusp_value.adjustParams.Rc = bracket_triple.a;
    fitCorrectionAtOrigin(cusp_value, orbProbe, Z, smoothAtOrigin, pos, curLocalEnergy, idealLocalEnergy, startOrigVal);
  }
}

void applyKinkRepair(const Table2D<KinkRepairParameters>& info,
                         ParticleSystem& targetParticle,
                         ParticleSystem& sourceParticle,
                         LinearComboOrbitalSet& linCombSet,
                         SoaCuspPatch& cusp_value,
                         const std::string& id)
{
  const int center_count      = info.rows();
  const int orbital_set_total = info.cols();
  using WorkFloatType             = MCTraits::WorkFloatType;

  WallTimer& kinkApplyTimer = allocGlobalTimer("KinkRepairConstruction::applyKinkRepair", timer_level_mid);

  ScopedWallTimer kinkApplyTimerScope(kinkApplyTimer);

  LinearComboOrbitalSet phi("phi", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(linCombSet.basisPtr->makeReplica()),
                    linCombSet.getOrbitalExtent(), linCombSet.isCoeffIdentity(), linCombSet.supportsDeviceOffload());

  LinearComboOrbitalSet eta("eta", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(linCombSet.basisPtr->makeReplica()),
                    linCombSet.getOrbitalExtent(), linCombSet.isCoeffIdentity(), linCombSet.supportsDeviceOffload());

  std::vector<bool> centerFlags(center_count, "true");

  auto radius_grid = std::make_unique<GeometricGrid<WorkFloatType>>();
  radius_grid->set(0.000001, 100.0, 1001);


  Vector<WorkFloatType> radial_sample_points;
  Vector<WorkFloatType> radial_vals;
  radial_sample_points.resize(radius_grid->size());
  radial_vals.resize(radius_grid->size());
  for (int ig = 0; ig < radius_grid->size(); ig++)
  {
    radial_sample_points[ig] = radius_grid->r(ig);
  }

  for (int ic = 0; ic < center_count; ic++)
  {
    *eta.C = *linCombSet.C;
    *phi.C = *linCombSet.C;

    splitOrbSmooth(ic, centerFlags, phi, eta);

    auto cot = std::make_unique<RadialSplineBasis<WorkFloatType>>();
    cot->initializeSplineGrid(*radius_grid, orbital_set_total);

    for (int mo_index = 0; mo_index < orbital_set_total; mo_index++)
    {
      tabulateRadialOrbital(&targetParticle, &sourceParticle, &phi, ic, mo_index, info(ic, mo_index), radial_sample_points, radial_vals);
      WorkFloatType first_radial_derivative = (radial_vals[1] - radial_vals[0]) / (radius_grid->r(1) - radius_grid->r(0));
      RadialQuinticSpline<WorkFloatType> radial_spline(radius_grid->makeReplica(), radial_vals);
      radial_spline.spline(0, first_radial_derivative, radial_vals.size() - 1, 0.0);
      cot->addOrbitalSpline(mo_index, radial_spline);

      if (outputControl.debugOutputEnabled())
      {
        int gridPointCount   = 500;
        WorkFloatType dx = info(ic, mo_index).Rc * 1.2 / gridPointCount;
        Vector<WorkFloatType> pos;
        Vector<WorkFloatType> debug_orb_vals;
        pos.resize(gridPointCount);
        debug_orb_vals.resize(gridPointCount);
        for (int i = 0; i < gridPointCount; i++)
        {
          pos[i] = (i + 1.0) * dx;
        }
        tabulateRadialOrbital(&targetParticle, &sourceParticle, &phi, ic, mo_index, info(ic, mo_index), pos, debug_orb_vals);
        std::string filename = "soaOrbs." + id + ".C" + std::to_string(ic) + ".MO" + std::to_string(mo_index);
        std::cout << "Writing to " << filename << std::endl;
        std::ofstream out(filename.c_str());
        out << "# r correctedOrbital(r)" << std::endl;
        for (int i = 0; i < gridPointCount; i++)
        {
          out << pos[i] << "  " << debug_orb_vals[i] << std::endl;
        }
        out.close();
      }
    }
    cusp_value.add(ic, std::move(cot));
  }
  stripSTypeOrbitals(centerFlags, linCombSet);
}

void generateKinkInfo(Table2D<KinkRepairParameters>& info,
                      const ParticleSystem& targetParticle,
                      const ParticleSystem& sourceParticle,
                      const LinearComboOrbitalSet& linCombSet,
                      const std::string& id,
                      MpiContext& ParallelContext)
{
  const int center_count      = info.rows();
  const int orbital_set_total = info.cols();
  using WorkFloatType             = MCTraits::WorkFloatType;

  WallTimer& kinkCreateTimer = allocGlobalTimer("KinkRepairConstruction::createCuspParameters", timer_level_mid);
  WallTimer& splitOrbSmoothTimer = allocGlobalTimer("KinkRepairConstruction::splitOrbSmooth", timer_level_detailed);
  WallTimer& correctionTimer     = allocGlobalTimer("KinkRepairConstruction::computeCorrection", timer_level_detailed);

  ScopedWallTimer createKinkTimerScope(kinkCreateTimer);

  LinearComboOrbitalSet phi("phi", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(linCombSet.basisPtr->makeReplica()),
                    linCombSet.getOrbitalExtent(), linCombSet.isCoeffIdentity(), linCombSet.supportsDeviceOffload());

  LinearComboOrbitalSet eta("eta", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(linCombSet.basisPtr->makeReplica()),
                    linCombSet.getOrbitalExtent(), linCombSet.isCoeffIdentity(), linCombSet.supportsDeviceOffload());

  std::vector<bool> centerFlags(center_count, "true");

  using GridBaseAlias = Grid1DBase<WorkFloatType>;
  int grid_point_total       = 500;

  std::vector<int> offset;
  SplitEvenlyLow(orbital_set_total, ParallelContext.size(), offset);

  int orb_begin = offset[ParallelContext.rank()];
  int orb_end   = offset[ParallelContext.rank() + 1];
  run_log() << "  Number of molecular orbitals to compute correction on this rank: " << orb_end - orb_begin << std::endl;

#pragma omp parallel for schedule(dynamic) collapse(2)
  for (int atom_index = 0; atom_index < center_count; atom_index++)
  {
    for (int mo_index = orb_begin; mo_index < orb_end; mo_index++)
    {
      ParticleSystem localTargetParticle(targetParticle);
      ParticleSystem localSourceParticle(sourceParticle);

      LinearComboOrbitalSet local_orb("local_orb", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(phi.basisPtr->makeReplica()),
                              phi.getOrbitalExtent(), phi.isCoeffIdentity(), phi.supportsDeviceOffload());

      LinearComboOrbitalSet local_smooth("local_smooth", std::unique_ptr<LinearComboOrbitalSet::localized_set_type>(eta.basisPtr->makeReplica()),
                              eta.getOrbitalExtent(), eta.isCoeffIdentity(), eta.supportsDeviceOffload());

#pragma omp critical
      run_log() << "   Working on MO: " << mo_index << " cell_center: " << atom_index << std::endl;

      {
        ScopedWallTimer timer_scope_guard(splitOrbSmoothTimer);

        *local_smooth.C = *linCombSet.C;
        *local_orb.C = *linCombSet.C;
        splitOrbSmooth(atom_index, centerFlags, local_orb, local_smooth);
      }

      bool needsCorrection = false;
      auto& cref(*(local_orb.C));
      for (int ip = 0; ip < cref.cols(); ip++)
      {
        if (std::abs(cref(mo_index, ip)) > 0)
        {
          needsCorrection = true;
          break;
        }
      }

      if (needsCorrection)
      {
        localTargetParticle.update();

        MolecularOrbitalProbe smoothProbe(&localTargetParticle, &localSourceParticle, &local_smooth);
        smoothProbe.selectAtomOrbital(atom_index, mo_index);

        MolecularOrbitalProbe orbProbe(&localTargetParticle, &localSourceParticle, &local_orb);
        orbProbe.selectAtomOrbital(atom_index, mo_index);

        SpeciesRegistry& species_registry(localSourceParticle.speciesRegistry());
        int iz     = species_registry.registerAttribute("charge_unit_set");
        WorkFloatType Z = species_registry(iz, localSourceParticle.SpeciesIndex[atom_index]);

        WorkFloatType cut_radius_max = 0.2;
        WorkFloatType rc     = 0.1;

        WorkFloatType dx = rc * 1.2 / grid_point_total;
        OrbitalValues pos(grid_point_total);
        OrbitalValues idealLocalEnergy(grid_point_total);
        OrbitalValues curLocalEnergy(grid_point_total);
        for (int i = 0; i < grid_point_total; i++)
        {
          pos[i] = (i + 1.0) * dx;
        }

        WorkFloatType smoothAtOrigin = smoothProbe.phi(0.0);
        OrbitalValues origLocalEnergy(grid_point_total);
        KinkRepair cusp_value(info(atom_index, mo_index));
        {
          ScopedWallTimer timer_scope_guard(correctionTimer);
          fitCutRadius(cusp_value, orbProbe, Z, rc, cut_radius_max, smoothAtOrigin, pos, curLocalEnergy, idealLocalEnergy);
        }
        info(atom_index, mo_index) = cusp_value.adjustParams;
      }
    }
  }

  for (int root = 0; root < ParallelContext.size(); root++)
  {
    int orb_begin = offset[root];
    int orb_end   = offset[root + 1];
    for (int mo_index = orb_begin; mo_index < orb_end; mo_index++)
    {
      for (int atom_index = 0; atom_index < center_count; atom_index++)
      {
        broadcastKinkInfo(info(atom_index, mo_index), ParallelContext, root);
      }
    }
  }
}

}
