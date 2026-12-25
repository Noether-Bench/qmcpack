#include "CoreData/AttributeCollection.h"
#include "FarField/FourierDensity.h"
#include "FarField/KSpaceGrid.h"
#include "MCWaveFunctions/AnalyticOrbitals/PlaneWaveOrbital.h"
#include "MCWaveFunctions/AnalyticOrbitals/PlaneWaveOrbitalBuilder.h"

namespace simlib
{
PlaneWaveOrbitalBuilder::PlaneWaveOrbitalBuilder(ParticleSystem& els, MpiContext& comm, xmlNodePtr cur)
    : OrbitalSetBuilder("PW", comm), targetParticle(els)
{}

std::unique_ptr<ORBITALSet> PlaneWaveOrbitalBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  int orbital_total = -1;
  std::string orbital_set_name;
  PointVec k_twist(0.0);
  CoreAttributeSet attrib;
  attrib.add(orbital_total, "size");
  attrib.add(k_twist, "k_twist");
  attrib.add(orbital_set_name, "name");
  attrib.put(cur);

  if (orbital_total < 0)
    throw std::runtime_error("free orbital SPO set require the \"size\" input");

  auto sim_cell = targetParticle.cellLattice();

  PointVec twist_vec = sim_cell.frac_k_to_cart(k_twist);
#ifdef MC_COMPLEX
  const int npw = orbital_total;
  targetParticle.setTwistVector(k_twist);
  run_log() << "k_twist fraction = " << k_twist << std::endl;
  run_log() << "k_twist cartesian = " << twist_vec << std::endl;
#else
  const int npw = std::ceil((orbital_total + 1.0) / 2);
  if (2 * npw - 1 != orbital_total)
  {
    std::ostringstream msg;
    msg << "orbital_total = " << orbital_total << " npw = " << npw;
    msg << " cannot be ran in real PWs (sin, cos)" << std::endl;
    msg << "either use complex assemble or change the size of SPO set" << std::endl;
    msg << "ideally, set size to a closed shell of PWs." << std::endl;
    throw std::runtime_error(msg.str());
  }
  for (int twist_dim = 0; twist_dim < k_twist.size(); twist_dim++)
  {
    if (std::abs(k_twist[twist_dim]) > 1e-16)
      throw std::runtime_error("no twist for real orbitals");
  }
#endif

  std::vector<PointVec> k_idx(npw);
  KSpaceGrid kpoint_table;
  WorkFloatType kspace_cutoff = sim_cell.LR_recip_cutoff;
  kpoint_table.updateKGrid(sim_cell, kspace_cutoff, sim_cell.ndim, k_twist);

  k_idx[0] = twist_vec;
#ifdef MC_COMPLEX
  for (int ik = 1; ik < npw; ik++)
  {
    k_idx[ik] = kpoint_table.getCartKPoints()[ik - 1];
  }
#else
  const int kpt_total = kpoint_table.getKIdxList().size();
  std::vector<int> minus_kidx(npw, 0);
  int ik = 1;
  for (int jk = 0; jk < kpt_total; jk++)
  {
    const int jmk = kpoint_table.getOppositeIndex(jk);
    if (contains_index(jk, minus_kidx))
      continue;
    k_idx[ik]  = kpoint_table.getCartKPoints()[jk];
    minus_kidx[ik] = jmk;
    ik++;
    if (ik >= npw)
      break;
  }
#endif
  auto orbitalset = std::make_unique<PlaneWaveOrbital>(orbital_set_name, k_idx);
  orbitalset->print_report("  ");
  return orbitalset;
}

bool PlaneWaveOrbitalBuilder::contains_index(const int j, const std::vector<int> l)
{
  for (int i = 0; i < l.size(); i++)
  {
    if (j == l[i])
      return true;
  }
  return false;
}

}
