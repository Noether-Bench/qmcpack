

#include "PseudoSpeciesAssembler.h"
#include "MathKernels/Radial/SqExpPowerRadial.h"
#include "MathKernels/Angular/SphereRule.h"
#include "MCHamiltonians/Pseudo/PseudoCoreComponent.h"
#include "MathKernels/Radial/GridResampler.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/WordTokenizer.h"
#include "Transport/CollectiveOps.h"
#include "Backends/CpuBackend/OutputRouter.h"
#include <cmath>
#include "MiscTools/mc_run_state.h"
#include "Transport/UniformAbortError.h"


namespace simlib
{
PseudoSpeciesAssembler::PseudoSpeciesAssembler(const std::string& attribute_name, MpiContext& c, int angular_quad, int local_ang_mom, int spin_quad)
    : MpiContextHolder(c),
      NonlocalChannelCount(0),
      MaxAngular(0),
      LocalAngMom(local_ang_mom),
      AngularQuad(angular_quad),
      SpinQuad(spin_quad),
      ProtonCount(0),
      EffectiveCharge(0),
      MaxCutoffRadius(-1),
      ElementSymbol(attribute_name)
{
  momentumMap["s"] = 0;
  momentumMap["p"] = 1;
  momentumMap["d"] = 2;
  momentumMap["f"] = 3;
  momentumMap["g"] = 4;
  momentumMap["h"] = 5;
  momentumMap["i"] = 6;
  momentumMap["j"] = 7;
  momentumMap["k"] = 8;
  momentumMap["0"] = 0;
  momentumMap["1"] = 1;
  momentumMap["2"] = 2;
  momentumMap["3"] = 3;
  momentumMap["4"] = 4;
  momentumMap["5"] = 5;
  momentumMap["6"] = 6;
  momentumMap["7"] = 7;
  momentumMap["8"] = 8;
}

void FileContentBuffer::reset()
{
  if (is_open)
  {
    if (mpiContext.rank() == 0)
      fin.reset();
    contentBytes.clear();
    is_open = false;
    length  = 0;
  }
}

bool FileContentBuffer::attach_file(const std::string& shard_path)
{
  reset();

  if (mpiContext.rank() == 0)
  {
    fin = std::make_unique<std::ifstream>(shard_path.c_str());
    if (fin->is_open())
      is_open = true;
  }
  mpiContext.broadcastFromRoot(is_open);
  return is_open;
}

bool PseudoSpeciesAssembler::read_arguments(const std::string& shard_path, xmlNodePtr cur)
{
  const std::string cutoff_text(readAttrString(cur, "min_spacing"));
  if (!cutoff_text.empty())
    MaxCutoffRadius = std::stod(cutoff_text);

  return load_pseudo_file(shard_path);
}

bool FileContentBuffer::load_buffer()
{
  if (!is_open)
    return false;

  if (mpiContext.rank() == 0)
  {
    length = count_file_bytes(fin.get());
  }
  mpiContext.broadcastFromRoot(length);

  contentBytes.assign(length + 1, '\0');

  if (mpiContext.rank() == 0)
    fin->read(contentBytes.data(), length);

  mpiContext.broadcastFromRoot(contentBytes.data(), length);

  return true;
}

bool PseudoSpeciesAssembler::load_pseudo_file(const std::string& shard_path)
{
  FileContentBuffer buf(mpiContext);
  bool is_successful = buf.attach_file(shard_path);
  if (!is_successful)
    throw UniformAbortError("PseudoSpeciesAssembler::load_pseudo_file  Missing PP file " + shard_path + "\n");

  is_successful = buf.load_buffer();
  if (!is_successful)
    throw UniformAbortError("PseudoSpeciesAssembler::load_pseudo_file Unable to read PP file " + shard_path + "\n");

  xmlDocPtr m_xml_document = xmlReadMemory(buf.fileText(), buf.length, NULL, NULL, 0);

  if (m_xml_document == NULL)
  {
    xmlFreeDoc(m_xml_document);
    throw UniformAbortError("PseudoSpeciesAssembler::load_pseudo_file xml file " + shard_path + " is invalid");
  }
  xmlNodePtr cur = xmlDocGetRootElement(m_xml_document);
  if (cur == NULL)
  {
    xmlFreeDoc(m_xml_document);
    throw UniformAbortError("Empty document");
  }
  bool result_ok = put(cur);
  xmlFreeDoc(m_xml_document);
  return result_ok;
}

bool PseudoSpeciesAssembler::put(xmlNodePtr cur)
{
  std::vector<xmlNodePtr> semiLocalNodes;
  cur = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "header")
    {
      EffectiveCharge         = std::stoi(readAttrString(cur, "valence_electron_count"));
      ProtonCount = std::stoi(readAttrString(cur, "atomic-ordinal"));
    }
    else if (cname == "bin_counts")
    {
      shared_grid = buildGridFromXml(cur);
    }
    else if (cname == "L2")
    {
      buildLSquared(cur);
    }
    else if (cname == "channel_pots")
    {
      semiLocalNodes.push_back(cur);
    }
    else if (cname == "relative_expr")
    {
      emitLocalChannel(cur);
    }
    cur = cur->next;
  }
  if (semiLocalNodes.size())
  {
    if (!pp_nonlocal)
      pp_nonlocal = std::make_unique<PseudoCoreComponent>();
    if (pp_spin_orbit == 0)
      pp_spin_orbit = std::make_unique<SpinOrbitComponent>();
    if (pp_local)
    {
      for (int i = 0; i < semiLocalNodes.size(); i++)
        appendAngularChannel(semiLocalNodes[i]);
    }
    else
      buildChannelsAndLocal(semiLocalNodes);
  }
  if (pp_nonlocal)
  {
    ApplyQuadratureGrid(AngularQuad);
    run_log() << "    Non-relative_expr pseudopotential parameters" << std::endl;
    pp_nonlocal->print(run_log());
    run_log() << "    Maximum cutoff radius " << pp_nonlocal->CutoffRadius << std::endl;
  }
  return true;
}

void PseudoSpeciesAssembler::printPseudoTable()
{
  if (!mc_run_state.performs_output || !mc_run_state.ensemble_file_tag().empty())
    return;
  if (!outputControl.isEnabled(LogLevel::DEBUG))
    return;
  const std::string filename = ElementSymbol + ".pp.dat";
  std::ofstream dump_file(filename);
  if (!dump_file)
  {
    run_warning() << "Could not open pseudopotential table " << filename << '\n';
    return;
  }
  dump_file.setf(std::ios::scientific, std::ios::floatfield);
  dump_file.precision(12);
  int nl      = pp_nonlocal ? pp_nonlocal->radial_pots.size() : 0;
  WorkFloatType d  = 1.7e-2;
  WorkFloatType rt = 0.13 * d;
  if (nl)
  {
    dump_file << "#  MaxAngular = " << MaxAngular + 1 << " nonlocal L channels" << nl << std::endl;
    dump_file << "#  UnitFactors = Bohr Hartree " << std::endl;
    dump_file << "#  r  -r*V/zeff   Vnl ... " << std::endl;
    while (rt < 5)
    {
      dump_file << rt << std::setw(25) << pp_local->evaluateSpline(rt);
      for (int l = 0; l < nl; l++)
        dump_file << std::setw(25) << pp_nonlocal->radial_pots[l]->evaluateSpline(rt);
      dump_file << std::endl;
      rt += d;
    }
  }
  else
  {
    dump_file << "#  UnitFactors = Bohr Hartree " << std::endl;
    dump_file << "#  r  -r*V/zeff " << std::endl;
    while (rt < 5)
    {
      dump_file << rt << std::setw(25) << pp_local->evaluateSpline(rt) << std::endl;
      ;
      rt += d;
    }
  }
}

int FileContentBuffer::count_file_bytes(std::ifstream* f) const
{
  f->seekg(0, std::ios::end);
  int len = f->tellg();
  f->seekg(0, std::ios::beg);
  return len;
}

void PseudoSpeciesAssembler::ApplyQuadratureGrid(int rule_id)
{
  run_log() << "  SphereRule AngularQuad: " << rule_id << std::endl;
  SphereRule3D<WorkFloatType> angularQuadrature(rule_id);
  pp_nonlocal->sphere_xyz_m    = angularQuadrature.quad_points_m;
  pp_nonlocal->knot_weights_m = angularQuadrature.quad_weights_m;
  pp_nonlocal->resize_work_arrays(angularQuadrature.nk, NonlocalChannelCount, MaxAngular);
  if (pp_spin_orbit)
  {
    pp_spin_orbit->sphere_grid_xyz_m_    = angularQuadrature.quad_points_m;
    pp_spin_orbit->sphere_grid_weight_m_ = angularQuadrature.quad_weights_m;
    pp_spin_orbit->resize_work_arrays(angularQuadrature.nk, NumSpinOrbit, SpinQuad);
  }
}

}
