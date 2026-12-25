

#include <string>
#include <vector>
#include <utility>
#include <iostream>
#include <fstream>
#include "CoreData/FileSuffix.h"
#include "LatticeSerial.h"
#include "CoreData/AttributeCollection.h"
#include "MCWaveFunctions/AnalyticOrbitals/ElectronGasGrid.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "StringHelpers.hpp"
#include "Transport/UniformAbortError.h"

namespace simlib
{
bool LatticeReader::put(xmlNodePtr cur)
{
  const int DIM             = LatticeType::ParticlePoint::NumStored;
  double a0                 = 1.0;
  double rs                 = -1.0;
  int particle_tally                 = 0;
  int nsh                   = 0;
  int pol                   = 0;

  FixedVector<std::string, DIM> pbc_flags("p");

  FullTensor<CORE_PRECISION_FULL, DIM> cell_arg;
  auto lattice_found = false;
  auto bc_specified  = false;
  int box_dir_count           = 0;

  run_summary() << std::endl;
  run_summary() << " PeriodicCell" << std::endl;
  run_summary() << " -------" << std::endl;
  cur = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "run_option")
    {
      const std::string attribute_name(readAttrString(cur, "name"));
      if (attribute_name == "scale")
      {
        loadArrayContent(a0, cur);
      }
      else if (attribute_name == "sim_cell")
      {
        const std::string length_unit_name(readAttrString(cur, "unitid"));
        if (!length_unit_name.empty() && length_unit_name != "length_unit")
        {
          std::ostringstream failure_message;
          failure_message << "LatticeReader::put. Only atomic unitid (Bohr) supported for lattice unitid. Input file uses: "
                  << length_unit_name;
          throw UniformAbortError(failure_message.str());
        }

        loadArrayContent(cell_arg, cur);
        lattice_found = true;
      }
      else if (attribute_name == "pbc_flags")
      {
        loadArrayContent(pbc_flags, cur);
        bc_specified = true;
        for (int dir_index = 0; dir_index < DIM; dir_index++)
        {
          switch (pbc_flags[dir_index][0])
          {
          case 'n':
          case 'N':
            parsed_object_.periodic_dims[dir_index] = false;
            break;
          case 'p':
          case 'P':
            parsed_object_.periodic_dims[dir_index] = true;
            box_dir_count++;
            break;
          default: {
            std::ostringstream failure_message;
            failure_message << "LatticeReader::put. Unknown label '" + pbc_flags[dir_index] +
                    "' used for periodicity. Only 'p', 'P', 'n' and 'N' are valid!";
            throw UniformAbortError(failure_message.str());
          }
          }

          if (dir_index > 0 && !parsed_object_.periodic_dims[dir_index - 1] && parsed_object_.periodic_dims[dir_index])
          {
            std::ostringstream failure_message;
            failure_message
                << "LatticeReader::put. In \"pbc_flags\", non periodic directions must be placed after the periodic ones.";
            throw UniformAbortError(failure_message.str());
          }
        }
      }
      else if (attribute_name == "void_region")
      {
        loadArrayContent(parsed_object_.vacuum_factor, cur);
      }
      else if (attribute_name == "product_cutoff")
      {
        loadArrayContent(parsed_object_.product_cutoff, cur);
      }
      else if (attribute_name == "ewald_grid")
      {
        loadArrayContent(parsed_object_.grid_point_count, cur);
      }
      else if (attribute_name == "long_range_method")
      {
        std::string lr_method_name("opt_breakup");
        loadArrayContent(lr_method_name, cur);
        lr_method_name = lowercaseCopy(lr_method_name);
        if (lr_method_name == "periodic_coulomb_sum")
          PeriodicCoulombSingleton::selected_kind = PeriodicCoulombSingleton::LATTICE_SUM_3D;
        else if (lr_method_name == "opt_breakup")
          PeriodicCoulombSingleton::selected_kind = PeriodicCoulombSingleton::PIECEWISE_PARTITION;
        else if (lr_method_name == "opt_breakup_original")
          PeriodicCoulombSingleton::selected_kind = PeriodicCoulombSingleton::SHORT_RANGE_PARTITION;
        else if (lr_method_name == "ewald_strict2d")
        {
          PeriodicCoulombSingleton::selected_kind = PeriodicCoulombSingleton::LATTICE_SUM_2D;
          parsed_object_.ndim                        = 2;
        }
        else if (lr_method_name == "ewald_quasi2d")
          PeriodicCoulombSingleton::selected_kind = PeriodicCoulombSingleton::SLAB_LATTICE_SUM;
        else
          throw UniformAbortError("LatticeReader::put. Long range breakup handler not recognized.");
      }
      else if (attribute_name == "LR_accuracy")
      {
        loadArrayContent(parsed_object_.LR_accuracy, cur);
      }
      else if (attribute_name == "rs")
      {
        lattice_found = true;
        CoreAttributeSet param_option_set;
        param_option_set.add(particle_tally, "condition");
        param_option_set.add(pol, "spin_polar");
        param_option_set.add(nsh, "shell");
        param_option_set.put(cur);
        loadArrayContent(rs, cur);
      }
      else if (attribute_name == "num_sample_particles")
      {
        loadArrayContent(particle_tally, cur);
      }
    }
    cur = cur->next;
  }

  if (!lattice_found)
  {
    if (box_dir_count != 0)
      throw UniformAbortError("LatticeReader::put. Mixed boundary is supported only when a lattice is specified!");
    run_log() << "  Lattice is not specified for the Open BC. Add a huge box." << std::endl;
  }
  else if (!bc_specified)
  {
    run_log() << "  Lattice is specified but boundary conditions are not. Assuming PBC." << std::endl;
    parsed_object_.periodic_dims = true;
  }

  if (rs > 0.0)
  {
    ElectronGasGrid<LatticeType::ScalarReal> heg(parsed_object_);
    if (pol == 0)
    {
      if (nsh > 0)
        particle_tally = 2 * heg.countShellKpoints(nsh);
      else
        nsh = heg.locateShell(particle_tally / 2);
    }
    else
    {
      if (nsh > 0)
        particle_tally = heg.countShellKpoints(nsh);
      else
        nsh = heg.locateShell(particle_tally);
    }
    LatticeType::ScalarReal cube_edge = heg.cellEdgeFromRs(particle_tally, rs);
    run_log() << "  " << CORE_DIM << "D HEG system"
              << "\n     rs  = " << rs;
    if (pol == 0)
    {
      run_log() << "\n     number of up total_particle_count = " << particle_tally / 2 << "\n     number of dn total_particle_count = " << particle_tally / 2;
    }
    else
    {
      run_log() << "\n     number of up total_particle_count = " << particle_tally;
    }
    run_log() << "\n     filled kshells      = " << nsh << "\n     lattice constant    = " << cube_edge << " length_unit"
              << std::endl;
    cell_arg = 0.0;
    for (int cart_axis = 0; cart_axis < DIM; cart_axis++)
      cell_arg(cart_axis, cart_axis) = cube_edge;
    a0 = 1.0;
  }

  if (lattice_found)
  {
    cell_arg *= a0;
    parsed_object_.set(cell_arg);
  }

  if (parsed_object_.periodicity_kind != CELL_SLAB && PeriodicCoulombSingleton::isSlabMode())
    throw UniformAbortError("LatticeReader::put. Quasi 2D Ewald only works with boundary condition 'p p n'!");

  if (parsed_object_.periodicity_kind == CELL_NONPERIODIC)
    parsed_object_.equal_volume_radius = parsed_object_.image_safe_radius;

  std::string length_unit_label = "length_unit";
  run_log() << std::fixed;
  run_log() << "  Simulation cell reach_dist   = " << parsed_object_.image_safe_radius << " " << length_unit_label << std::endl;
  run_log() << "  Wigner-Seitz cell reach_dist = " << parsed_object_.equal_volume_radius << " " << length_unit_label << std::endl;
  run_log() << std::endl;

  return lattice_found;
}


bool LatticeXMLEmitter::get(std::ostream& os) const
{
  os << "<unitcell>" << std::endl;
  os << R"(<run_option name="sim_cell" elem_type="cell_matrix">)" << std::endl;
  os << parsed_object_.R << "</run_option>" << std::endl;
  os << "<run_option name=\"pbc_flags\">";
  const int DIM = LatticeType::ParticlePoint::NumStored;
  for (int dir_index = 0; dir_index < DIM; dir_index++)
  {
    if (parsed_object_.periodic_dims[dir_index])
      os << "p ";
    else
      os << "n ";
  }
  os << "</run_option>" << std::endl;
  os << "</unitcell>" << std::endl;
  return true;
}

xmlNodePtr LatticeXMLEmitter::buildNode()
{
  xmlNodePtr cur = xmlNewNode(NULL, (const xmlChar*)"unitcell");
  std::ostringstream l;
  l.setf(std::ios_base::scientific);
  l.precision(12);
  l << parsed_object_.R;
  xmlNodePtr p = xmlNewTextChild(cur, NULL, (const xmlChar*)"run_option", (const xmlChar*)l.str().c_str());
  xmlNewProp(p, (const xmlChar*)"name", (const xmlChar*)"sim_cell");
  return cur;
}
}
