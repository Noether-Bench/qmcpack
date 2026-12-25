

#ifndef SIMLIB_ORBITALSET_SCANNER_H
#define SIMLIB_ORBITALSET_SCANNER_H

#include "SpatialSets/ParticleSystem.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "CoreData/AttributeCollection.h"
#include <stdexcept>

namespace simlib
{
class OrbitalSetScanner
{
public:
  using ParticlePool    = std::map<std::string, const std::unique_ptr<ParticleSystem>>;
  using OrbitalSetTable   = ORBITALSet::OrbitalByName;
  using WorkFloatType    = MCTraits::WorkFloatType;
  using ValueType   = MCTraits::ValueType;
  using OrbitalValues = OrbitalTypeTraits<ValueType>::OrbitalValues;
  using OrbitalGradients  = OrbitalTypeTraits<ValueType>::OrbitalGradients;
  using SecondDerivVector  = OrbitalTypeTraits<ValueType>::SecondDerivVector;

  WorkFloatType componentwise_abs(WorkFloatType s) { return std::fabs(s); }
  template<typename T>
  std::complex<T> componentwise_abs(std::complex<T>& s)
  { return std::complex<T>(componentwise_abs(s.real()), componentwise_abs(s.imag())); }
  template<typename T>
  FixedVector<T, CORE_DIM> componentwise_abs(FixedVector<T, CORE_DIM>& s)
  { return FixedVector<T, CORE_DIM>(componentwise_abs(s[0]), componentwise_abs(s[1]), componentwise_abs(s[2])); }

  const OrbitalSetTable& orbitalsets;
  ParticleSystem& target;
  const ParticlePool& particle_pool_;
  ParticleSystem* ion_pset_ptr;

  OrbitalSetScanner(const OrbitalSetTable& orbitalsets_in, ParticleSystem& targetParticle, const ParticlePool& walker_particle_sets)
      : orbitalsets(orbitalsets_in), target(targetParticle), particle_pool_(walker_particle_sets), ion_pset_ptr(0) {};

  void put(xmlNodePtr cur)
  {
    run_log() << "Entering the SPO set scanner!" << std::endl;
    std::string sourceParticle("nuclei0");
    CoreAttributeSet xml_option_set;
    xml_option_set.add(sourceParticle, "emitter");
    xml_option_set.put(cur);
    auto pit(particle_pool_.find(sourceParticle));
    if (pit == particle_pool_.end())
      run_log() << "Source particle set not found. Can not be used as reference point." << std::endl;
    else
      ion_pset_ptr = pit->second.get();

    xmlNodePtr saved_xml_node = cur;
    for (const auto& [name, orbitalset] : orbitalsets)
    {
      run_log() << "  Processing SPO " << orbitalset->displayName() << std::endl;
      cur = saved_xml_node->children;
      while (cur != NULL)
      {
        std::string node_label("no name");
        CoreAttributeSet xml_option_set;
        xml_option_set.add(node_label, "name");
        xml_option_set.put(cur);
        std::string cname(lowerTagName(cur));
        std::string prefix(orbitalset->displayName() + "_" + cname + "_" + node_label);
        if (!(cname == "path")) {
          if (cname != "text" && cname != "comment")
            run_log() << "    Unknown type of scanning " << cname << std::endl;
        } else {
          run_log() << "    Scanning a " << cname << " called " << node_label << " and writing to "
                    << prefix + "_v/g/l/print_report.dat" << std::endl;
          auto spo = orbitalset->makeReplica();
          sweep_path(cur, *spo, prefix);
        }
        cur = cur->next;
      }
    }
    run_log() << "Exiting the SPO set scanner!" << std::endl << std::endl;
  }

  void sweep_path(xmlNodePtr cur, ORBITALSet& orbitalset, std::string prefix)
  {
    std::string file_name;
    file_name = prefix + "_v.dat";
    std::ofstream value_dump_file(file_name.c_str());
    file_name = prefix + "_g.dat";
    std::ofstream grad_stream(file_name.c_str());
    file_name = prefix + "_l.dat";
    std::ofstream laplacian_stream(file_name.c_str());
    file_name = prefix + "_report.dat";
    std::ofstream report_stream(file_name.c_str());
    if (!value_dump_file || !grad_stream || !laplacian_stream || !report_stream)
      throw std::runtime_error("OrbitalSetScanner: unable to open scan output files for " + prefix);

    int scan_point_total(2);
    int start_atom(-1);
    int end_atom(-1);
    FixedVector<double, CORE_DIM> start_pos(0.0, 0.0, 0.0);
    FixedVector<double, CORE_DIM> end_pos(0.0, 0.0, 0.0);

    CoreAttributeSet xml_option_set;
    xml_option_set.add(scan_point_total, "scan_point_total");
    xml_option_set.add(start_atom, "start_atom");
    xml_option_set.add(end_atom, "end_atom");
    xml_option_set.add(start_pos, "start_pos");
    xml_option_set.add(end_pos, "end_pos");
    xml_option_set.put(cur);

    if (scan_point_total < 2)
      scan_point_total = 2;
    if (ion_pset_ptr)
    {
      if (start_atom >= 0 && start_atom < ion_pset_ptr->R.size())
        start_pos = ion_pset_ptr->R[start_atom];
      if (end_atom >= 0 && end_atom < ion_pset_ptr->R.size())
        end_pos = ion_pset_ptr->R[end_atom];
    }

    OrbitalValues ORBITAL_value, ORBITAL_laplacian, ORBITAL_value_mean, ORBITAL_laplacian_mean;
    OrbitalGradients ORBITAL_grad, ORBITAL_grad_mean;
    int ScanOrbitalCount(orbitalset.size());
    ORBITAL_value.resize(ScanOrbitalCount);
    ORBITAL_grad.resize(ScanOrbitalCount);
    ORBITAL_laplacian.resize(ScanOrbitalCount);
    ORBITAL_value_mean.resize(ScanOrbitalCount);
    ORBITAL_grad_mean.resize(ScanOrbitalCount);
    ORBITAL_laplacian_mean.resize(ScanOrbitalCount);
    ORBITAL_value_mean      = 0.0;
    ORBITAL_grad_mean      = 0.0;
    ORBITAL_laplacian_mean      = 0.0;
    double NodeSpacing   = 1.0 / (scan_point_total - 1);
    int elec_tally = target.R.size();
    auto stashed_coords   = target.R;
    ParticleSystem::ParticlePoint origin_pos(0.0, 0.0, 0.0);
    for (int knot_index = 0, ind = 0; knot_index < scan_point_total; knot_index++, ind++)
    {
      if (ind == elec_tally)
        ind = 0;
      target.R[ind][0] = (end_pos[0] - start_pos[0]) * NodeSpacing * knot_index + start_pos[0];
      target.R[ind][1] = (end_pos[1] - start_pos[1]) * NodeSpacing * knot_index + start_pos[1];
      target.R[ind][2] = (end_pos[2] - start_pos[2]) * NodeSpacing * knot_index + start_pos[2];
      target.proposeMove(ind, origin_pos);
      orbitalset.evaluateVdl(target, ind, ORBITAL_value, ORBITAL_grad, ORBITAL_laplacian);
      std::ostringstream o;
      o << "x_y_z  " << std::fixed << std::setprecision(7) << target.R[ind][0] << " " << target.R[ind][1] << " "
        << target.R[ind][2];
      value_dump_file << o.str() << " : " << std::scientific << std::setprecision(12);
      grad_stream << o.str() << " : " << std::scientific << std::setprecision(12);
      laplacian_stream << o.str() << " : " << std::scientific << std::setprecision(12);
      for (int orbital_index = 0; orbital_index < ScanOrbitalCount; orbital_index++)
      {
        ORBITAL_value_mean[orbital_index] += componentwise_abs(ORBITAL_value[orbital_index]);
        ORBITAL_grad_mean[orbital_index] += componentwise_abs(ORBITAL_grad[orbital_index]);
        ORBITAL_laplacian_mean[orbital_index] += componentwise_abs(ORBITAL_laplacian[orbital_index]);
        value_dump_file << ORBITAL_value[orbital_index] << "  ";
        grad_stream << ORBITAL_grad[orbital_index][0] << "  " << ORBITAL_grad[orbital_index][1] << "  " << ORBITAL_grad[orbital_index][2] << "  ";
        laplacian_stream << ORBITAL_laplacian[orbital_index] << "  ";
      }
      value_dump_file << std::endl;
      grad_stream << std::endl;
      laplacian_stream << std::endl;
    }
    target.R = stashed_coords;
    target.update();
#ifdef MC_COMPLEX
    report_stream << "#   Report: Orb   Value_avg I/R  Gradients_avg  Laplacian_avg" << std::endl;
#else
    report_stream << "#   Report: Orb   Value_avg   Gradients_avg   Laplacian_avg" << std::endl;
#endif
    for (int orbital_index = 0; orbital_index < ScanOrbitalCount; orbital_index++)
      report_stream << "\t" << orbital_index << "    " << std::scientific
                    << ORBITAL_value_mean[orbital_index] * static_cast<WorkFloatType>(1.0 / scan_point_total) << "   "
#ifdef MC_COMPLEX
                    << ORBITAL_value_mean[orbital_index].imag() / ORBITAL_value_mean[orbital_index].real() << "   "
#endif
                    << ORBITAL_grad_mean[orbital_index][0] * static_cast<WorkFloatType>(1.0 / scan_point_total) << "   "
                    << ORBITAL_grad_mean[orbital_index][1] * static_cast<WorkFloatType>(1.0 / scan_point_total) << "   "
                    << ORBITAL_grad_mean[orbital_index][2] * static_cast<WorkFloatType>(1.0 / scan_point_total) << "   "
                    << ORBITAL_laplacian_mean[orbital_index] * static_cast<WorkFloatType>(1.0 / scan_point_total) << std::fixed << std::endl;
    value_dump_file.close();
    grad_stream.close();
    laplacian_stream.close();
    report_stream.close();
  }
};
}

#endif
