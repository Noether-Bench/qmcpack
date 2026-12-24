

#include "TabulatedPotential.h"
#include "CoreData/AttributeCollection.h"
#include <stdexcept>


namespace simlib
{
TabulatedPotential::TabulatedPotential(ParticleSystem& P) : ps_(P)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  oneBodyParticleClass(P);
}

bool TabulatedPotential::put(xmlNodePtr cur)
{
  using std::sqrt;


  CoreAttributeSet attrib;


  UniformAxis bin_counts;
  bin_counts.start = -2.0;
  bin_counts.end   = 2.0;
  bin_counts.num   = 11;
  BoundarySpec_d BC;
  BC.left_kind = ZERO_CURVATURE;
  BC.rBoundCode = ZERO_CURVATURE;
  std::string file_name;
  std::string hdf_dataset_path;
  bool pbc;

  attrib.add(bin_counts.start, "start");
  attrib.add(bin_counts.end, "end");
  attrib.add(bin_counts.num, "num");
  attrib.add(file_name, "file_name");
  attrib.add(hdf_dataset_path, "hdf_dataset_path");
  attrib.add(pbc, "pbc");
  attrib.put(cur);

  double delta = (bin_counts.end - bin_counts.start) / (bin_counts.num - 1);


  if (pbc)
  {
    BC.left_kind = CYCLIC;
    BC.rBoundCode = CYCLIC;
    delta    = (bin_counts.end - bin_counts.start) / (bin_counts.num);
  }

  NdArray<double, 3> data(bin_counts.num, bin_counts.num, bin_counts.num);

  h5io_store hin;
  if (!hin.open(file_name, H5F_ACC_RDONLY))
    throw std::runtime_error("Failed to open HDF5 file: " + file_name + ".");

  run_log() << "    ==============================\n"
            << "    Information of bin_counts:\n"
            << "    Grid start: " << bin_counts.start << std::endl
            << "    Grid end: " << bin_counts.end << std::endl
            << "    Grid num: " << bin_counts.num << std::endl
            << "    Grid delta: " << delta << std::endl
            << "    Grid file_name: " << file_name << std::endl
            << "    Grid hdf_dataset_path: " << hdf_dataset_path << std::endl
            << "    Periodic: " << pbc << std::endl
            << "    ==============================\n";

  hin.read(data, hdf_dataset_path);

  spline_data_.reset(make_uniform_3d_d(bin_counts, bin_counts, bin_counts, BC, BC, BC, data.data()), release_spline_any);

  return true;
}


bool TabulatedPotential::get(std::ostream& os) const
{
  os << "External grid potential" << std::endl;
  return true;
}


std::unique_ptr<HamiltonianTerm> TabulatedPotential::makeReplica(ParticleSystem& P) const
{
  return std::make_unique<TabulatedPotential>(*this);
}


TabulatedPotential::Result_t TabulatedPotential::tally_walker_energies(ParticleSystem& P)
{
    stored_value_ = 0.0;
    for (int i = 0; i < P.particleCount(); ++i)
    {
      PointVec r = P.R[i];
      P.cellLattice().minImageWrap(r);
      double val = 0.0;
      eval_UniformSpline_3d_d(spline_data_.get(), r[0], r[1], r[2], &val);

      stored_value_ += val;
    }
  return stored_value_;
}


}
