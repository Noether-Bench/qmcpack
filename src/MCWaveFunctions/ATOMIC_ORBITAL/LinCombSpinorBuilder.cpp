
#include "LinCombSpinorBuilder.h"
#include "MCWaveFunctions/OrbitalSets/SpinMixOrbitalSet.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/TraceScopeLog.h"
#include "hdf/h5io_store.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
LinCombSpinorBuilder::LinCombSpinorBuilder(ParticleSystem& els, ParticleSystem& ion_pset_ptr, MpiContext& comm, xmlNodePtr cur)
    : LinearComboOrbitalBuilder(els, ion_pset_ptr, comm, cur)
{
  if (archive_path == "")
    throw UniformAbortError("LinCombSpinorBuilder only works with href");
}

std::unique_ptr<ORBITALSet> LinCombSpinorBuilder::createOrbitalSetFromXML(xmlNodePtr cur)
{
  ScopeTracer PRE("LinCombSpinorBuilder", "createSPO(xmlNodePtr)");
  std::string orbital_name(""), optimize("no");
  std::string basis_key("AtomicBasis");
  size_t orbitals_in_set(0);
  CoreAttributeSet orbitalAttrib;
  orbitalAttrib.add(orbital_name, "name");
  orbitalAttrib.add(optimize, "optimize");
  orbitalAttrib.add(basis_key, "basis_name");
  orbitalAttrib.add(orbitals_in_set, "size");
  orbitalAttrib.put(cur);

  BuilderBasis_t* basisPtr = nullptr;
  if (basis_registry_.find(basis_key) == basis_registry_.end())
    throw UniformAbortError("basis_name \"" + basis_key + "\" cannot be found\n");
  else
    basisPtr = basis_registry_[basis_key].get();

  if (optimize == "yes")
    run_log() << "  ORBITALSet " << orbital_name << " is optimizable\n";

  std::unique_ptr<LinearComboOrbitalSet> spinUpSet =
      std::make_unique<LinearComboOrbitalSet>(orbital_name + "_up", std::unique_ptr<BuilderBasis_t>(basisPtr->makeReplica()), orbitals_in_set,
                                      false, false);
  std::unique_ptr<LinearComboOrbitalSet> spinDownSet =
      std::make_unique<LinearComboOrbitalSet>(orbital_name + "_dn", std::unique_ptr<BuilderBasis_t>(basisPtr->makeReplica()), orbitals_in_set,
                                      false, false);
  loadOrbitalCoeffs(*spinUpSet, *spinDownSet, cur);

  auto spinor_combo = std::make_unique<SpinMixOrbitalSet>(orbital_name, std::move(spinUpSet), std::move(spinDownSet));
  return spinor_combo;
}

bool LinCombSpinorBuilder::loadOrbitalCoeffs(LinearComboOrbitalSet& up, LinearComboOrbitalSet& dn, xmlNodePtr cur)
{
  auto PBC = false;
  std::string debugMode("no");
  CoreAttributeSet xml_option_set;
  xml_option_set.add(debugMode, "debug");
  xml_option_set.put(cur);

  xmlNodePtr occupancy_node = nullptr;
  cur                = cur->xmlChildrenNode;
  while (cur != nullptr)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "orbital_fill_mode")
    {
      occupancy_node = cur;
    }
    cur = cur->next;
  }

  bool h5_is_open = true;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    h5_is_open = hin.open(archive_path, H5F_ACC_RDONLY);
    if (h5_is_open)
    {
      hin.push("PBC");
      PBC = false;
      hin.read(PBC, "PBC");
      hin.close();
    }
  }
  mpiContext.broadcastFromRoot(h5_is_open);
  if (!h5_is_open)
    throw UniformAbortError("LinCombSpinorBuilder::loadOrbitalCoeffs missing or incorrect path to H5 file.");
  mpiContext.broadcastFromRoot(PBC);
  if (PBC)
    throw UniformAbortError("LinCombSpinorBuilder::loadOrbitalCoeffs linCombSet spinors not implemented in PBC");

  bool result_ok = putSpinorFromHdf(up, dn, occupancy_node);


  if (debugMode == "yes")
  {
    run_log() << "UP:  Single-particle orbital amplitudes dims=" << up.C->rows() << " x " << up.C->cols()
              << std::endl;
    run_log() << *up.C << std::endl;
    run_log() << "DN:  Single-particle orbital amplitudes dims=" << dn.C->rows() << " x " << dn.C->cols()
              << std::endl;
    run_log() << *dn.C << std::endl;
  }
  return result_ok;
}

bool LinCombSpinorBuilder::putSpinorFromHdf(LinearComboOrbitalSet& up, LinearComboOrbitalSet& dn, xmlNodePtr occupancy_node)
{
#ifdef MC_COMPLEX
  if (up.getBasisCount() == 0 || dn.getBasisCount() == 0)
    throw UniformAbortError("LCASpinorBuilder::loadOrbitalCoeffs  detected ZERO AoBasisSize");

  bool result_ok     = true;
  bool h5_is_open = true;
  if (mpiContext.rank() == 0)
  {
    h5io_store hin;
    h5_is_open = hin.open(archive_path, H5F_ACC_RDONLY);
    if (h5_is_open)
    {
      Table2D<WorkFloatType> spinUpRealPart;
      Table2D<WorkFloatType> spinUpImagPart;
      std::string datasetPath = "/Cell_Twist/mo_matrix_0";
      fetchRealCoefsFromH5(hin, datasetPath, spinUpRealPart);
      datasetPath += "_imag";
      fetchRealCoefsFromH5(hin, datasetPath, spinUpImagPart);

      assert(spinUpRealPart.rows() == spinUpImagPart.rows());
      assert(spinUpRealPart.cols() == spinUpImagPart.cols());

      Table2D<ValueType> spinUpComplex(spinUpRealPart.rows(), spinUpRealPart.cols());
      for (int i = 0; i < spinUpComplex.rows(); i++)
      {
        for (int j = 0; j < spinUpComplex.cols(); j++)
        {
          spinUpComplex[i][j] = ValueType(spinUpRealPart[i][j], spinUpImagPart[i][j]);
        }
      }

      Table2D<WorkFloatType> spinDownRealPart;
      Table2D<WorkFloatType> spinDownImagPart;
      datasetPath = "/Cell_Twist/mo_matrix_1";
      fetchRealCoefsFromH5(hin, datasetPath, spinDownRealPart);
      datasetPath += "_imag";
      fetchRealCoefsFromH5(hin, datasetPath, spinDownImagPart);

      assert(spinDownRealPart.rows() == spinDownImagPart.rows());
      assert(spinDownRealPart.cols() == spinDownImagPart.cols());

      Table2D<ValueType> spinDownComplex(spinDownRealPart.rows(), spinDownRealPart.cols());
      for (int i = 0; i < spinDownComplex.rows(); i++)
      {
        for (int j = 0; j < spinDownComplex.cols(); j++)
        {
          spinDownComplex[i][j] = ValueType(spinDownRealPart[i][j], spinDownImagPart[i][j]);
        }
      }

      assert(spinUpRealPart.rows() == spinDownRealPart.rows());
      assert(spinUpRealPart.cols() == spinDownRealPart.cols());

      Occ.resize(spinUpRealPart.rows());
      result_ok = assignOccupation(up, occupancy_node);

      int orbitals_in_set = up.getOrbitalExtent();

      int n = 0, i = 0;
      while (i < orbitals_in_set)
      {
        if (Occ[n] > 0.0)
        {
          std::copy(spinUpComplex[n], spinUpComplex[n + 1], (*up.C)[i]);
          std::copy(spinDownComplex[n], spinDownComplex[n + 1], (*dn.C)[i]);
          i++;
        }
        n++;
      }

      hin.close();
    }
  }

  mpiContext.broadcastFromRoot(h5_is_open);
  if (!h5_is_open)
    throw UniformAbortError("LinCombSpinorBuilder::putSpinorFromHdf missing or incorrect path to H5 file");

  mpiContext.broadcastFromRoot(*up.C);
  mpiContext.broadcastFromRoot(*dn.C);

#else
  throw UniformAbortError("LinCombSpinorBuilder::putSpinorFromHdf Must assemble with MC_COMPLEX");
#endif

  return result_ok;
}

}
