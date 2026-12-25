

#include "AtomCenteredSplines.h"
#include "hdf/h5io_store.h"
#include "spline_kernels/SplineTableIO.h"
#include "Transport/MpiContext.h"

namespace simlib
{
template<typename ST>
void CenterSplineBlock<ST>::gather_block_data(MpiContext& comm, const std::vector<int>& offset)
{ SplineTableIO<ST>::collectVarToRoot(*SplineStore, NbAligned, offset, comm); }

template<typename ST>
bool CenterSplineBlock<ST>::load_block_splines(h5io_store& h5f)
{
  int lmax_read = 0, spline_npoints_in = 0;
  ST spline_radius_in;
  if (!h5f.loadValue(lmax_read, "angular_max") || lmax_read != max_l)
    return false;
  if (!h5f.loadValue(spline_radius_in, "spline_radius") || spline_radius_in != spline_radius)
    return false;
  if (!h5f.loadValue(spline_npoints_in, "spline_npoints") || spline_npoints_in != spline_npoints)
    return false;
  return SplineTableIO<ST>::read(*SplineStore, h5f);
}

template<typename ST>
bool CenterSplineBlock<ST>::save_block_splines(h5io_store& h5f)
{
  bool result_ok = true;
  result_ok      = result_ok && h5f.storeValue(spline_radius, "spline_radius");
  result_ok      = result_ok && h5f.storeValue(spline_npoints, "spline_npoints");
  result_ok      = result_ok && h5f.storeValue(max_l, "angular_max");
  result_ok      = result_ok && h5f.storeValue(site_pos, "position");
  return result_ok && SplineTableIO<ST>::write(*SplineStore, h5f);
}

template<typename ST>
void AtomCenteredSplines<ST>::gather_center_tables(MpiContext& comm, const std::vector<int>& offset)
{
  if (comm.size() == 1)
    return;
  for (int ic = 0; ic < CenterBlocks.size(); ic++)
    CenterBlocks[ic].gather_block_data(comm, offset);
}

template<typename ST>
bool AtomCenteredSplines<ST>::load_center_splines(h5io_store& h5f)
{
  bool result_ok = true;
  size_t center_total;

  try
  {
    h5f.push("atomic_centers", false);
  }
  catch (...)
  {
    result_ok = false;
  }
  result_ok = result_ok && h5f.loadValue(center_total, "number_of_centers");
  if (!result_ok)
    return result_ok;
  if (center_total != CenterBlocks.size())
    result_ok = false;
  for (int ic = 0; ic < CenterBlocks.size(); ic++)
  {
    std::ostringstream hdf_group_key;
    hdf_group_key << "box_midpoint_" << ic;
    try
    {
      h5f.push(hdf_group_key.str().c_str(), false);
    }
    catch (...)
    {
      result_ok = false;
    }
    result_ok = result_ok && CenterBlocks[ic].load_block_splines(h5f);
    h5f.pop();
  }
  h5f.pop();
  return result_ok;
}

template<typename ST>
bool AtomCenteredSplines<ST>::save_center_splines(h5io_store& h5f)
{
  bool result_ok = true;
  int center_total  = CenterBlocks.size();
  try
  {
    h5f.push("atomic_centers", true);
  }
  catch (...)
  {
    result_ok = false;
  }
  result_ok = result_ok && h5f.storeValue(center_total, "number_of_centers");
  for (int ic = 0; ic < CenterBlocks.size(); ic++)
  {
    std::ostringstream hdf_group_key;
    hdf_group_key << "box_midpoint_" << ic;
    try
    {
      h5f.push(hdf_group_key.str().c_str(), true);
    }
    catch (...)
    {
      result_ok = false;
    }
    result_ok = result_ok && CenterBlocks[ic].save_block_splines(h5f);
    h5f.pop();
  }
  h5f.pop();
  return result_ok;
}

template<typename ST>
void CenterSplineBlock<ST>::bcast_block_data(MpiContext& comm)
{ SplineTableIO<ST>::broadcastFromRoot(*SplineStore, comm); }

template<typename ST>
void AtomCenteredSplines<ST>::bcast_center_tables(MpiContext& comm)
{
  for (int ic = 0; ic < CenterBlocks.size(); ic++)
    CenterBlocks[ic].bcast_block_data(comm);
}

template class CenterSplineBlock<float>;
template class CenterSplineBlock<double>;
template class AtomCenteredSplines<float>;
template class AtomCenteredSplines<double>;
}
