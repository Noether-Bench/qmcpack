

#ifndef SIMLIB_WALKERTRACEBUFFER_H
#define SIMLIB_WALKERTRACEBUFFER_H


#include <ConfigDefs.h>
#include <unordered_set>
#include "CoreContainers/CoreArray.h"
#include "hdf/h5io_store.h"
#include "MiscTools/TimerRegistry.h"

namespace simlib
{

struct WTrace
{
  using Int  = long;
  using WorkFloat = CORE_PRECISION_FULL;
  using ComplexValue = std::complex<WorkFloat>;
#ifndef MC_COMPLEX
  using WfnScalar = WorkFloat;
#else
  using WfnScalar = ComplexValue;
#endif
};


struct WalkerFieldLayout
{
  std::string name;
  enum
  {
    D0 = 0,
    D1,
    D2,
    D3,
    MAX_DIMS
  };
  size_t num_dims;
  size_t size;
  size_t element_size;
  FixedVector<size_t, MAX_DIMS> dataset_extent;
  size_t column_start;
  size_t column_end;

  WalkerFieldLayout(const std::string& tally_label_,
                     size_t element_size_,
                     size_t pool_start_,
                     size_t n1 = 1,
                     size_t n2 = 0,
                     size_t n3 = 0,
                     size_t n4 = 0)
  {
    name         = tally_label_;
    element_size    = element_size_;
    column_start = pool_start_;
    dataset_extent[D0]    = n1;
    dataset_extent[D1]    = n2;
    dataset_extent[D2]    = n3;
    dataset_extent[D3]    = n4;

    num_dims = 0;
    size      = 1;
    for (size_t d = 0; d < MAX_DIMS; ++d)
      if (dataset_extent[d] > 0)
      {
        num_dims++;
        size *= dataset_extent[d];
      }
    column_end = column_start + size * element_size;
  }
};


template<typename T>
class WalkerTraceBuffer
{
public:
  std::string label;
  bool layout_pending;
  hsize_t hdf_row_cursor;

private:
  static constexpr std::string_view estimator_name_{"WalkerTraceBuffer"};
  enum StopWatch
  {
    GATHER = 0,
    COPY_ROW_FROM,
    SAVE,
    RESIZE_ROWS,
    APPEND_EMPTY_ROW
  };
  static constexpr std::array<std::string_view, 5> timer_labels_{"merge_tallies", "add_row", "write", "reset", "make_new_row"};
  static TimerLabelList_t<StopWatch> build_timer_names(const std::string_view& buffer_label)
  {
    TimerLabelList_t<StopWatch> timer_entries;
    using namespace std::string_literals;
    std::string prefix{"WalkerLog:"s + std::string{buffer_label} + "::"s};
    for (std::size_t i = 0; i < timer_labels_.size(); ++i)
      timer_entries.push_back({static_cast<StopWatch>(i), prefix + std::string{timer_labels_[i]}});
    return timer_entries;
  }
  TimerGroup_t walker_trace_buffer_timers_;

  size_t quantity_column;
  std::vector<WalkerFieldLayout> field_layouts;
  size_t walker_row_width;
  NdArray<T, 2> buffer;

public:
  WalkerTraceBuffer();
  WalkerTraceBuffer(const WalkerTraceBuffer& other)       = default;
  WalkerTraceBuffer(WalkerTraceBuffer&& other)            = default;
  WalkerTraceBuffer& operator=(WalkerTraceBuffer&& other) = default;

  inline void clearRows() { buffer.resize(0, buffer.size(1)); }

  inline bool hasSameColumns(const WalkerTraceBuffer<T>& ref) { return buffer.size(1) == ref.buffer.size(1); }

  inline void finishRecord()
  {
    if (quantity_column != field_layouts.size())
      throw std::runtime_error(
          "WalkerTraceBuffer quantity_column has not been moved through all quantities prior during merge_tallies() call.");
    layout_pending  = false;
    quantity_column = 0;
  }

  inline size_t row_total() { return buffer.size(0); }

  inline size_t column_total() { return buffer.size(1); }

  void merge_tallies(const std::string& name, const T& value);

  template<unsigned D>
  void merge_tallies(const std::string& name, NdArray<T, D> arr);

  template<unsigned D>
  void merge_tallies(const std::string& name, NdArray<std::complex<T>, D> arr);

  void copyRowFrom(WalkerTraceBuffer<T> other, size_t i);

  void dumpStatsOverview(std::string pad = "  ");

  void declareHdfLayout(h5io_store& f);

  void saveToHdf(h5io_store& f);

  void saveToHdf(h5io_store& f, hsize_t& dataset_offset);

private:
  void setRowWidth(size_t row_width);

  void appendEmptyRow();
};

extern template class WalkerTraceBuffer<WTrace::Int>;
extern template class WalkerTraceBuffer<WTrace::WorkFloat>;
extern template void WalkerTraceBuffer<WTrace::Int>::merge_tallies<2>(const std::string& name, NdArray<WTrace::Int, 2>);
extern template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<2>(const std::string& name, NdArray<WTrace::WorkFloat, 2>);
extern template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<1>(const std::string& name, NdArray<WTrace::WorkFloat, 1>);
extern template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<2>(const std::string& name,
                                                             NdArray<std::complex<WTrace::WorkFloat>, 2>);
extern template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<1>(const std::string& name,
                                                             NdArray<std::complex<WTrace::WorkFloat>, 1>);

}

#endif
