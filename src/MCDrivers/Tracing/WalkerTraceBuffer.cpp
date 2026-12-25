

#include "WalkerTraceBuffer.h"

namespace simlib
{

template<typename T>
WalkerTraceBuffer<T>::WalkerTraceBuffer()
    : walker_trace_buffer_timers_(getGlobalRegistry(), build_timer_names(estimator_name_), timer_level_mid)
{
  label            = "?";
  layout_pending    = true;
  walker_row_width = 0;
  quantity_column   = 0;
  clearRows();
}

template<typename T>
void WalkerTraceBuffer<T>::copyRowFrom(WalkerTraceBuffer<T> other, size_t i)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::COPY_ROW_FROM]);
  auto& source_buffer = other.buffer;
  if (layout_pending)
  {
    setRowWidth(source_buffer.size(1));
    field_layouts = other.field_layouts;
    layout_pending = false;
  }
  else
  {
    if (buffer.size(1) != source_buffer.size(1))
      throw std::runtime_error("WalkerTraceBuffer::add_row  Row sizes must match.");
    appendEmptyRow();
  }
  size_t ib = buffer.size(0) - 1;
  for (size_t j = 0; j < buffer.size(1); ++j)
    buffer(ib, j) = source_buffer(i, j);
}

template<typename T>
void WalkerTraceBuffer<T>::merge_tallies(const std::string& name, const T& value)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::GATHER]);

  size_t subset_row = 0;
  if (layout_pending)
  {
    WalkerFieldLayout new_field(name, 1, walker_row_width);
    field_layouts.push_back(new_field);
    walker_row_width = new_field.column_end;
    setRowWidth(walker_row_width);
  }
  else
  {
    if (quantity_column == 0)
      appendEmptyRow();
    subset_row = buffer.size(0) - 1;
  }
  auto& wqi                      = field_layouts[quantity_column];
  buffer(subset_row, wqi.column_start) = value;
  quantity_column++;
}

template<typename T>
template<unsigned D>
inline void WalkerTraceBuffer<T>::merge_tallies(const std::string& name, NdArray<T, D> arr)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::GATHER]);

  size_t n1 = arr.size(0);
  size_t n2, n3, n4;
  n2 = n3 = n4 = 0;
  if (D > 4)
    throw std::runtime_error("WalkerTraceBuffer::merge_tallies  Only arrays up to dimension 4 are currently supported.");
  if (D > 1)
    n2 = arr.size(1);
  if (D > 2)
    n3 = arr.size(2);
  if (D > 3)
    n4 = arr.size(3);
  size_t subset_row = 0;
  if (layout_pending)
  {
    WalkerFieldLayout new_field(name, 1, walker_row_width, n1, n2, n3, n4);
    field_layouts.push_back(new_field);
    walker_row_width = new_field.column_end;
    setRowWidth(walker_row_width);
  }
  else
  {
    if (quantity_column == 0)
      appendEmptyRow();
    subset_row = buffer.size(0) - 1;
  }
  auto& wqi   = field_layouts[quantity_column];
  auto& flat_values = arr.backingStore();
  for (size_t n = 0; n < flat_values.size(); ++n)
    buffer(subset_row, wqi.column_start + n) = flat_values[n];
  quantity_column++;
}

template<typename T>
template<unsigned D>
inline void WalkerTraceBuffer<T>::merge_tallies(const std::string& name, NdArray<std::complex<T>, D> arr)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::GATHER]);
  size_t n1 = arr.size(0);
  size_t n2, n3, n4;
  n2 = n3 = n4 = 0;
  if (D > 4)
    throw std::runtime_error("WalkerTraceBuffer::merge_tallies  Only arrays up to dimension 4 are currently supported.");
  if (D > 1)
    n2 = arr.size(1);
  if (D > 2)
    n3 = arr.size(2);
  if (D > 3)
    n4 = arr.size(3);
  size_t subset_row = 0;
  if (layout_pending)
  {
    WalkerFieldLayout new_field(name, 2, walker_row_width, n1, n2, n3, n4);
    field_layouts.push_back(new_field);
    walker_row_width = new_field.column_end;
    setRowWidth(walker_row_width);
  }
  else
  {
    if (quantity_column == 0)
      appendEmptyRow();
    subset_row = buffer.size(0) - 1;
  }
  auto& wqi   = field_layouts[quantity_column];
  auto& flat_values = arr.backingStore();
  size_t n    = 0;
  for (size_t i = 0; i < flat_values.size(); ++i)
  {
    buffer(subset_row, wqi.column_start + n) = std::real(flat_values[i]);
    ++n;
    buffer(subset_row, wqi.column_start + n) = std::imag(flat_values[i]);
    ++n;
  }
  quantity_column++;
}

template<typename T>
void WalkerTraceBuffer<T>::declareHdfLayout(h5io_store& f)
{
  auto& top = label;
  f.push(top);
  f.push("hdf5_layout");
  for (auto& wqi : field_layouts)
  {
    f.push(wqi.name);
    f.write(wqi.num_dims, "num_dims");
    f.write(wqi.dataset_extent, "dataset_extent");
    f.write(wqi.size, "size");
    f.write(wqi.element_size, "element_size");
    f.write(wqi.column_start, "index_start");
    f.write(wqi.column_end, "index_end");
    f.pop();
  }
  f.pop();
  f.pop();
  if (!f.all_groups_closed())
    throw std::runtime_error("WalkerTraceBuffer(" + label +
                             ")::register_hdf_data() some hdf groups are still open at the end of registration");
  hdf_row_cursor = 0;
}

template<typename T>
void WalkerTraceBuffer<T>::saveToHdf(h5io_store& f)
{
  saveToHdf(f, hdf_row_cursor);
}

template<typename T>
void WalkerTraceBuffer<T>::saveToHdf(h5io_store& f, hsize_t& dataset_offset)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::SAVE]);
  auto& top = label;
  hsize_t dims[2];
  dims[0] = buffer.size(0);
  dims[1] = buffer.size(1);
  if (dims[0] > 0)
  {
    f.push(top);
    dataset_append(f.top(), "data", dataset_offset, buffer.dim(), dims, buffer.data());
    f.pop();
  }
  f.flush();
}

template<typename T>
void WalkerTraceBuffer<T>::dumpStatsOverview(std::string pad)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::SAVE]);

  std::string indent2 = pad + "  ";
  std::string indent3 = indent2 + "  ";
  run_log() << std::endl;
  run_log() << pad << "WalkerTraceBuffer(" << label << ")" << std::endl;
  run_log() << indent2 << "row_total       = " << buffer.size(0) << std::endl;
  run_log() << indent2 << "row_width    = " << buffer.size(1) << std::endl;
  for (size_t n = 0; n < field_layouts.size(); ++n)
  {
    auto& wqi = field_layouts[n];
    run_log() << indent2 << "quantity " << n << ":  " << wqi.num_dims << "  " << wqi.size << "  " << wqi.element_size << "  "
              << wqi.column_start << "  " << wqi.column_end << " (" << wqi.name << ")" << std::endl;
  }
  run_log() << pad << "end WalkerTraceBuffer(" << label << ")" << std::endl;
}

template<typename T>
void WalkerTraceBuffer<T>::setRowWidth(size_t row_width)
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::RESIZE_ROWS]);
  auto row_total = buffer.size(0);
  if (row_total == 0)
    row_total++;
  if (row_total != 1)
    throw std::runtime_error("WalkerTraceBuffer::reset_rowsize  row_width (number of columns) should only be changed "
                             "during growth of the first row.");
  auto saved_contents(buffer);
  buffer.resize(row_total, row_width);
  std::copy_n(saved_contents.data(), saved_contents.size(), buffer.data());
  if (buffer.size(0) != 1)
    throw std::runtime_error(
        "WalkerTraceBuffer::reset_rowsize  buffer should contain only a single row upon completion.");
  if (buffer.size(1) != row_width)
    throw std::runtime_error("WalkerTraceBuffer::reset_rowsize  length of buffer row should match the requested "
                             "row_width following the reset/udpate.");
}

template<typename T>
void WalkerTraceBuffer<T>::appendEmptyRow()
{
  ScopedWallTimer timer_handle(walker_trace_buffer_timers_[StopWatch::APPEND_EMPTY_ROW]);

  size_t row_total    = buffer.size(0);
  size_t row_width = buffer.size(1);
  if (row_width == 0)
    throw std::runtime_error("WalkerTraceBuffer::appendEmptyRow  Cannot make a new row of size zero.");
  row_total++;
  auto saved_contents(buffer);
  buffer.resize(row_total, row_width);
  std::copy_n(saved_contents.data(), saved_contents.size(), buffer.data());
}

template class WalkerTraceBuffer<WTrace::Int>;
template class WalkerTraceBuffer<WTrace::WorkFloat>;

template void WalkerTraceBuffer<WTrace::Int>::merge_tallies(const std::string& name, NdArray<WTrace::Int, 2>);
template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<2>(const std::string& name, NdArray<WTrace::WorkFloat, 2>);
template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<1>(const std::string& name, NdArray<WTrace::WorkFloat, 1>);
template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<2>(const std::string& name, NdArray<std::complex<WTrace::WorkFloat>, 2>);
template void WalkerTraceBuffer<WTrace::WorkFloat>::merge_tallies<1>(const std::string& name, NdArray<std::complex<WTrace::WorkFloat>, 1>);

}
