


#include "MCDrivers/WaveFnTuning/MatrixFileWriter.h"
#include <stdexcept>


namespace simlib
{
MatrixFileWriter::MatrixFileWriter() : row_counter_(0) {}

void MatrixFileWriter::open_scalar_output(const std::string& root_name, const std::string& name, int N)
{
  int namelen = root_name.length();
  std::string shard_path = root_name.substr(0, namelen - 5) + "." + name + ".s000.scalar.dat";
  run_log() << "Output matrix file: " << shard_path << std::endl;

  matrix_stream_.open(shard_path);
  if (!matrix_stream_.is_open())
    throw std::runtime_error("MatrixFileWriter: unable to open " + shard_path);
  matrix_stream_ << "# ActiveSlots ";
  for (int i = 0; i < N; i++)
  {
    for (int j = 0; j < N; j++)
    {
      std::string column_label = name + "_" + std::to_string(i) + "_" + std::to_string(j);
      matrix_stream_ << column_label << " ";
    }
  }
  matrix_stream_ << std::endl;
}

void MatrixFileWriter::output(Table2D<WorkFloatType>& mat)
{
  matrix_stream_ << row_counter_ << " ";
  for (int i = 0; i < mat.rows(); i++)
  {
    for (int j = 0; j < mat.cols(); j++)
    {
      matrix_stream_ << mat(i, j) << " ";
    }
  }
  matrix_stream_ << std::endl;
  row_counter_++;
}


}
