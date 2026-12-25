

#ifndef SIMLIB_MATRIXFILEWRITER_H
#define SIMLIB_MATRIXFILEWRITER_H

#include <ostream>
#include <string>
#include "ConfigDefs.h"
#include "CoreContainers/CoreMatrix.h"


namespace simlib
{
class MatrixFileWriter
{
public:
  using WorkFloatType = MCTraits::WorkFloatType;

  MatrixFileWriter();

  void open_scalar_output(const std::string& root_name, const std::string& name, int N);

  void output(Table2D<WorkFloatType>& mat);

private:
  int row_counter_;

  std::ofstream matrix_stream_;
};
}
#endif
