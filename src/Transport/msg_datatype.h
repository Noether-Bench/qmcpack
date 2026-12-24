

#ifndef SIMLIB_MSG_DATATYPE_DEFS_H
#define SIMLIB_MSG_DATATYPE_DEFS_H

#include <complex>

namespace simlib
{
namespace mpi
{
using mpi_context = MpiContext;

using status       = int;
using request      = int;

using MsgDatatype = int;
template<typename T>
inline MsgDatatype get_datatype_of(const T&)
{ return 0; }


template<typename T>
void release_column_datatype(T& elem_type)
{}

template<typename T>
MsgDatatype build_column_datatype(const T* xml_element_node, int num_rows, int num_cols)
{ return 0; }

}
}
#endif
