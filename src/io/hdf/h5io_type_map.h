

#ifndef SIMLIB_H5IO_TYPE_MAP_H
#define SIMLIB_H5IO_TYPE_MAP_H

#include <type_traits>
#include <hdf5.h>

namespace simlib
{
template<typename T, typename ENABLE_TYPE = std::enable_if_t<!std::is_same<bool, T>::value>>
inline hid_t native_type_of(const T&);

#define H5IO_BIND_NATIVE(CxxType, NATIVE_TYPE)          \
  template<>                                            \
  inline hid_t native_type_of<CxxType>(const CxxType&) \
  {                                                     \
    return NATIVE_TYPE;                                     \
  }

H5IO_BIND_NATIVE(char, H5T_NATIVE_CHAR);
H5IO_BIND_NATIVE(short, H5T_NATIVE_SHORT);
H5IO_BIND_NATIVE(int, H5T_NATIVE_INT);
H5IO_BIND_NATIVE(long, H5T_NATIVE_LONG);
H5IO_BIND_NATIVE(long long, H5T_NATIVE_LLONG);
H5IO_BIND_NATIVE(unsigned char, H5T_NATIVE_UCHAR);
H5IO_BIND_NATIVE(unsigned short, H5T_NATIVE_USHORT);
H5IO_BIND_NATIVE(unsigned int, H5T_NATIVE_UINT);
H5IO_BIND_NATIVE(unsigned long, H5T_NATIVE_ULONG);
H5IO_BIND_NATIVE(unsigned long long, H5T_NATIVE_ULLONG);
H5IO_BIND_NATIVE(float, H5T_NATIVE_FLOAT);
H5IO_BIND_NATIVE(double, H5T_NATIVE_DOUBLE);

}
#endif
