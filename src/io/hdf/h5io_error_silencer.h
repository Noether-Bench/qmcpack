

#ifndef SIMLIB_H5IO_ERROR_SILENCER_H
#define SIMLIB_H5IO_ERROR_SILENCER_H

#include "hdf5.h"

namespace simlib
{
class h5io_error_silencer
{
public:
  h5io_error_silencer()
  {
    H5Eget_auto2(H5E_DEFAULT, &saved_handler, &client_data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    silencing_active = true;
  }
  h5io_error_silencer(const h5io_error_silencer&) = delete;
  h5io_error_silencer& operator=(const h5io_error_silencer&) = delete;
  ~h5io_error_silencer()
  {
    H5Eset_auto2(H5E_DEFAULT, saved_handler, client_data);
    silencing_active = false;
  }

  static inline bool silencing_active{false};

private:
  H5E_auto2_t saved_handler;
  void* client_data{nullptr};
};

}
#endif

