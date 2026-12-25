

#ifndef CORE_PARTICLECOORDTOOLS_H
#define CORE_PARTICLECOORDTOOLS_H

namespace simlib
{

template<class PL, class PV>
void transformCoords(const PL& lat, const PV& pin, PV& pos_out)
{
  if (pin.coord_frame == pos_out.coord_frame)
  {
    pos_out = pin;
    return;
  }
  if (pin.coord_frame)
  {
    for (int i = 0; i < pin.size(); i++)
      pos_out[i] = lat.toEuclidean(pin[i]);
    return;
  }
  else
  {
    for (int i = 0; i < pin.size(); i++)
      pos_out[i] = lat.toLattice(pin[i]);
    return;
  }
}

template<class PL, class PV>
void toCartesian(const PL& lat, PV& pin)
{
  if (pin.coord_frame)
  {
    PV tmp(pin.size());
    tmp        = pin;
    pin.coord_frame = false;
    for (int i = 0; i < pin.size(); i++)
      pin[i] = lat.toEuclidean(pin[i]);
  }
}

template<class PL, class PV>
void toLatticeUnits(const PL& lat, PV& pin)
{
  if (!pin.coord_frame)
  {
    PV tmp(pin.size());
    tmp        = pin;
    pin.coord_frame = true;
    for (int i = 0; i < pin.size(); i++)
      pin[i] = lat.toLattice(pin[i]);
  }
}

template<class PL, class PV>
void wrapIntoBox(const PL& lat, const PV& pin, PV& pos_out)
{
  if (pin.coord_frame)
  {
    if (pos_out.coord_frame)
    {
      for (int i = 0; i < pin.size(); i++)
      {
        pos_out[i] = lat.BoundarySpec.corner_coef(pin[i]);
      }
    }
    else
    {
      for (int i = 0; i < pin.size(); i++)
        pos_out[i] = lat.toEuclidean(lat.BoundarySpec.corner_coef(pin[i]));
    }
  }
  else
  {
    if (pos_out.coord_frame)
    {
      for (int i = 0; i < pin.size(); i++)
        pos_out[i] = lat.BoundarySpec.corner_coef(lat.toLattice(pin[i]));
    }
    else
    {
      for (int i = 0; i < pin.size(); i++)
        pos_out[i] = lat.toEuclidean(lat.BoundarySpec.corner_coef(lat.toLattice(pin[i])));
    }
  }
}

}
#endif
