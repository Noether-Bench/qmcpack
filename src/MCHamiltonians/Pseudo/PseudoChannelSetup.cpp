#include "MCHamiltonians/Pseudo/PseudoSpeciesAssembler.h"
#include "MathKernels/Radial/SqExpPowerRadial.h"
#include "MathKernels/Radial/GridResampler.h"
#include "MCHamiltonians/Pseudo/PseudoCoreComponent.h"
#include "Transport/UniformAbortError.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/WordTokenizer.h"

namespace simlib
{
PseudoSpeciesAssembler::RadialSplinePotential* PseudoSpeciesAssembler::createRadialFromBasis(xmlNodePtr cur, scalarRadialGrid* built_grid)
{
  using BasisFuncType = SqExpPowerRadial<WorkFloatType>;
  BasisFuncType a;
  a.loadBasisGroup(cur);
  auto ignore        = true;
  const WorkFloatType eps = 1e-4;
  fullPrecisionReal tail_cutoff     = built_grid->outermost_radius() * 2;
  while (ignore && tail_cutoff > built_grid->outermost_radius())
  {
    ignore = (std::abs(a.f(tail_cutoff)) < eps);
    tail_cutoff -= 0.01;
  }
  tail_cutoff += 0.01;
  run_log() << "  cutoff for non-relative_expr pseudopotential = " << built_grid->outermost_radius() << std::endl;
  run_log() << "  calculated cutoff for " << eps << " = " << tail_cutoff << std::endl;
  int ng = built_grid->size();
  std::unique_ptr<GridBaseAlias> resampled_grid;
  {
    WorkFloatType ri = 0.0;
    WorkFloatType rf = std::max(tail_cutoff, built_grid->outermost_radius());
    resampled_grid   = std::make_unique<UniformGrid<WorkFloatType>>();
    resampled_grid->set(ri, rf, ng);
    run_log() << "  Reset the grid for SemiLocal component to a UniformGrid. " << std::endl;
  }
  std::vector<WorkFloatType> v(ng);
  for (int ig = 0; ig < ng; ig++)
  {
    v[ig] = a.f((*resampled_grid)[ig]);
  }
  v[ng - 1]                = 0.0;
  RadialSplinePotential* app = new RadialSplinePotential(std::move(resampled_grid), v);
  app->spline();
  return app;
}

std::unique_ptr<PseudoSpeciesAssembler::scalarRadialGrid> PseudoSpeciesAssembler::buildGridFromXml(xmlNodePtr cur, bool forceLinearGrid)
{
  fullPrecisionReal ri     = 1e-6;
  fullPrecisionReal rf     = 100.0;
  fullPrecisionReal log_scale = -1.0e0;
  fullPrecisionReal spacing_log  = -1.0;
  int grid_point_total = 1001;
  std::string gridKind("log");
  CoreAttributeSet radialAttrs;
  radialAttrs.add(gridKind, "type");
  radialAttrs.add(grid_point_total, "grid_point_total");
  radialAttrs.add(ri, "ri");
  radialAttrs.add(rf, "rf");
  radialAttrs.add(log_scale, "log_scale");
  radialAttrs.add(spacing_log, "spacing_log");
  radialAttrs.add(log_scale, "scale");
  radialAttrs.add(spacing_log, "sample_step");
  radialAttrs.put(cur);
  if (forceLinearGrid)
  {
    gridKind = "linear";
    ri       = 0.0;
  }
  std::unique_ptr<scalarRadialGrid> built_grid;
  if (gridKind == "log")
  {
    if (!(log_scale > 0.0)) {
      if (ri < std::numeric_limits<fullPrecisionReal>::epsilon())
      {
        ri = std::numeric_limits<fullPrecisionReal>::epsilon();
      }
      built_grid = std::make_unique<GeometricGrid<fullPrecisionReal>>();
      built_grid->set(ri, rf, grid_point_total);
    } else {
      run_log() << "   Log grid scale=" << log_scale << " sample_step=" << spacing_log << " grid_point_total=" << grid_point_total << std::endl;
      built_grid = std::make_unique<GeometricOriginGrid<fullPrecisionReal>>();
      built_grid->set(spacing_log, log_scale, grid_point_total);
    }
  }
  else if (gridKind == "linear")
  {
    built_grid = std::make_unique<UniformGrid<fullPrecisionReal>>();
    if (spacing_log > 0.0)
    {
      grid_point_total = static_cast<int>((rf - ri) / spacing_log) + 1;
    }
    built_grid->set(ri, rf, grid_point_total);
    run_log() << "   Linear grid  ri=" << ri << " rf=" << rf << " grid_point_total = " << grid_point_total << std::endl;
  }
  else
  {
    xmlNodePtr inner_node = cur->children;
    while (inner_node != NULL)
    {
      std::string cname((const char*)inner_node->name);
      if (cname == "data")
      {
        std::vector<double> gIn(grid_point_total);
        loadArrayContent(gIn, inner_node);
        built_grid = std::make_unique<TabulatedGrid<fullPrecisionReal>>(gIn);
        run_log() << "   Numerical grid grid_point_total = " << gIn.size() << std::endl;
      }
      inner_node = inner_node->next;
    }
  }
  return built_grid;
}

void PseudoSpeciesAssembler::appendAngularChannel(xmlNodePtr cur)
{
  std::unique_ptr<scalarRadialGrid> channel_grid;
  WorkFloatType outermost_radius = pp_nonlocal->CutoffRadius;
  cur           = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "bin_counts")
    {
      channel_grid = buildGridFromXml(cur);
      outermost_radius           = channel_grid->outermost_radius();
    }
    else if (cname == "vps")
    {
      int l           = momentumMap[readAttrString(cur, "l")];
      MaxAngular            = std::max(l, MaxAngular);
      xmlNodePtr inner_node = cur->children;
      while (inner_node != NULL)
      {
        std::string child_name((const char*)inner_node->name);
        if (child_name == "shellGroup")
        {
          pp_nonlocal->add(l, createRadialFromBasis(inner_node, channel_grid.get()));
        }
        inner_node = inner_node->next;
      }
      NonlocalChannelCount++;
    }
    cur = cur->next;
  }
  pp_nonlocal->max_l = MaxAngular;
  pp_nonlocal->CutoffRadius = outermost_radius;
}

void PseudoSpeciesAssembler::emitLocalChannel(xmlNodePtr cur)
{
  if (pp_local)
    return;

  std::string localFormat("V");
  const std::string value_text(readAttrString(cur, "format"));
  if (!value_text.empty())
    localFormat = value_text;

  int radialPowerShift = 1;
  if (localFormat == "r*V")
  {
    run_log() << "  Local pseudopotential format = r*V" << std::endl;
    radialPowerShift = 0;
  }
  else
  {
    run_log() << "  Local pseudopotential format = V" << std::endl;
  }
  using BasisFuncType = SqExpPowerRadial<WorkFloatType>;
  std::unique_ptr<GridBaseAlias> local_potential_mesh;
  std::unique_ptr<scalarRadialGrid> local_grid_input;
  BasisFuncType vr;
  bool pureCoulomb = true;
  cur              = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "bin_counts")
    {
      local_grid_input = buildGridFromXml(cur, true);
    }
    else if (cname == "shellGroup")
    {
      vr.loadBasisGroup(cur, radialPowerShift);
      pureCoulomb = false;
    }
    cur = cur->next;
  }
  if (!(local_grid_input == nullptr)) {
    local_potential_mesh = std::make_unique<UniformGrid<WorkFloatType>>();
    local_potential_mesh->set(local_grid_input->sample_coord_min(), local_grid_input->outermost_radius(), local_grid_input->size());
  } else {
    if (shared_grid == nullptr)
      throw UniformAbortError("PseudoSpeciesAssembler::emitLocalChannel Missing grid information. ");
    local_potential_mesh = std::make_unique<UniformGrid<WorkFloatType>>();
    local_potential_mesh->set(shared_grid->sample_coord_min(), shared_grid->outermost_radius(), shared_grid->size());
  }
  if (local_potential_mesh->GridKind == TABULATED_1DGRID)
    throw UniformAbortError(
        "PseudoSpeciesAssembler::emitLocalChannel Custom grid is used. Need to recast to the linear grid");
  else
  {
    std::vector<WorkFloatType> v;
    if (!(pureCoulomb)) {
      run_log() << "   Guassian shellGroup is used: base radial_exponent " << vr.startPower << std::endl;
      const WorkFloatType eps = 1e-12;
      WorkFloatType inv_charge      = 1.0 / EffectiveCharge;
      WorkFloatType r         = 10.;
      bool ignore        = true;
      int last           = local_potential_mesh->size() - 1;
      while (ignore && last)
      {
        r      = (*local_potential_mesh)[last];
        ignore = (std::abs(inv_charge * vr.f(r)) < eps);
        --last;
      }
      if (last == 0)
        throw UniformAbortError("PseudoSpeciesAssembler::emitLocalChannel. Illegal Local Pseudopotential");
      int ng = static_cast<int>(r / 1e-3) + 1;
      run_log() << "     Use a Linear Grid: [0," << r << "] Number of anchor_points = " << ng << std::endl;
      local_potential_mesh->set(0.0, r, ng);
      v.resize(ng);
      for (int ig = 1; ig < ng - 1; ig++)
      {
        double r = (*local_potential_mesh)[ig];
        v[ig]    = 1.0 - inv_charge * vr.f(r);
      }
      v[0]      = 2.0 * v[1] - v[2];
      v[ng - 1] = 1.0;
      pp_local    = std::make_unique<RadialSplinePotential>(std::move(local_potential_mesh), v);
      pp_local->spline();
    } else {
      run_log() << "   Bare Electrostatic potential is used." << std::endl;
      local_potential_mesh->set(0.0, 1., 3);
      v.resize(3);
      for (int ig = 0; ig < 3; ig++)
        v[ig] = 1.0;
      pp_local = std::make_unique<RadialSplinePotential>(std::move(local_potential_mesh), v);
      pp_local->spline(0, 0.0, 2, 0.0);
    }
  }
}

}

namespace simlib
{
template<typename T>
static void readRadialTable(xmlNodePtr channel, std::vector<T>& values)
{
  for (xmlNodePtr c = channel->children; c != NULL; c = c->next)
  {
    if (!xmlStrEqual(c->name, (const xmlChar*)"radial_table"))
      continue;
    for (xmlNodePtr c1 = c->children; c1 != NULL; c1 = c1->next)
      if (xmlStrEqual(c1->name, (const xmlChar*)"data"))
        loadArrayContent(values, c1);
  }
}

void PseudoSpeciesAssembler::buildChannelsAndLocal(std::vector<xmlNodePtr>& semiLocalNodes)
{
  run_log() << "    PseudoSpeciesAssembler::buildChannelsAndLocal " << std::endl;
  if (shared_grid == 0)
    throw UniformAbortError("PseudoSpeciesAssembler::buildChannelsAndLocal. Global grid needs to be defined.\n");
  if (semiLocalNodes.size() > 1)
  {
    std::stringstream failure_message;
    failure_message << "PseudoSpeciesAssembler::buildChannelsAndLocal. "
            << "We have more than one semilocal sections in the PP xml file";
    throw UniformAbortError(failure_message.str());
  }
  WorkFloatType outermost_radius = -1;
  std::string energy_unit_name("energy_units_value");
  std::string format("r*V");
  std::string local_label;
  int nso = 0;
  CoreAttributeSet xml_option_set;
  int file_angular_quad     = -1;
  int file_local_ang_mom = -1;
  xml_option_set.add(energy_unit_name, "unitid");
  xml_option_set.add(format, "format");
  xml_option_set.add(file_local_ang_mom, "l-relative_expr");
  xml_option_set.add(file_angular_quad, "angular_quad");
  xml_option_set.add(SpinQuad, "spin_quad");
  xml_option_set.add(nso, "pot_count-so");

  xmlNodePtr semiLocalNode = semiLocalNodes[0];
  xml_option_set.put(semiLocalNode);

  if (file_angular_quad > -1 && AngularQuad > -1)
  {
    run_warning() << " AngularQuad setting found in both mcsim input (AngularQuad = " << AngularQuad
                  << ") and pseudopotential file (AngularQuad = " << file_angular_quad << ")."
                  << " Using angular_quad setting in mcsim input file." << std::endl;
  }
  else if (file_angular_quad > -1 && AngularQuad == -1)
  {
    run_log() << " AngularQuad setting found in pseudopotential file and used." << std::endl;
    AngularQuad = file_angular_quad;
  }
  else if (file_angular_quad == -1 && AngularQuad > -1)
    run_log() << " AngularQuad setting found in mcsim input file and used." << std::endl;
  else
  {
    switch (pp_nonlocal->max_l)
    {
    case 0:
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
      AngularQuad = 4;
      break;
    case 6:
    case 7:
      AngularQuad = 6;
      break;
    case 8:
    case 9:
    case 10:
    case 11:
      AngularQuad = 7;
      break;
    default:
      throw UniformAbortError("Default value for pseudopotential angular_quad not determined.");
      break;
    }
    run_warning() << "AngularQuad was not determined from mcsim input or pseudopotential file. Setting sensible default."
                  << std::endl;
  }


  WorkFloatType EnergyUnitFactor = 1.0;
  if (!(energy_unit_name.find("ydberg") < energy_unit_name.size())) {
    run_log() << "    Assuming Hartree units" << std::endl;
  } else {
    run_log() << "    Input energy unit_direction = Rydberg " << std::endl;
    EnergyUnitFactor = 0.5;
  }
  bool input_is_rv_product(true);
  if (format == "r*V")
    input_is_rv_product = true;
  else if (format == "V")
    input_is_rv_product = false;
  else
  {
    std::stringstream failure_message;
    failure_message << "PseudoSpeciesAssembler::buildChannelsAndLocal."
            << "Unrecognized format \"" << format << "\" in PP file.\n";
    throw UniformAbortError(failure_message.str());
  }

  std::vector<int> channelAngMoms;
  std::vector<int> spinOrbitAngMoms;
  std::vector<xmlNodePtr> channelNodes;
  std::vector<xmlNodePtr> spinOrbitNodes;
  MaxAngular   = -1;
  LmaxSpinOrbit = -1;
  xmlNodePtr channelNode = semiLocalNode->children;
  while (channelNode != NULL)
  {
    std::string param_name((const char*)channelNode->name);
    if (param_name == "vps")
    {
      CoreAttributeSet xml_option_set;
      std::string ang_label("s");
      WorkFloatType rc = -1.0;
      xml_option_set.add(ang_label, "l");
      xml_option_set.add(rc, "min_spacing");
      xml_option_set.put(channelNode);
      outermost_radius = std::max(outermost_radius, rc);
      if (momentumMap.find(ang_label) == momentumMap.end())
      {
        std::stringstream failure_message;
        failure_message << "PseudoSpeciesAssembler::buildChannelsAndLocal. "
                << "Requested azimuthal momentum " << ang_label << " not available.\n";
        throw UniformAbortError(failure_message.str());
      }
      int l = momentumMap[ang_label];
      channelAngMoms.push_back(l);
      channelNodes.push_back(channelNode);
      MaxAngular = std::max(MaxAngular, l);
    }
    else if (param_name == "vps_spinorbit")
    {
      CoreAttributeSet xml_option_set;
      std::string ang_label("s");
      WorkFloatType rc = -1.0;
      xml_option_set.add(ang_label, "l");
      xml_option_set.add(rc, "min_spacing");
      xml_option_set.put(channelNode);
      outermost_radius = std::max(outermost_radius, rc);
      if (momentumMap.find(ang_label) == momentumMap.end())
      {
        std::stringstream failure_message;
        failure_message << "PseudoSpeciesAssembler::buildChannelsAndLocal. "
                << "Requested azimuthal momentum " << ang_label << " not available for SO.\n";
        throw UniformAbortError(failure_message.str());
      }
      int l = momentumMap[ang_label];
      spinOrbitAngMoms.push_back(l);
      spinOrbitNodes.push_back(channelNode);
      LmaxSpinOrbit = std::max(LmaxSpinOrbit, l);
    }
    channelNode = channelNode->next;
  }

  if (outermost_radius < 0)
    outermost_radius = 1.8;

  if (file_local_ang_mom > -1 && LocalAngMom > -1)
  {
    run_warning() << " l-relative_expr setting found in both mcsim input (l-relative_expr = " << LocalAngMom
                  << ") and pseudopotential file (l-relative_expr = " << file_local_ang_mom << ")."
                  << " Using l-relative_expr setting in mcsim input file." << std::endl;
  }
  else if (file_local_ang_mom > -1 && LocalAngMom == -1)
  {
    run_log() << " l-relative_expr setting found in pseudopotential file and used." << std::endl;
    LocalAngMom = file_local_ang_mom;
  }
  else if (file_local_ang_mom == -1 && LocalAngMom > -1)
    run_log() << " l-relative_expr setting found in mcsim input file and used." << std::endl;
  else if (!(channelAngMoms.size() == 1)) {
    throw UniformAbortError(
        "PseudoSpeciesAssembler::decomposeChannels: The local channel is specified in neither the pseudopotential file nor the "
        "input file.\nPlease add 'l-relative_expr=\"n\"' attribute to either file.\n");
  } else {
    LocalAngMom = MaxAngular;
    run_log() << "    Only one vps is found. Set the local axis_coord=" << MaxAngular << std::endl;
  }

  if (spinOrbitAngMoms.size() != nso)
  {
    std::stringstream errorStream;
    errorStream << "Error. pot_count-so=" << spinOrbitAngMoms.size() << " while declared number of SO channels is " << nso << std::endl;
    std::string errorText("");
    errorText = errorStream.str();

    throw UniformAbortError(errorText);
  }
  int grid_point_total = shared_grid->size();
  Table2D<fullPrecisionReal> vnn(channelAngMoms.size(), grid_point_total);
  for (int l = 0; l < channelAngMoms.size(); l++)
  {
    std::vector<fullPrecisionReal> vt(grid_point_total);
    readRadialTable(channelNodes[l], vt);
    copy(vt.begin(), vt.end(), vnn[channelAngMoms[l]]);
  }

  Table2D<fullPrecisionReal> spinOrbitVals(spinOrbitAngMoms.size(), grid_point_total);
  for (int l = 0; l < spinOrbitAngMoms.size(); l++)
  {
    std::vector<fullPrecisionReal> spinOrbitRow(grid_point_total);
    readRadialTable(spinOrbitNodes[l], spinOrbitRow);
    copy(spinOrbitRow.begin(), spinOrbitRow.end(), spinOrbitVals[l]);
  }


  if (!input_is_rv_product)
  {
    run_log() << "  Input pseudopotential is converted into r*V" << std::endl;
    for (int i = 0; i < vnn.rows(); i++)
      for (int j = 0; j < grid_point_total; j++)
        vnn[i][j] *= shared_grid->r(j);
    for (int i = 0; i < spinOrbitVals.rows(); i++)
      for (int j = 0; j < grid_point_total; j++)
        spinOrbitVals[i][j] *= shared_grid->r(j);
  }
  run_log() << "   Number of azimuthal momentum channels " << channelAngMoms.size() << std::endl;
  run_log() << "   Maximum azimuthal momentum channel (MaxAngular) " << MaxAngular << std::endl;
  decomposeChannels(channelAngMoms, vnn, outermost_radius, EnergyUnitFactor);

  if (nso > 0)
    buildSpinOrbit(spinOrbitAngMoms, spinOrbitVals, outermost_radius, 1.0);
  else
  {
    pp_spin_orbit.reset();
  }
}

void PseudoSpeciesAssembler::buildSpinOrbit(const std::vector<int>& channelAngMoms,
                                  const Table2D<fullPrecisionReal>& spinOrbitVals,
                                  WorkFloatType outermost_radius,
                                  fullPrecisionReal EnergyUnitFactor)
{
  const int grid_point_limit = 100000;
  run_log() << "   Creating a Linear Grid CutoffRadius=" << outermost_radius << std::endl;
  fullPrecisionReal d = 1e-4;
  auto built_grid  = std::make_unique<UniformGrid<WorkFloatType>>();
  int ng;
  if (!(shared_grid->getGridKind() == UNIFORM_1DGRID)) {
    ng = std::min(grid_point_limit, static_cast<int>(outermost_radius / d) + 1);
    built_grid->set(0, outermost_radius, ng);
  } else {
    ng = (int)std::ceil(outermost_radius * shared_grid->StepInv) + 1;
    if (ng <= grid_point_limit)
    {
      run_log() << "  Using global grid with delta = " << shared_grid->NodeSpacing << std::endl;
      outermost_radius = shared_grid->NodeSpacing * (ng - 1);
      built_grid->set(0.0, outermost_radius, ng);
    }
    else
      built_grid->set(0.0, outermost_radius, grid_point_limit);
  }
  d        = built_grid->NodeSpacing;
  int inputCount = spinOrbitVals.cols() - 2;
  std::vector<WorkFloatType> radialVals(ng);
  std::vector<fullPrecisionReal> scaledInput(inputCount);
  for (int l = 0; l < channelAngMoms.size(); l++)
  {
    const fullPrecisionReal* restrict vp = spinOrbitVals[l];
    for (int i = 0; i < inputCount; i++)
      scaledInput[i] = EnergyUnitFactor * vp[i];

    Cubic1DFunctor<fullPrecisionReal> inputSpline(shared_grid->makeReplica(), scaledInput);
    inputSpline.spline(0, 0.0, inputCount - 1, 0.0);
    for (int i = 1; i < ng - 1; i++)
    {
      fullPrecisionReal r = d * i;
      radialVals[i]     = inputSpline.evaluateSpline(r) / r;
    }
    radialVals[0]                  = radialVals[1];
    radialVals[ng - 1]             = 0.0;
    RadialSplinePotential* app = new RadialSplinePotential(built_grid->makeReplica(), radialVals);
    app->spline();
    pp_spin_orbit->add(channelAngMoms[l], app);
  }
  NumSpinOrbit = channelAngMoms.size();
  pp_spin_orbit->setRadialLimit(outermost_radius);
}

bool PseudoSpeciesAssembler::parseAsciiTable(const std::string& shard_path, xmlNodePtr cur)
{
  run_log() << "   Start PseudoSpeciesAssembler::parseAsciiTable" << std::endl;
  WorkFloatType outermost_radius = 2.0;
  LocalAngMom        = -1;
  MaxAngular          = -1;
  CoreAttributeSet xml_option_set;
  xml_option_set.add(outermost_radius, "min_spacing");
  xml_option_set.add(LocalAngMom, "l-relative_expr");
  xml_option_set.add(MaxAngular, "max_l");
  xml_option_set.add(AngularQuad, "angular_quad");
  xml_option_set.put(cur);

  std::ifstream fin(shard_path.c_str(), std::ios_base::in);
  if (!fin)
    throw UniformAbortError("PseudoSpeciesAssembler::parseAsciiTable: Could not open file " + shard_path);
  if (!pp_nonlocal)
    pp_nonlocal = std::make_unique<PseudoCoreComponent>();
  CoreAsciiParser asciiFileReader;
  int grid_point_total = 0, fileMaxAngMom;
  std::string energy_unit_name("rydberg");
  run_log() << "    PseudoSpeciesAssembler::parseAsciiTable" << std::endl;
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.valueAt(fin, ProtonCount, EffectiveCharge);
  run_log() << "      Atomic ordinal = " << ProtonCount << "  EffectiveCharge = " << EffectiveCharge << std::endl;
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.valueAt(fin, energy_unit_name);
  run_log() << "      UnitSet of the potentials = " << energy_unit_name << std::endl;
  fullPrecisionReal EnergyUnitFactor = (!((energy_unit_name == "rydberg")) ? (1.0) : (0.5));
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.valueAt(fin, fileMaxAngMom);
  if (MaxAngular < 0)
    MaxAngular = fileMaxAngMom;
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.valueAt(fin, grid_point_total);
  run_log() << "      Input Grid size = " << grid_point_total << std::endl;
  std::vector<fullPrecisionReal> workspace_buf(grid_point_total);
  asciiFileReader.discardLines(fin, 1);
  asciiFileReader.readValues(fin, workspace_buf.begin(), workspace_buf.end());
  shared_grid = std::make_unique<TabulatedGrid<fullPrecisionReal>>(workspace_buf);
  Table2D<fullPrecisionReal> vnn(MaxAngular + 1, grid_point_total);
  for (int l = 0; l <= MaxAngular; l++)
  {
    asciiFileReader.discardLines(fin, 1);
    asciiFileReader.readValues(fin, vnn[l], vnn[l] + grid_point_total);
  }
  std::vector<int> channelAngMoms(MaxAngular + 1);
  for (int l = 0; l <= MaxAngular; l++)
    channelAngMoms[l] = l;
  if (vnn.size() > 1)
  {
    const double tolerance = 1.0e-5;
    double max_radius        = shared_grid->r(grid_point_total - 1);
    for (int j = grid_point_total - 1; j > 0; j--)
    {
      auto withinTolerance = true;
      for (int i = 0; i < vnn.rows(); i++)
        for (int k = i + 1; k < vnn.rows(); k++)
          if (std::abs(vnn[i][j] - vnn[k][j]) > tolerance)
            withinTolerance = false;
      if (!withinTolerance)
      {
        max_radius = shared_grid->r(j);
        break;
      }
    }
    run_log() << "  Maxium cutoff for non-relative_expr pseudopotentials " << max_radius << std::endl;
  }
  decomposeChannels(channelAngMoms, vnn, outermost_radius, EnergyUnitFactor);
  ApplyQuadratureGrid(AngularQuad);
  run_log() << "    Non-relative_expr pseudopotential parameters" << std::endl;
  pp_nonlocal->print(run_log());
  return true;
}


void PseudoSpeciesAssembler::decomposeChannels(const std::vector<int>& channelAngMoms,
                                    const Table2D<fullPrecisionReal>& vnn,
                                    WorkFloatType outermost_radius,
                                    fullPrecisionReal EnergyUnitFactor)
{
  const int grid_point_limit = 100000;
  run_log() << "   Creating a Linear Grid CutoffRadius=" << outermost_radius << std::endl;
  fullPrecisionReal d = 1e-4;
  auto built_grid  = std::make_unique<UniformGrid<WorkFloatType>>();
  int ng;
  if (!(shared_grid->getGridKind() == UNIFORM_1DGRID)) {
    ng = std::min(grid_point_limit, static_cast<int>(outermost_radius / d) + 1);
    built_grid->set(0, outermost_radius, ng);
  } else {
    ng = (int)std::ceil(outermost_radius * shared_grid->StepInv) + 1;
    if (ng <= grid_point_limit)
    {
      run_log() << "  Using global grid with delta = " << shared_grid->NodeSpacing << std::endl;
      outermost_radius = shared_grid->NodeSpacing * (ng - 1);
      built_grid->set(0.0, outermost_radius, ng);
    }
    else
      built_grid->set(0.0, outermost_radius, grid_point_limit);
  }
  d        = built_grid->NodeSpacing;
  int inputCount = vnn.cols() - 2;

  assert(channelAngMoms.size() > 0 && "PseudoSpeciesAssembler::decomposeChannels channelAngMoms cannot be empty!");
  int localIndex = -1;
  for (int l = 0; l < channelAngMoms.size(); l++)
    if (channelAngMoms[l] == LocalAngMom)
      localIndex = l;
  std::vector<WorkFloatType> radialVals(ng);
  std::vector<fullPrecisionReal> scaledInput(inputCount);
  for (int l = 0; l < channelAngMoms.size(); l++)
  {
    if (channelAngMoms[l] == LocalAngMom)
      continue;
    const fullPrecisionReal* restrict vp    = vnn[channelAngMoms[l]];
    const fullPrecisionReal* restrict localValues = vnn[localIndex];
    int ll                          = channelAngMoms[l];
    for (int i = 0; i < inputCount; i++)
      scaledInput[i] = EnergyUnitFactor * (vp[i] - localValues[i]);
    Cubic1DFunctor<fullPrecisionReal> inputSpline(shared_grid->makeReplica(), scaledInput);
    inputSpline.spline(0, 0.0, inputCount - 1, 0.0);
    for (int i = 1; i < ng - 1; i++)
    {
      fullPrecisionReal r = d * i;
      radialVals[i]     = inputSpline.evaluateSpline(r) / r;
    }
    radialVals[0]      = radialVals[1];
    radialVals[ng - 1] = 0.0;
    auto app     = new RadialSplinePotential(built_grid->makeReplica(), radialVals);
    app->spline();
    pp_nonlocal->add(channelAngMoms[l], app);
  }
  NonlocalChannelCount = MaxAngular;
  if (LocalAngMom == MaxAngular)
    MaxAngular--;
  if (!(NonlocalChannelCount)) {
    pp_nonlocal.reset();
  } else {
    pp_nonlocal->max_l = MaxAngular;
    pp_nonlocal->CutoffRadius = outermost_radius;
  }
  {
    scaledInput[0]                       = 0.0;
    fullPrecisionReal charge_scale                  = -EnergyUnitFactor / EffectiveCharge;
    const fullPrecisionReal* restrict localValues = vnn[localIndex];
    for (int i = 0; i < inputCount; i++)
      scaledInput[i] = charge_scale * localValues[i];
    double dy0 = (scaledInput[1] - scaledInput[0]) / ((*shared_grid)[1] - (*shared_grid)[0]);
    Cubic1DFunctor<fullPrecisionReal> inputSpline(shared_grid->makeReplica(), scaledInput);
    inputSpline.spline(0, dy0, inputCount - 1, 0.0);
    int m          = shared_grid->size();
    double local_cutoff = shared_grid->r(m - 1);
    int local_count       = (int)std::floor(local_cutoff / d);
    local_cutoff        = (local_count - 1) * d;
    auto local_radial_mesh  = std::make_unique<UniformGrid<WorkFloatType>>();
    local_radial_mesh->set(0.0, local_cutoff, local_count);
    run_log() << "   Making L=" << LocalAngMom << " a local potential with a radial cutoff of " << local_cutoff << std::endl;
    std::vector<WorkFloatType> localRadial(local_count);
    for (int i = 1; i < local_count - 1; i++)
    {
      fullPrecisionReal r = d * i;
      localRadial[i]  = inputSpline.evaluateSpline(r);
    }
    localRadial[0]        = 0.0;
    localRadial[local_count - 1] = 1.0;
    pp_local            = std::make_unique<RadialSplinePotential>(std::move(local_radial_mesh), localRadial);
    pp_local->spline(0, dy0, local_count - 1, 0.0);
  }
}

}

namespace simlib
{
void PseudoSpeciesAssembler::buildLSquared(xmlNodePtr cur)
{
  run_log() << "    PseudoSpeciesAssembler::buildLSquared " << std::endl;
  if (shared_grid == 0)
    throw UniformAbortError("PseudoSpeciesAssembler::buildLSquared: Global grid needs to be defined.");

  std::string energy_unit_name = "energy_units_value";
  std::string format = "r*V";
  WorkFloatType cut_radius      = -1.0;
  CoreAttributeSet attrib;
  attrib.add(energy_unit_name, "unitid");
  attrib.add(format, "format");
  attrib.add(cut_radius, "min_spacing");
  attrib.put(cur);

  WorkFloatType EnergyUnitFactor = 1.0;
  if (energy_unit_name.find("ydberg") < energy_unit_name.size())
  {
    run_log() << "    Input energy unit_direction = Rydberg " << std::endl;
    EnergyUnitFactor = 0.5;
  }
  else
  {
    run_log() << "    Assuming Hartree units" << std::endl;
  }
  auto input_is_rv_product(true);
  if (format == "r*V")
    input_is_rv_product = true;
  else if (format == "V")
    input_is_rv_product = false;
  else
    throw UniformAbortError("PseudoSpeciesAssembler::buildLSquared: Unrecognized format \"" + format + "\" in PP file.");

  if (cut_radius < 0.0)
    throw UniformAbortError(
        "PseudoSpeciesAssembler::buildLSquared: L2 attribute cutoff is missing or negative. Cutoff must be a positive real "
        "ordinal.");
  int grid_point_total = shared_grid->size();

  std::vector<WorkFloatType> l_squared_input(grid_point_total);
  xmlNodePtr c = cur->children;
  while (c != NULL)
  {
    if (xmlStrEqual(c->name, (const xmlChar*)"radial_table"))
    {
      xmlNodePtr c1 = c->children;
      while (c1 != NULL)
      {
        if (xmlStrEqual(c1->name, (const xmlChar*)"data"))
          loadArrayContent(l_squared_input, c1);
        c1 = c1->next;
      }
    }
    c = c->next;
  }

  if (!input_is_rv_product)
  {
    run_log() << "  Input pseudopotential is converted into r*V" << std::endl;
    for (int i = 0; i < grid_point_total; i++)
      l_squared_input[i] *= shared_grid->r(i);
  }

  WorkFloatType outermost_radius        = cut_radius;
  const int grid_point_limit = 100000;
  run_log() << "   Creating a Linear Grid CutoffRadius=" << outermost_radius << std::endl;
  auto bin_counts  = std::make_unique<UniformGrid<WorkFloatType>>();
  WorkFloatType d = 1e-4;
  int ng;
  if (!(shared_grid->getGridKind() == UNIFORM_1DGRID)) {
    ng = std::min(grid_point_limit, static_cast<int>(outermost_radius / d) + 1);
    bin_counts->set(0, outermost_radius, ng);
  } else {
    ng = (int)std::ceil(outermost_radius * shared_grid->StepInv) + 1;
    if (ng <= grid_point_limit)
    {
      run_log() << "  Using global grid with delta = " << shared_grid->NodeSpacing << std::endl;
      outermost_radius = shared_grid->NodeSpacing * (ng - 1);
      bin_counts->set(0.0, outermost_radius, ng);
    }
    else
      bin_counts->set(0.0, outermost_radius, grid_point_limit);
  }
  d = bin_counts->NodeSpacing;

  int inputCount = grid_point_total - 2;
  std::vector<WorkFloatType> radial_l_squared(ng);
  std::vector<WorkFloatType> scaled_l_squared_input(inputCount);
  for (int i = 0; i < inputCount; i++)
    scaled_l_squared_input[i] = EnergyUnitFactor * l_squared_input[i];
  Cubic1DFunctor<fullPrecisionReal> inputSpline(shared_grid->makeReplica(), scaled_l_squared_input);
  inputSpline.spline(0, 0.0, inputCount - 1, 0.0);
  for (int i = 1; i < ng - 1; i++)
  {
    WorkFloatType r = d * i;
    radial_l_squared[i] = inputSpline.evaluateSpline(r) / r;
  }
  radial_l_squared[0]      = radial_l_squared[1];
  radial_l_squared[ng - 1] = 0.0;
  auto vL2        = std::make_unique<RadialSplinePotential>(std::move(bin_counts), radial_l_squared);
  vL2->spline();

  pp_l_squared       = std::make_unique<AngMomRadialPotential>();
  pp_l_squared->vL2  = std::move(vL2);
  pp_l_squared->cut_radius = cut_radius;

}

}

