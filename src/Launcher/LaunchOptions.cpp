#include "LaunchOptions.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>
#include "config.h"
#include "Transport/UniformAbortError.h"
#include "MiscTools/WordTokenizer.h"
#include "MiscTools/mc_run_state.h"
#include <sstream>
#include "Transport/MpiContext.h"

namespace simlib
{

void LaunchOptions::read_arguments(int arg_count, char** arg_values)
{
  *this = LaunchOptions{};

  auto ends_with_xml = [](const std::string& str) {
    return str.size() >= 4 && str.compare(str.size() - 4, 4, ".xml") == 0;
  };

  bool persist_wavefunctions = false;
  bool void_region   = false;
  std::vector<std::string> unknown_options;

  std::vector<std::string> cmdline_inputs;
  std::vector<std::string> listed_inputs;

  int i = 1;
  while (i < arg_count)
  {
    std::string c(arg_values[i]);
    if (c[0] == '-')
    {
      if (c == "-debug" || c == "--debug")
        debug_mode_ = true;
      else if (c == "-enable-driver_timers" || c == "--enable-driver_timers")
      {
        timing_enabled_ = true;
      }
      else if (c.rfind("-enable-driver_timers=", 0) == 0 || c.rfind("--enable-driver_timers=", 0) == 0)
      {
        timing_enabled_ = true;
        timing_level_   = c.substr(c.find('=') + 1);
      }
      else if (c == "-verbosity" || c == "--verbosity" || c.rfind("-verbosity=", 0) == 0 ||
               c.rfind("--verbosity=", 0) == 0)
      {
        const auto pos = c.find("=");
        std::string log_level_text;
        if (pos != std::string::npos)
          log_level_text = c.substr(pos + 1);
        else if (i + 1 < arg_count && arg_values[i + 1][0] != '-')
          log_level_text = arg_values[++i];
        else
          throw UniformAbortError("Missing argument for --verbosity");

        static const std::map<std::string, LogLevel> log_levels{
            {"low", LogLevel::LOW},
            {"high", LogLevel::VERBOSE},
            {"debug", LogLevel::DEBUG},
        };
        const auto level = log_levels.find(log_level_text);
        if (level == log_levels.end())
          throw UniformAbortError("Unknown verbosity level: " + log_level_text);
        log_level_ = level->second;
      }
      else if (c == "--vnode-ranks" || c == "-vnode-ranks" || c.rfind("--vnode-ranks=", 0) == 0 ||
               c.rfind("-vnode-ranks=", 0) == 0)
      {
        const auto pos = c.find("=");
        try
        {
          if (pos != std::string::npos)
            virtual_ranks_ = std::stoi(c.substr(pos + 1));
          else if (i + 1 < arg_count)
            virtual_ranks_ = std::stoi(arg_values[++i]);
          else
            throw UniformAbortError("Missing argument for --vnode-ranks");
        }
        catch (const std::invalid_argument&)
        {
          throw UniformAbortError("Invalid argument for --vnode-ranks");
        }
        catch (const std::out_of_range&)
        {
          throw UniformAbortError("Argument out of range for --vnode-ranks");
        }
        if (*virtual_ranks_ <= 0)
          throw UniformAbortError("--vnode-ranks must be a positive integer.");
      }
      else if (c == "--skip_sections")
      {
        check_only_ = true;
      }
      else if (c == "--quiet")
      {
        quiet_ = true;
      }
      else if (c == "--persist_wavefunctions" || c.rfind("--persist_wavefunctions=", 0) == 0)
      {
        persist_wavefunctions = true;
      }
      else if (c == "--help" || c == "-h")
      {
        show_help_ = true;
      }
      else if (c == "--version")
      {
        show_version_ = true;
      }
      else if (c == "--void_region" || c.rfind("--void_region=", 0) == 0)
      {
        void_region = true;
      }
      else
      {
        unknown_options.push_back(c);
      }
    }
    else
    {
      if (ends_with_xml(c))
        cmdline_inputs.push_back(arg_values[i]);
      else
      {
        std::ifstream fin(arg_values[i], std::ifstream::in);
        bool valid = !fin.fail();
        while (valid)
        {
          std::vector<std::string> line_fields;
          fetchWords(line_fields, fin);
          if (line_fields.size())
          {
            if (ends_with_xml(line_fields[0]))
              listed_inputs.push_back(line_fields[0]);
          }
          else
            valid = false;
        }
      }
    }
    ++i;
  }

  input_files_ = std::move(listed_inputs);
  input_files_.insert(input_files_.end(), cmdline_inputs.begin(), cmdline_inputs.end());

  if (is_info_request())
    return;

  std::string failure_report;
  for (const auto& opt : unknown_options)
    failure_report += "ERROR: command line option " + opt + " is unrecognized.\n";
  if (persist_wavefunctions)
    failure_report +=
        "ERROR: command line option --persist_wavefunctions has been removed. Use save_coefs input tag as described in the manual.\n";
  if (void_region)
    failure_report +=
        "ERROR: command line option --void_region has been removed. Use void_region input tag as described in the manual.\n";
  if (input_files_.empty())
    failure_report += "No valid input file is given.\n"
                 "Usage: mcsim [options] <input-files.xml>\n"
                 "Ensemble runs may be initialized by specifying either multiple .xml files or text files "
                 "containing lists of .xml input files.\n";

  if (!failure_report.empty())
  {
    if (failure_report.back() == '\n')
      failure_report.pop_back();
    throw UniformAbortError(failure_report);
  }
}

void LaunchOptions::print_banner(std::ostream& os) const
{
  os << std::endl
     << "Usage: mcsim [options] <input-files.xml> [input2.xml ...]\n"
     << "       mcsim [options] <input-list.txt>\n"
     << "\n"
     << "Options:\n"
     << "  --help, -h               Print this help message and exit.\n"
     << "  --version                Print version information and exit.\n"
     << "  --skip_sections                 Validate input files without performing the run.\n"
     << "                           All WalkerMC and rounds sections will be skipped.\n"
     << "  --quiet                Do not write extra pseudopotential or Correlator .dat files.\n"
     << "  -debug, --debug          Enable detailed debug output reporting.\n"
     << "  --enable-driver_timers[=level]  Set timer granularity threshold (none, coarse, medium, fine).\n"
     << "                           Default is 'coarse'.\n"
     << "  --verbosity=level        Set output verbosity (low, high, debug).\n"
     << "                           Default is 'low'.\n"
     << "  --vnode-ranks=N          Number of MPI ranks per virtual node for ensemble runs.\n"
     << "                           Must be a positive integer and a factor of the node rank count.\n"
     << std::endl;
}

}

namespace simlib
{

void setupMCState(const LaunchOptions& options, const MpiContext& comm, MCRunState& mc_state)
{
  mc_state.skip_sections  = options.get_check_only();
  mc_state.performs_output = (comm.rank() == 0 && !options.get_quiet());

  const int max_group_ranks = comm.getRanksPerVirtualNode();
  const int group_ranks     = options.get_virtual_ranks().value_or(max_group_ranks);
  if (max_group_ranks % group_ranks != 0)
  {
    std::ostringstream msg;
    msg << "setupMCState(). --vnode-ranks (" << group_ranks
        << ") can only be a factor of the uniform node rank count (" << max_group_ranks << ").";
    throw UniformAbortError(msg.str());
  }

  const auto& inputs = options.get_input_files();
  if (inputs.size() > 1)
  {
    const int total_groups = comm.size() / group_ranks;
    if (total_groups < inputs.size())
    {
      std::ostringstream msg;
      msg << "setupMCState(). WritePos " << comm.size() << " MPI ranks (" << total_groups
          << " blocks of size " << group_ranks << ") cannot accommodate all the "
          << inputs.size() << " individual calculations in the ensemble. "
          << "Increase the number of MPI ranks or reduce the number of calculations.";
      throw UniformAbortError(msg.str());
    }
  }
}

}

