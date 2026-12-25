

#include "GradCheck.h"
#include "MCDrivers/WaveFnTuning/ParamObjective.h"
#include <stdexcept>

namespace simlib
{

void GradCheck::run(ParamObjective& costEvaluator, const std::string& root_name)
{
  const auto& tunable_params = costEvaluator.getTunableParams();
  const int optimized_param_total = tunable_params.size();
  std::vector<Result_t> finite_diff_grad(optimized_param_total);
  std::vector<Result_t> params(optimized_param_total);
  std::vector<Result_t> direct_grad(optimized_param_total);

  for (int i = 0; i < optimized_param_total; i++)
  {
    params[i] = std::real(tunable_params[i]);
  }


  if (input_settings.param_dump_enabled() && header_pending_)
  {
    int namelen = root_name.length();
    std::string shard_path = root_name.substr(0, namelen - 5) + ".param.s000.scalar.dat";

    param_grad_stream_.open(shard_path);
    if (!param_grad_stream_)
      throw std::runtime_error("GradCheck::run failed to open " + shard_path);
    param_grad_stream_ << "# ActiveSlots ";
    for (int i = 0; i < optimized_param_total; i++)
    {
      param_grad_stream_ << " " << tunable_params.name(i);
    }
    param_grad_stream_ << std::endl;
    header_pending_ = false;
  }

  costEvaluator.EvalCostGrad(finite_diff_grad, params, input_settings.get_diff_step());

  costEvaluator.EvalCostGrad(direct_grad, params);


  if (input_settings.param_dump_enabled())
  {
    param_grad_stream_ << param_grad_col_ << " ";
    param_grad_col_++;
  }

  std::string_view name_col_title("Param_Name");
  size_t longest_label_len = name_col_title.size();
  for (int k = 0; k < optimized_param_total; k++)
  {
    std::string param_name = tunable_params.name(k);
    longest_label_len      = std::max(param_name.size(), longest_label_len);
  }
  longest_label_len += 2;

  run_log() << std::setw(longest_label_len) << std::left << name_col_title
            << std::setw(14) << std::right << " NumScalar "
            << std::setw(20) << std::right << " Numeric "
            << std::setw(20) << std::right << " Analytic "
            << std::setw(14) << " Percent" << std::endl;

  for (int k = 0; k < optimized_param_total; k++)
  {
    std::string param_name = tunable_params.name(k);
    std::ostringstream rel_err_text;
    std::string warn_mark;
    if (!(finite_diff_grad[k] != 0)) {
      rel_err_text << "inf";
      warn_mark = " !!!";
    } else {
      double rel_err_pct = 100 * (finite_diff_grad[k] - direct_grad[k]) / finite_diff_grad[k];
      rel_err_text << std::scientific << std::setprecision(2) << rel_err_pct;
      if (std::abs(rel_err_pct) > 1e-3)
        warn_mark = " !";
      if (std::abs(rel_err_pct) > 1e-2)
        warn_mark = " !!";
      if (std::abs(rel_err_pct) > 1e-1)
        warn_mark = " !!!";
    }


    run_log() << std::setw(longest_label_len) << std::left << param_name
              << std::setprecision(6)  << std::setw(14) << std::right << params[k]
              << std::setprecision(10) << std::setw(20) << std::right << finite_diff_grad[k]
              << std::setw(20) << std::right << direct_grad[k]
              << std::setw(14) << std::right << rel_err_text.str() << warn_mark << std::endl;

    if (input_settings.param_dump_enabled())
      param_grad_stream_ << std::setprecision(10) << direct_grad[k] << " ";
  }

  run_log() << std::setprecision(6);

  if (input_settings.param_dump_enabled())
    param_grad_stream_ << std::endl;

  run_log() << std::endl;
}

}
