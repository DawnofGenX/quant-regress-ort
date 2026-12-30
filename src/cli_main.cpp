#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "qort/dataset.hpp"
#include "qort/json.hpp"
#include "qort/jsonl_writer.hpp"
#include "qort/metrics.hpp"
#include "qort/ort_session.hpp"
#include "qort/sha256.hpp"

namespace {

std::string get_arg(int argc, char** argv, const std::string& flag, const std::string& def = "") {
  for (int i = 2; i < argc - 1; ++i) {
    if (flag == argv[i]) return argv[i + 1];
  }
  return def;
}

bool has_flag(int argc, char** argv, const std::string& flag) {
  for (int i = 2; i < argc; ++i) {
    if (flag == argv[i]) return true;
  }
  return false;
}

void print_usage() {
  std::cerr << "Usage:\n"
            << "  quant-regress-ort inspect --model <path.onnx> [--provider cpu|cuda] [--threads 4]\n"
            << "  quant-regress-ort compare --baseline-model <fp32.onnx> --candidate-model <quant.onnx>\n"
            << "      --dataset <manifest.jsonl> --out-dir <dir> --mode classify|action\n"
            << "      [--provider cpu|cuda] [--baseline-provider cpu|cuda] [--candidate-provider cpu|cuda]\n"
            << "      [--graph-opt disable|basic|extended|all] [--warmup 5] [--threads 4] [--action-eps 0.05]\n"
            << "      [--task <override_task>]\n";
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

std::string format_shape_json(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(shape[i]);
  }
  s += "]";
  return s;
}

int cmd_inspect(int argc, char** argv) {
  std::string model = get_arg(argc, argv, "--model");
  if (model.empty()) {
    print_usage();
    return 2;
  }
  qort::SessionConfig cfg;
  cfg.provider = get_arg(argc, argv, "--provider", "cpu");
  cfg.intra_threads = std::stoi(get_arg(argc, argv, "--threads", "4"));

  qort::OrtSessionRunner runner(model, cfg);
  auto info = runner.inspect();

  std::cout << "{\n"
            << "  \"model_path\": " << qort::json_escape(info.model_path) << ",\n"
            << "  \"model_sha256\": " << qort::json_escape(info.model_sha256) << ",\n"
            << "  \"file_size_bytes\": " << info.file_size_bytes << ",\n"
            << "  \"ort_version\": " << qort::json_escape(info.ort_version) << ",\n"
            << "  \"provider_tested\": " << qort::json_escape(cfg.provider) << ",\n"
            << "  \"available_providers\": [";
  for (size_t i = 0; i < info.available_providers.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << qort::json_escape(info.available_providers[i]);
  }
  std::cout << "],\n  \"inputs\": [";
  for (size_t i = 0; i < info.inputs.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << "{\"name\":" << qort::json_escape(info.inputs[i].name)
              << ",\"dtype\":" << qort::json_escape(info.inputs[i].elem_type)
              << ",\"shape\":" << format_shape_json(info.inputs[i].shape) << "}";
  }
  std::cout << "],\n  \"outputs\": [";
  for (size_t i = 0; i < info.outputs.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << "{\"name\":" << qort::json_escape(info.outputs[i].name)
              << ",\"dtype\":" << qort::json_escape(info.outputs[i].elem_type)
              << ",\"shape\":" << format_shape_json(info.outputs[i].shape) << "}";
  }
  std::cout << "]\n}\n";
  return 0;
}

struct ModelBench {
  std::vector<qort::RunOutput> outputs;
  std::vector<double> latencies_ms;
  std::string sha256;
  uint64_t size_bytes{0};
  double total_ms{0.0};
};

ModelBench run_model(const std::string& model_path,
                     const qort::SessionConfig& cfg,
                     const std::vector<qort::DatasetSample>& samples,
                     int warmup) {
  qort::OrtSessionRunner runner(model_path, cfg);
  ModelBench b;
  b.sha256 = qort::Sha256::digest_file_hex(model_path);
  b.size_bytes = std::filesystem::file_size(model_path);

  int n_warm = std::max(0, warmup);
  for (int i = 0; i < n_warm; ++i) {
    (void)runner.run(samples[static_cast<size_t>(i) % samples.size()].inputs);
  }

  b.outputs.reserve(samples.size());
  b.latencies_ms.reserve(samples.size());
  auto t_start = std::chrono::steady_clock::now();
  for (const auto& s : samples) {
    auto out = runner.run(s.inputs);
    b.latencies_ms.push_back(out.latency_ms);
    b.outputs.push_back(std::move(out));
  }
  auto t_end = std::chrono::steady_clock::now();
  b.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return b;
}

int cmd_compare(int argc, char** argv) {
  std::string base_model = get_arg(argc, argv, "--baseline-model");
  std::string cand_model = get_arg(argc, argv, "--candidate-model");
  std::string dataset_path = get_arg(argc, argv, "--dataset");
  std::string out_dir = get_arg(argc, argv, "--out-dir");
  std::string mode = get_arg(argc, argv, "--mode");
  if (base_model.empty() || cand_model.empty() || dataset_path.empty() || out_dir.empty() ||
      (mode != "classify" && mode != "action")) {
    print_usage();
    return 2;
  }

  std::string provider = get_arg(argc, argv, "--provider", "cpu");
  std::string base_provider = get_arg(argc, argv, "--baseline-provider", provider);
  std::string cand_provider = get_arg(argc, argv, "--candidate-provider", provider);
  std::string graph_opt = get_arg(argc, argv, "--graph-opt", "all");
  std::string task_override = get_arg(argc, argv, "--task");
  int warmup = std::stoi(get_arg(argc, argv, "--warmup", "5"));
  int threads = std::stoi(get_arg(argc, argv, "--threads", "4"));
  double action_eps = std::stod(get_arg(argc, argv, "--action-eps", "0.05"));

  auto samples = qort::load_dataset_manifest(dataset_path);

  qort::SessionConfig base_cfg{base_provider, 0, graph_opt, threads, 1};
  qort::SessionConfig cand_cfg{cand_provider, 0, graph_opt, threads, 1};

  // Run sequentially to avoid overlapping host memory / GPU allocator pressure.
  auto base_bench = run_model(base_model, base_cfg, samples, warmup);
  auto cand_bench = run_model(cand_model, cand_cfg, samples, warmup);

  std::vector<qort::GenericRecord> base_recs;
  std::vector<qort::GenericRecord> cand_recs;

  std::vector<double> kl_vals, js_vals, l2_vals, cos_vals;
  std::vector<double> l1_vals, linf_vals, xyz_vals, rot_vals, grip_flips, within_eps_vals;
  int64_t base_correct = 0, cand_correct = 0, top1_agree = 0;

  for (size_t i = 0; i < samples.size(); ++i) {
    const auto& s = samples[i];
    const auto& bo = base_bench.outputs[i].values;
    const auto& co = cand_bench.outputs[i].values;
    if (bo.size() != co.size() || bo.empty()) {
      throw std::runtime_error("Output dimension mismatch on sample " + s.id);
    }
    std::string task = task_override.empty() ? s.task : task_override;

    if (mode == "classify") {
      auto bp = qort::softmax_logsumexp(bo);
      auto cp = qort::softmax_logsumexp(co);
      size_t ba = qort::argmax(bo);
      size_t ca = qort::argmax(co);
      bool b_ok = s.label.has_value() ? (static_cast<int64_t>(ba) == *s.label) : true;
      bool c_ok = s.label.has_value() ? (static_cast<int64_t>(ca) == *s.label) : (ca == ba);
      if (b_ok) ++base_correct;
      if (c_ok) ++cand_correct;
      if (ca == ba) ++top1_agree;

      double kl = qort::kl_divergence(bp, cp);
      double js = qort::js_divergence(bp, cp);
      double l2 = qort::l2_rmse(bo, co);
      double cs = qort::cosine_similarity(bo, co);
      kl_vals.push_back(kl);
      js_vals.push_back(js);
      l2_vals.push_back(l2);
      cos_vals.push_back(cs);

      base_recs.push_back({s.id, task, "none", "accuracy", true, b_ok, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "accuracy", true, c_ok, 0.0, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "top1_agreement", true, true, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "top1_agreement", true, (ca == ba), 0.0, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "kl_divergence", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "kl_divergence", false, false, kl, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "js_divergence", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "js_divergence", false, false, js, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "logit_l2_error", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "logit_l2_error", false, false, l2, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "logit_cosine_sim", false, false, 1.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "logit_cosine_sim", false, false, cs, s.doc_hash, s.target_hash});
    } else {
      double l1 = qort::l1_mae(bo, co);
      double l2 = qort::l2_rmse(bo, co);
      double linf = qort::linf_max_abs(bo, co);
      double cs = qort::cosine_similarity(bo, co);
      double xyz = qort::slice_mae(bo, co, 0, std::min<size_t>(3, bo.size()));
      double rot = (bo.size() >= 6) ? qort::slice_mae(bo, co, 3, 3) : 0.0;
      bool gflip = (bo.size() >= 7) ? qort::gripper_sign_flip(bo[6], co[6]) : false;
      bool within = qort::action_within_eps(bo, co, action_eps);

      l1_vals.push_back(l1);
      l2_vals.push_back(l2);
      linf_vals.push_back(linf);
      cos_vals.push_back(cs);
      xyz_vals.push_back(xyz);
      rot_vals.push_back(rot);
      grip_flips.push_back(gflip ? 1.0 : 0.0);
      within_eps_vals.push_back(within ? 1.0 : 0.0);

      base_recs.push_back({s.id, task, "none", "action_within_eps", true, true, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "action_within_eps", true, within, 0.0, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "action_l1_error", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "action_l1_error", false, false, l1, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "action_l2_error", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "action_l2_error", false, false, l2, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "action_linf_error", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "action_linf_error", false, false, linf, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "xyz_pos_mae", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "xyz_pos_mae", false, false, xyz, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "rot_mae", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "rot_mae", false, false, rot, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "gripper_flip", false, false, 0.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "gripper_flip", false, false, gflip ? 1.0 : 0.0, s.doc_hash, s.target_hash});

      base_recs.push_back({s.id, task, "none", "action_cosine_sim", false, false, 1.0, s.doc_hash, s.target_hash});
      cand_recs.push_back({s.id, task, "none", "action_cosine_sim", false, false, cs, s.doc_hash, s.target_hash});
    }
  }

  std::filesystem::create_directories(out_dir);
  qort::write_generic_jsonl(out_dir + "/baseline.jsonl", base_recs);
  qort::write_generic_jsonl(out_dir + "/candidate.jsonl", cand_recs);

  double n = static_cast<double>(samples.size());
  double base_sps = (base_bench.total_ms > 0.0) ? (n * 1000.0 / base_bench.total_ms) : 0.0;
  double cand_sps = (cand_bench.total_ms > 0.0) ? (n * 1000.0 / cand_bench.total_ms) : 0.0;

  std::ofstream sum(out_dir + "/compare_summary.json");
  sum << "{\n"
      << "  \"mode\": " << qort::json_escape(mode) << ",\n"
      << "  \"n_samples\": " << samples.size() << ",\n"
      << "  \"warmup\": " << warmup << ",\n"
      << "  \"peak_rss_mb\": " << qort::format_finite_double(qort::read_peak_rss_mb(), 6) << ",\n"
      << "  \"baseline\": {\n"
      << "    \"model\": " << qort::json_escape(base_model) << ",\n"
      << "    \"sha256\": " << qort::json_escape(base_bench.sha256) << ",\n"
      << "    \"size_bytes\": " << base_bench.size_bytes << ",\n"
      << "    \"provider\": " << qort::json_escape(base_provider) << ",\n"
      << "    \"latency_mean_ms\": " << qort::format_finite_double(mean_of(base_bench.latencies_ms), 6) << ",\n"
      << "    \"latency_p50_ms\": " << qort::format_finite_double(qort::percentile(base_bench.latencies_ms, 50.0), 6) << ",\n"
      << "    \"latency_p95_ms\": " << qort::format_finite_double(qort::percentile(base_bench.latencies_ms, 95.0), 6) << ",\n"
      << "    \"latency_p99_ms\": " << qort::format_finite_double(qort::percentile(base_bench.latencies_ms, 99.0), 6) << ",\n"
      << "    \"throughput_samples_per_s\": " << qort::format_finite_double(base_sps, 6) << "\n"
      << "  },\n"
      << "  \"candidate\": {\n"
      << "    \"model\": " << qort::json_escape(cand_model) << ",\n"
      << "    \"sha256\": " << qort::json_escape(cand_bench.sha256) << ",\n"
      << "    \"size_bytes\": " << cand_bench.size_bytes << ",\n"
      << "    \"provider\": " << qort::json_escape(cand_provider) << ",\n"
      << "    \"latency_mean_ms\": " << qort::format_finite_double(mean_of(cand_bench.latencies_ms), 6) << ",\n"
      << "    \"latency_p50_ms\": " << qort::format_finite_double(qort::percentile(cand_bench.latencies_ms, 50.0), 6) << ",\n"
      << "    \"latency_p95_ms\": " << qort::format_finite_double(qort::percentile(cand_bench.latencies_ms, 95.0), 6) << ",\n"
      << "    \"latency_p99_ms\": " << qort::format_finite_double(qort::percentile(cand_bench.latencies_ms, 99.0), 6) << ",\n"
      << "    \"throughput_samples_per_s\": " << qort::format_finite_double(cand_sps, 6) << "\n"
      << "  },\n"
      << "  \"metrics\": {\n";
  if (mode == "classify") {
    sum << "    \"baseline_accuracy\": " << qort::format_finite_double(static_cast<double>(base_correct) / n, 6) << ",\n"
        << "    \"candidate_accuracy\": " << qort::format_finite_double(static_cast<double>(cand_correct) / n, 6) << ",\n"
        << "    \"top1_agreement\": " << qort::format_finite_double(static_cast<double>(top1_agree) / n, 6) << ",\n"
        << "    \"kl_divergence_mean\": " << qort::format_finite_double(mean_of(kl_vals), 8) << ",\n"
        << "    \"kl_divergence_p95\": " << qort::format_finite_double(qort::percentile(kl_vals, 95.0), 8) << ",\n"
        << "    \"js_divergence_mean\": " << qort::format_finite_double(mean_of(js_vals), 8) << ",\n"
        << "    \"logit_l2_error_mean\": " << qort::format_finite_double(mean_of(l2_vals), 8) << ",\n"
        << "    \"logit_cosine_sim_mean\": " << qort::format_finite_double(mean_of(cos_vals), 8) << "\n";
  } else {
    sum << "    \"action_eps\": " << qort::format_finite_double(action_eps, 6) << ",\n"
        << "    \"action_within_eps_rate\": " << qort::format_finite_double(mean_of(within_eps_vals), 6) << ",\n"
        << "    \"action_l1_error_mean\": " << qort::format_finite_double(mean_of(l1_vals), 8) << ",\n"
        << "    \"action_l2_error_mean\": " << qort::format_finite_double(mean_of(l2_vals), 8) << ",\n"
        << "    \"action_linf_error_mean\": " << qort::format_finite_double(mean_of(linf_vals), 8) << ",\n"
        << "    \"action_linf_error_p95\": " << qort::format_finite_double(qort::percentile(linf_vals, 95.0), 8) << ",\n"
        << "    \"xyz_pos_mae_mean\": " << qort::format_finite_double(mean_of(xyz_vals), 8) << ",\n"
        << "    \"rot_mae_mean\": " << qort::format_finite_double(mean_of(rot_vals), 8) << ",\n"
        << "    \"gripper_flip_rate\": " << qort::format_finite_double(mean_of(grip_flips), 6) << ",\n"
        << "    \"action_cosine_sim_mean\": " << qort::format_finite_double(mean_of(cos_vals), 8) << "\n";
  }
  sum << "  }\n}\n";
  sum.close();

  std::cout << "Wrote " << out_dir << "/baseline.jsonl, candidate.jsonl, compare_summary.json\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || has_flag(argc, argv, "--help") || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
      print_usage();
      return (argc < 2) ? 2 : 0;
    }
    std::string cmd = argv[1];
    if (cmd == "inspect") return cmd_inspect(argc, argv);
    if (cmd == "compare") return cmd_compare(argc, argv);
    print_usage();
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "quant-regress-ort error: " << ex.what() << "\n";
    return 2;
  }
}
