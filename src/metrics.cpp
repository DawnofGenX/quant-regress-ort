#include "qort/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qort {
namespace {

void check_same_nonempty(std::span<const float> a, std::span<const float> b, const char* fn) {
  if (a.size() != b.size() || a.empty()) {
    throw std::invalid_argument(std::string(fn) + ": expected matching non-empty vectors");
  }
}

void check_same_nonempty(std::span<const double> a, std::span<const double> b, const char* fn) {
  if (a.size() != b.size() || a.empty()) {
    throw std::invalid_argument(std::string(fn) + ": expected matching non-empty vectors");
  }
}

}  // namespace

std::vector<double> softmax_logsumexp(std::span<const float> logits) {
  if (logits.empty()) {
    throw std::invalid_argument("softmax_logsumexp: empty logits");
  }
  double max_val = -std::numeric_limits<double>::infinity();
  for (float x : logits) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument("softmax_logsumexp: non-finite logit");
    }
    max_val = std::max(max_val, static_cast<double>(x));
  }
  std::vector<double> probs(logits.size(), 0.0);
  double sum_exp = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    double e = std::exp(static_cast<double>(logits[i]) - max_val);
    probs[i] = e;
    sum_exp += e;
  }
  for (double& p : probs) {
    p /= sum_exp;
  }
  return probs;
}

double kl_divergence(std::span<const double> p_base, std::span<const double> p_cand, double eps) {
  check_same_nonempty(p_base, p_cand, "kl_divergence");
  double kl = 0.0;
  for (size_t i = 0; i < p_base.size(); ++i) {
    double p = std::max(p_base[i], 0.0);
    if (p <= 0.0) continue;
    double q = std::max(p_cand[i], eps);
    kl += p * std::log(std::max(p, eps) / q);
  }
  return std::max(0.0, kl);
}

double js_divergence(std::span<const double> p_base, std::span<const double> p_cand, double eps) {
  check_same_nonempty(p_base, p_cand, "js_divergence");
  std::vector<double> m(p_base.size(), 0.0);
  for (size_t i = 0; i < p_base.size(); ++i) {
    m[i] = 0.5 * (std::max(p_base[i], 0.0) + std::max(p_cand[i], 0.0));
  }
  return 0.5 * (kl_divergence(p_base, m, eps) + kl_divergence(p_cand, m, eps));
}

size_t argmax(std::span<const float> values) {
  if (values.empty()) {
    throw std::invalid_argument("argmax: empty vector");
  }
  size_t best_idx = 0;
  float best_val = values[0];
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] > best_val) {
      best_val = values[i];
      best_idx = i;
    }
  }
  return best_idx;
}

double top1_margin(std::span<const float> logits) {
  if (logits.size() < 2) {
    return 0.0;
  }
  double top1 = -std::numeric_limits<double>::infinity();
  double top2 = -std::numeric_limits<double>::infinity();
  for (float x : logits) {
    double v = static_cast<double>(x);
    if (v > top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    }
  }
  return top1 - top2;
}

double l1_mae(std::span<const float> a, std::span<const float> b) {
  check_same_nonempty(a, b, "l1_mae");
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
  }
  return sum / static_cast<double>(a.size());
}

double l2_rmse(std::span<const float> a, std::span<const float> b) {
  check_same_nonempty(a, b, "l2_rmse");
  double sum_sq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sum_sq += d * d;
  }
  return std::sqrt(sum_sq / static_cast<double>(a.size()));
}

double linf_max_abs(std::span<const float> a, std::span<const float> b) {
  check_same_nonempty(a, b, "linf_max_abs");
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
  check_same_nonempty(a, b, "cosine_similarity");
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double va = static_cast<double>(a[i]);
    double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  double denom = std::sqrt(na) * std::sqrt(nb);
  if (denom == 0.0) {
    return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
  }
  return std::clamp(dot / denom, -1.0, 1.0);
}

double slice_mae(std::span<const float> a, std::span<const float> b, size_t start, size_t count) {
  check_same_nonempty(a, b, "slice_mae");
  if (start + count > a.size() || count == 0) {
    return 0.0;
  }
  return l1_mae(a.subspan(start, count), b.subspan(start, count));
}

bool action_within_eps(std::span<const float> base, std::span<const float> cand, double eps) {
  return linf_max_abs(base, cand) <= eps;
}

bool gripper_sign_flip(float base_gripper, float cand_gripper) {
  int sb = (base_gripper >= 0.0f) ? 1 : -1;
  int sc = (cand_gripper >= 0.0f) ? 1 : -1;
  return sb != sc;
}

double percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  if (p <= 0.0) return values.front();
  if (p >= 100.0) return values.back();
  double rank = (p / 100.0) * static_cast<double>(values.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(rank));
  size_t hi = static_cast<size_t>(std::ceil(rank));
  double frac = rank - static_cast<double>(lo);
  return values[lo] + frac * (values[hi] - values[lo]);
}

}  // namespace qort
