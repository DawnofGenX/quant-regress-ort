#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace qort {

// Numerically stable softmax using log-sum-exp shift.
std::vector<double> softmax_logsumexp(std::span<const float> logits);

// Forward KL divergence D_KL(P_base || P_cand) in nats from probability vectors.
double kl_divergence(std::span<const double> p_base, std::span<const double> p_cand, double eps = 1e-12);

// Jensen-Shannon divergence JS(P_base || P_cand) in nats (bounded in [0, ln(2)]).
double js_divergence(std::span<const double> p_base, std::span<const double> p_cand, double eps = 1e-12);

size_t argmax(std::span<const float> values);
double top1_margin(std::span<const float> logits);

double l1_mae(std::span<const float> a, std::span<const float> b);
double l2_rmse(std::span<const float> a, std::span<const float> b);
double linf_max_abs(std::span<const float> a, std::span<const float> b);
double cosine_similarity(std::span<const float> a, std::span<const float> b);
double slice_mae(std::span<const float> a, std::span<const float> b, size_t start, size_t count);

bool action_within_eps(std::span<const float> base, std::span<const float> cand, double eps);
// Returns true if gripper sign flips across 0 (strict sign change).
bool gripper_sign_flip(float base_gripper, float cand_gripper);

// Linear-interpolated percentile p in [0, 100] on unsorted input.
double percentile(std::vector<double> values, double p);

}  // namespace qort
