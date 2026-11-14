#include "bb/policy.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace bb {

// ---- Budget Beam ---------------------------------------------------------

BudgetBeamPolicy::BudgetBeamPolicy(std::shared_ptr<const Forest> gain_model,
                                   std::vector<int> horizons,
                                   std::vector<float> work_mult, float lambda,
                                   bool jump, float price_growth, int max_stage)
    : model_(std::move(gain_model)),
      horizons_(std::move(horizons)),
      work_mult_(std::move(work_mult)),
      lambda_(lambda),
      jump_(jump),
      max_stage_(max_stage) {
  const size_t n_stages = work_mult_.size() / horizons_.size();
  float scale = 1.f;
  for (size_t s = 0; s < n_stages; ++s, scale *= price_growth) {
    stage_price_.push_back(lambda_ * scale);
  }
}

float BudgetBeamPolicy::ratio_at(const Checkpoint& cp, size_t h) const {
  // Model input = search features + log2(horizon) + log(expected work ratio).
  float x[kNumFeatures + 2];
  std::copy(cp.feats, cp.feats + kNumFeatures, x);
  const float mult = work_mult_[size_t(cp.stage) * horizons_.size() + h];
  x[kNumFeatures] = std::log2(static_cast<float>(horizons_[h]));
  x[kNumFeatures + 1] = std::log(mult);
  const float gain = std::max(static_cast<float>(model_->predict(x)), 0.f);
  const float extra_work = static_cast<float>(cp.ndist) * (mult - 1.f) + 1e-9f;
  return gain / extra_work;
}

float BudgetBeamPolicy::score(const Checkpoint& cp) const {
  float best = 0;
  for (size_t h = 0; h < horizons_.size(); ++h) best = std::max(best, ratio_at(cp, h));
  return best;
}

int BudgetBeamPolicy::next_stage(const Checkpoint& cp) const {
  if (max_stage_ >= 0 && cp.stage >= max_stage_) return kStop;
  const float price = stage_price_[cp.stage] * cp.price_scale;
  if (!jump_) {
    // One horizon worth its price is enough to continue, so stop evaluating
    // as soon as one passes. Same decision as comparing the maximum.
    for (size_t h = 0; h < horizons_.size(); ++h) {
      if (ratio_at(cp, h) >= price) return cp.stage + 1;
    }
    return kStop;
  }
  float best = 0;
  int horizon = 1;
  for (size_t h = 0; h < horizons_.size(); ++h) {
    const float ratio = ratio_at(cp, h);
    if (ratio > best) {
      best = ratio;
      horizon = horizons_[h];
    }
  }
  if (best < price) return kStop;
  const int last = max_stage_ >= 0 ? std::min(max_stage_, cp.n_stages - 1)
                                   : cp.n_stages - 1;
  return std::min(cp.stage + horizon, last);
}

// ---- DARTH-style recall target --------------------------------------------

RecallTargetPolicy::RecallTargetPolicy(std::shared_ptr<const Forest> recall_model,
                                       float target)
    : model_(std::move(recall_model)), target_(target) {}

float RecallTargetPolicy::score(const Checkpoint& cp) const {
  return static_cast<float>(model_->predict(cp.feats));
}

int RecallTargetPolicy::next_stage(const Checkpoint& cp) const {
  return score(cp) >= target_ ? kStop : cp.stage + 1;
}

// ---- LAET-style one-shot ----------------------------------------------------

OneShotPolicy::OneShotPolicy(std::shared_ptr<const Forest> need_model,
                             std::vector<float> log2_grid, float offset)
    : model_(std::move(need_model)),
      log2_grid_(std::move(log2_grid)),
      offset_(offset) {}

float OneShotPolicy::score(const Checkpoint& cp) const {
  return static_cast<float>(model_->predict(cp.feats));
}

int OneShotPolicy::next_stage(const Checkpoint& cp) const {
  if (cp.stage != 0) return kStop;  // the single prediction was already used
  const float want = score(cp) + offset_;
  const auto it = std::lower_bound(log2_grid_.begin(), log2_grid_.end(), want);
  const int target = std::min(static_cast<int>(it - log2_grid_.begin()),
                              cp.n_stages - 1);
  return target > 0 ? target : kStop;
}

// ---- Patience ---------------------------------------------------------------

float PatiencePolicy::score(const Checkpoint& cp) const { return cp.feats[kStable]; }

int PatiencePolicy::next_stage(const Checkpoint& cp) const {
  return score(cp) >= static_cast<float>(patience_) ? kStop : cp.stage + 1;
}

}  // namespace bb
