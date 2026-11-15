#include "bb/policy.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace bb {

// ---- Budget Beam ---------------------------------------------------------

BudgetBeamPolicy::BudgetBeamPolicy(std::shared_ptr<const Forest> gain_model,
                                   std::vector<int> horizons,
                                   std::vector<float> work_mult, float lambda,
                                   bool jump, float price_growth, int max_stage,
                                   bool scale_free)
    : model_(std::move(gain_model)),
      horizons_(std::move(horizons)),
      work_mult_(std::move(work_mult)),
      lambda_(lambda),
      jump_(jump),
      max_stage_(max_stage),
      scale_free_(scale_free) {
  const size_t n_stages = work_mult_.size() / horizons_.size();
  float scale = 1.f;
  for (size_t s = 0; s < n_stages; ++s, scale *= price_growth) {
    stage_price_.push_back(lambda_ * scale);
  }
}

float BudgetBeamPolicy::ratio_at(const Checkpoint& cp, size_t h) const {
  // Model input = search features + log2(horizon) + log(expected work ratio).
  float x[kNumFeatures + 2];
  if (scale_free_) {
    bb::scale_free(cp.feats, x);
  } else {
    std::copy(cp.feats, cp.feats + kNumFeatures, x);
  }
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

int BudgetBeamPolicy::model_calls(const Checkpoint& cp) const {
  const int n_horizons = static_cast<int>(horizons_.size());
  if (max_stage_ >= 0 && cp.stage >= max_stage_) return 0;
  if (jump_) return n_horizons;
  // Step mode stops evaluating at the first horizon worth its price.
  const float price = stage_price_[cp.stage] * cp.price_scale;
  for (int h = 0; h < n_horizons; ++h) {
    if (ratio_at(cp, static_cast<size_t>(h)) >= price) return h + 1;
  }
  return n_horizons;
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
                             std::vector<float> log2_lists, std::vector<int> lists,
                             float offset, bool plain)
    : model_(std::move(need_model)),
      log2_lists_(std::move(log2_lists)),
      lists_(std::move(lists)),
      offset_(offset),
      plain_(plain) {}

float OneShotPolicy::score(const Checkpoint& cp) const {
  return static_cast<float>(model_->predict(cp.feats));
}

size_t OneShotPolicy::choose(const Checkpoint& cp) const {
  const float want = score(cp) + offset_;
  const auto it = std::lower_bound(log2_lists_.begin(), log2_lists_.end(), want);
  return std::min(static_cast<size_t>(it - log2_lists_.begin()), log2_lists_.size() - 1);
}

int OneShotPolicy::next_stage(const Checkpoint& cp) const {
  if (plain_ || cp.stage != 0) return kStop;  // the single prediction was already used
  const int target = std::min(static_cast<int>(choose(cp)), cp.n_stages - 1);
  return target > 0 ? target : kStop;
}

int OneShotPolicy::finish_list(const Checkpoint& cp) const {
  return plain_ && cp.stage == 0 ? lists_[choose(cp)] : 0;
}

// ---- Patience ---------------------------------------------------------------

namespace {
constexpr float kMaxShare = 0.99f;  // keeps the fractional part below the next count
}  // namespace

float PatiencePolicy::score(const Checkpoint& cp) const {
  const float since = std::expm1(cp.feats[kSinceChange]);
  const float share = since / static_cast<float>(std::max(cp.ndist, 1u));
  return cp.feats[kStable] + std::min(std::max(share, 0.f), kMaxShare);
}

int PatiencePolicy::next_stage(const Checkpoint& cp) const {
  return score(cp) >= patience_ ? kStop : cp.stage + 1;
}

}  // namespace bb
