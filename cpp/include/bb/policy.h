// Stopping policies. After each stage the runner shows the policy a
// Checkpoint and asks which stage to run next (or to stop).
//
// Each policy also exposes its raw `score`, so Python can sweep the policy's
// knob over saved traces without re-running the model for every knob value.
#pragma once

#include <memory>
#include <vector>

#include "bb/features.h"
#include "bb/forest.h"

namespace bb {

constexpr int kStop = -1;

struct Checkpoint {
  const float* feats;       // kNumFeatures values from FeatureExtractor
  int stage;                // index of the stage that just finished
  int n_stages;             // length of the schedule
  uint32_t ndist;           // distance computations so far
  float price_scale = 1.f;  // load-dependent multiplier on the price
};

class Policy {
 public:
  virtual ~Policy() = default;
  // Returns the next stage index (> cp.stage) or kStop.
  virtual int next_stage(const Checkpoint& cp) const = 0;
  // The number the decision is based on; meaning depends on the policy.
  virtual float score(const Checkpoint& cp) const = 0;
};

// Budget Beam: continue while the best predicted recall gain per unit of
// extra work is at least the shared price lambda.
class BudgetBeamPolicy final : public Policy {
 public:
  // work_mult[s * n_horizons + h] = expected work(s + horizon h) / work(s).
  BudgetBeamPolicy(std::shared_ptr<const Forest> gain_model,
                   std::vector<int> horizons, std::vector<float> work_mult,
                   float lambda, bool jump, float price_growth = 1.f,
                   int max_stage = -1);
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // best gain per work

 private:
  float ratio_at(const Checkpoint& cp, size_t h) const;  // gain per work, horizon h

  std::shared_ptr<const Forest> model_;
  std::vector<int> horizons_;
  std::vector<float> work_mult_;
  float lambda_;
  bool jump_;  // true: jump straight to the best horizon; false: one step
  // Tail controls: the price is multiplied by price_growth at every
  // checkpoint, and the search never continues past max_stage (-1 = no cap).
  std::vector<float> stage_price_;
  int max_stage_;
};

// DARTH-style: stop once the predicted recall reaches a per-query target.
class RecallTargetPolicy final : public Policy {
 public:
  RecallTargetPolicy(std::shared_ptr<const Forest> recall_model, float target);
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // predicted recall

 private:
  std::shared_ptr<const Forest> model_;
  float target_;
};

// LAET-style: one prediction after the first stage picks the final list size.
class OneShotPolicy final : public Policy {
 public:
  // log2_grid[s] = log2(list size of stage s).
  OneShotPolicy(std::shared_ptr<const Forest> need_model,
                std::vector<float> log2_grid, float offset);
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // predicted log2(need)

 private:
  std::shared_ptr<const Forest> model_;
  std::vector<float> log2_grid_;
  float offset_;
};

// Patience: stop after the top-k has been unchanged for `patience` checkpoints.
class PatiencePolicy final : public Policy {
 public:
  explicit PatiencePolicy(int patience) : patience_(patience) {}
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // stable-checkpoint count

 private:
  int patience_;
};

}  // namespace bb
