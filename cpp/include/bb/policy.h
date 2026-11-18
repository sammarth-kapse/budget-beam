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
  // Asked at the first checkpoint only. A positive list size ends the query
  // with one plain stage to that size, with no checkpoints after it (a size at
  // or below the current one stops at once); 0 follows the schedule.
  virtual int finish_list(const Checkpoint&) const { return 0; }
  // Forest evaluations the runner's calls at this checkpoint make (finish_list
  // at the first checkpoint, then next_stage unless it finished). Reporting
  // only: the live loop never calls it.
  virtual int model_calls(const Checkpoint&) const { return 0; }
};

// Budget Beam: continue while the best predicted recall gain per unit of
// extra work is at least the shared price lambda.
class BudgetBeamPolicy final : public Policy {
 public:
  // work_mult[s * n_horizons + h] = expected work(s + horizon h) / work(s).
  BudgetBeamPolicy(std::shared_ptr<const Forest> gain_model,
                   std::vector<int> horizons, std::vector<float> work_mult,
                   float lambda, bool jump, float price_growth = 1.f,
                   int max_stage = -1, bool scale_free = false);
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // best gain per work
  int model_calls(const Checkpoint& cp) const override;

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
  bool scale_free_;  // variant E3: the model sees bb::scale_free(features)
};

// DARTH-style: stop once the predicted recall reaches a per-query target.
class RecallTargetPolicy final : public Policy {
 public:
  RecallTargetPolicy(std::shared_ptr<const Forest> recall_model, float target);
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // predicted recall
  int model_calls(const Checkpoint&) const override { return 1; }

 private:
  std::shared_ptr<const Forest> model_;
  float target_;
};

// LAET-style: one prediction after the first stage picks the final list
// size: the first entry of `lists` whose log2 (log2_lists) is at least the
// predicted log2(need) plus the offset, or the last entry.
//   plain = true:  `lists` holds every list size the search may end at; the
//                  search finishes with one plain stage to the chosen size.
//   plain = false: `lists` is the checkpoint grid, and the search steps
//                  through the schedule to the chosen stage (staged variant).
class OneShotPolicy final : public Policy {
 public:
  OneShotPolicy(std::shared_ptr<const Forest> need_model, std::vector<float> log2_lists,
                std::vector<int> lists, float offset, bool plain);
  int next_stage(const Checkpoint& cp) const override;
  int finish_list(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;  // predicted log2(need)
  // One prediction at the first checkpoint, in finish_list (plain) or
  // next_stage (staged); none after it.
  int model_calls(const Checkpoint& cp) const override { return cp.stage == 0 ? 1 : 0; }

 private:
  size_t choose(const Checkpoint& cp) const;  // index into lists_

  std::shared_ptr<const Forest> model_;
  std::vector<float> log2_lists_;
  std::vector<int> lists_;
  float offset_;
  bool plain_;
};

// Patience: stop once the top-k has been unchanged for `patience` checkpoints.
// The score is the count of such checkpoints plus the share of the work done
// since the top-k last changed (capped below 1), so a whole-number knob is
// the classic rule and a fractional one lies between two whole numbers.
class PatiencePolicy final : public Policy {
 public:
  explicit PatiencePolicy(float patience) : patience_(patience) {}
  int next_stage(const Checkpoint& cp) const override;
  float score(const Checkpoint& cp) const override;

 private:
  float patience_;
};

// Never stops and calls no model: with a schedule that ends where a query
// should stop, the live loop runs FeatureExtractor at every checkpoint and
// nothing else (the `overhead` step's features arm, task IMP-O).
class ContinuePolicy final : public Policy {
 public:
  int next_stage(const Checkpoint& cp) const override { return cp.stage + 1; }
  float score(const Checkpoint&) const override { return 0.f; }
};

}  // namespace bb
