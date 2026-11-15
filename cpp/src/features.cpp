#include "bb/features.h"

#include <algorithm>
#include <cmath>

namespace bb {

namespace {

constexpr float kTiny = 1e-6f;
constexpr float kFrontierBand = 1.1f;

const char* const kNames[kNumFeatures] = {
    "stage",         "log2_list",   "log_ndist",      "log_nexp",
    "d1",            "dk",          "dk_minus_d1",    "dk_over_d1",
    "dk_drop",       "d1_drop",     "overlap_prev",   "stable",
    "overlap_first", "dk_over_first_dk", "first_mean", "first_min",
    "d_mid",         "frontier_close", "since_change", "stage_inserts",
    "worst_over_dk",
};

size_t overlap(const NodeId* a, size_t na, const NodeId* b, size_t nb) {
  size_t shared = 0;
  for (size_t i = 0; i < na; ++i) {
    shared += std::find(b, b + nb, a[i]) != b + nb;
  }
  return shared;
}

// Scored nodes outside the top-k that are still close to the k-th result.
size_t frontier_close(const Searcher& s, size_t n_top, float dk) {
  const float limit = dk * kFrontierBand;
  size_t count = 0;
  for (const Neighbor& r : s.results()) count += r.dist <= limit;
  count -= std::min(count, n_top);  // the top-k themselves are within the band
  // Pile entries are never closer than the worst result.
  if (s.worst() <= limit) count += s.pile().count_within(limit);
  return count;
}

}  // namespace

const char* feature_name(int index) { return kNames[index]; }

void scale_free(const float* in, float* out) {
  const float scale = std::max(in[kFirstMean], kTiny);
  for (int i = 0; i < kNumFeatures; ++i) out[i] = in[i];
  for (const int i : {kD1, kDk, kDkMinusD1, kDmid, kFirstMin}) out[i] = in[i] / scale;
}

void FeatureExtractor::reset() {
  prev_n_ = first_n_ = 0;
  stable_ = 0;
  has_prev_ = false;
}

void FeatureExtractor::extract(const Searcher& s, int stage, size_t list_size,
                               float* out) {
  const Neighbor* beam = s.topk();
  const size_t n_top = s.topk_size();
  const SearchStats& st = s.stats();

  std::array<NodeId, kMaxK> ids;
  for (size_t i = 0; i < n_top; ++i) ids[i] = beam[i].id();
  const float d1 = beam[0].dist;
  const float dk = beam[n_top - 1].dist;

  if (!has_prev_) {
    first_ids_ = ids;
    first_n_ = n_top;
    first_dk_ = dk;
    prev_d1_ = d1;
    prev_dk_ = dk;
  }
  const size_t ov_prev =
      has_prev_ ? overlap(ids.data(), n_top, prev_ids_.data(), prev_n_) : n_top;
  stable_ = (has_prev_ && ov_prev == n_top && n_top == prev_n_) ? stable_ + 1 : 0;

  out[kStage] = static_cast<float>(stage);
  out[kLog2List] = std::log2(static_cast<float>(list_size));
  out[kLogDist] = std::log(static_cast<float>(st.work.ndist));
  out[kLogExp] = std::log(static_cast<float>(st.work.nexp));
  out[kD1] = d1;
  out[kDk] = dk;
  out[kDkMinusD1] = dk - d1;
  out[kDkOverD1] = dk / std::max(d1, kTiny);
  out[kDkDrop] = (prev_dk_ - dk) / std::max(dk, kTiny);
  out[kD1Drop] = (prev_d1_ - d1) / std::max(d1, kTiny);
  out[kOverlapPrev] = static_cast<float>(ov_prev);
  out[kStable] = static_cast<float>(stable_);
  out[kOverlapFirst] = static_cast<float>(
      overlap(ids.data(), n_top, first_ids_.data(), first_n_));
  out[kDkOverFirstDk] = dk / std::max(first_dk_, kTiny);
  out[kFirstMean] = st.first_sum / static_cast<float>(std::max(st.first_n, 1u));
  out[kFirstMin] = st.first_min;
  out[kDmid] = beam[n_top / 2].dist;
  out[kFrontierClose] = std::log1p(static_cast<float>(frontier_close(s, n_top, dk)));
  out[kSinceChange] =
      std::log1p(static_cast<float>(st.work.ndist - st.last_topk_change));
  out[kStageInserts] = static_cast<float>(st.stage_topk_inserts);
  out[kWorstOverDk] = s.worst() / std::max(dk, kTiny);

  prev_ids_ = ids;
  prev_n_ = n_top;
  prev_d1_ = d1;
  prev_dk_ = dk;
  has_prev_ = true;
}

}  // namespace bb
