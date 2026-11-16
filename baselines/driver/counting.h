// Counts every distance a Faiss HNSW search computes, per query.
//
// Used only in the driver's untimed counting pass: the wrapper sits between
// the HNSW index and its flat storage, so the counts include the upper-layer
// descent, which the authors' own counter (HNSWStats::ndis) leaves out.
#ifndef BB_BASELINES_COUNTING_H_
#define BB_BASELINES_COUNTING_H_

#include <faiss/Index.h>
#include <faiss/impl/DistanceComputer.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace bb_baselines {

// One query per set_query call, in call order (the pass runs on one thread).
class CountingDistanceComputer : public faiss::DistanceComputer {
 public:
  CountingDistanceComputer(faiss::DistanceComputer* inner,
                           std::vector<int64_t>* counts)
      : inner_(inner), counts_(counts) {}

  void set_query(const float* x) override {
    counts_->push_back(0);
    inner_->set_query(x);
  }
  float operator()(faiss::idx_t i) override {
    ++counts_->back();
    return (*inner_)(i);
  }
  void distances_batch_4(const faiss::idx_t a, const faiss::idx_t b,
                         const faiss::idx_t c, const faiss::idx_t d,
                         float& da, float& db, float& dc, float& dd) override {
    counts_->back() += 4;
    inner_->distances_batch_4(a, b, c, d, da, db, dc, dd);
  }
  float symmetric_dis(faiss::idx_t i, faiss::idx_t j) override {
    return inner_->symmetric_dis(i, j);
  }

 private:
  std::unique_ptr<faiss::DistanceComputer> inner_;
  std::vector<int64_t>* counts_;
};

// Forwards to the real storage; only its distance computers differ.
class CountingStorage : public faiss::Index {
 public:
  explicit CountingStorage(faiss::Index* inner)
      : faiss::Index(inner->d, inner->metric_type), inner_(inner) {
    ntotal = inner->ntotal;
    is_trained = inner->is_trained;
  }

  void add(faiss::idx_t, const float*) override {
    throw std::logic_error("CountingStorage is read-only");
  }
  void reset() override { throw std::logic_error("CountingStorage is read-only"); }
  void search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
              faiss::idx_t* labels,
              const faiss::SearchParameters* params) const override {
    inner_->search(n, x, k, distances, labels, params);
  }
  void reconstruct(faiss::idx_t key, float* recons) const override {
    inner_->reconstruct(key, recons);
  }
  faiss::DistanceComputer* get_distance_computer() const override {
    return new CountingDistanceComputer(inner_->get_distance_computer(), &counts);
  }

  mutable std::vector<int64_t> counts;  // distances per query, in query order

 private:
  faiss::Index* inner_;
};

}  // namespace bb_baselines

#endif  // BB_BASELINES_COUNTING_H_
