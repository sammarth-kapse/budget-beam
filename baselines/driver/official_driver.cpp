// Runs the authors' DARTH, DARTH+, LAET and plain HNSW searches (DARTH repository,
// Faiss fork) on one query file, single thread: one untimed counting pass,
// then timed passes in a rotated order. Every search call is the authors'
// own function; this file only loads, times and writes.
//
//   bb_official_driver --index F --queries F.fvecs --gt F.ivecs --k 10
//                      --runs runs.txt --out DIR --reps 5 [--warmup 50]
//
// runs.txt, one run per line (name, mode, efSearch, then the mode's knobs):
//   NAME baseline EF                   their plain HNSW (hnsw_baseline's call)
//   NAME faiss EF                      the fork's stock IndexHNSW::search
//   NAME darth EF TARGET IPI MPI MODEL
//   NAME darth_plus EF TARGET IPI MPI MODEL
//   NAME laet EF THRESHOLD MULTIPLIER MODEL
//
// Writes DIR/NAME.ids.ivecs and DIR/NAME.ndist.ivecs (counting pass) and
// DIR/summary.json (per-pass seconds, layer-0 distances, id checks, and for
// darth_plus the seconds of its query-vector features over all queries, timed
// once outside the timed passes; the timed passes include that work).
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DeclarativeRecall.h>
#include <faiss/impl/HNSW.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include <omp.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <common/VectorDataLoader.h>
#include <competitors/laet/LAETPredictor.h>

#include "counting.h"
#include "summary.h"

namespace {

using faiss::idx_t;

struct Run {
  std::string name, mode, model;
  int ef = 0, ipi = 0, mpi = 0, threshold = 0;
  double target = 0;
  float multiplier = 0;
};

struct Queries {
  size_t n = 0, d = 0, k = 0;
  std::unique_ptr<float[]> x;
  std::vector<idx_t> gt;
  std::vector<float> gt_dist;
};

// One run's search state over a block of queries: output buffers, the
// authors' data manager over them, and the run's collector or predictor.
// Built before any clock starts, so model loading is never timed.
struct Prepared {
  std::vector<float> D;
  std::vector<idx_t> I;
  std::unique_ptr<faiss::DeclarativeRecallDataManager> manager;
  std::unique_ptr<faiss::DeclarativeRecallDataCollectorHNSW> collector;
  std::unique_ptr<faiss::DARTHPredictorHNSW> darth;
  std::unique_ptr<faiss::DARTHPlusPredictorHNSW> darth_plus;
  std::unique_ptr<faiss::LAETPredictorHNSW> laet;
  std::string model;  // the predictors take a mutable path
  size_t n = 0;
  const float* x = nullptr;
};

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<Run> read_runs(const std::string& path) {
  std::ifstream in(path);
  require(bool(in), "cannot read " + path);
  std::vector<Run> runs;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream f(line);
    Run r;
    f >> r.name >> r.mode >> r.ef;
    if (r.mode == "darth" || r.mode == "darth_plus")
      f >> r.target >> r.ipi >> r.mpi >> r.model;
    if (r.mode == "laet") f >> r.threshold >> r.multiplier >> r.model;
    require(!f.fail() && r.ef > 0, "bad run line: " + line);
    require(r.mode == "baseline" || r.mode == "faiss" || r.mode == "darth" ||
                r.mode == "darth_plus" || r.mode == "laet",
            "unknown mode: " + r.mode);
    runs.push_back(r);
  }
  require(!runs.empty(), "no runs in " + path);
  return runs;
}

std::unique_ptr<Prepared> prepare(const Run& run, const Queries& q, size_t n,
                                  const float* xb, idx_t nb) {
  auto p = std::make_unique<Prepared>();
  p->n = n;
  p->x = q.x.get();
  p->D.resize(n * q.k);
  p->I.resize(n * q.k);
  p->manager = std::make_unique<faiss::DeclarativeRecallDataManager>(
      p->D.data(), p->I.data(), const_cast<idx_t*>(q.gt.data()),
      const_cast<float*>(q.gt_dist.data()), n, q.d, q.k, q.x.get(), nullptr, xb, nb,
      const_cast<idx_t*>(q.gt.data()), q.k);
  p->model = run.model;
  if (run.mode == "baseline") {
    p->collector = std::make_unique<faiss::DeclarativeRecallDataCollectorHNSW>(
        p->manager.get(), INTERVAL_DISABLED_VALUE);
  } else if (run.mode == "darth") {
    p->darth = std::make_unique<faiss::DARTHPredictorHNSW>(
        p->manager.get(), run.target, run.ipi, run.mpi, false, p->model.data());
  } else if (run.mode == "darth_plus") {
    // As the pipeline: features first (the predictor reads the flag), then a
    // regression-only predictor with no conformal offsets (no --coverage).
    p->manager->precompute_query_dimension_features();
    p->darth_plus = std::make_unique<faiss::DARTHPlusPredictorHNSW>(
        p->manager.get(), run.target, run.ipi, run.mpi, false, p->model.data(), 0.0,
        0.0);
  } else if (run.mode == "laet") {
    p->laet = std::make_unique<faiss::LAETPredictorHNSW>(
        p->manager.get(), run.threshold, run.multiplier, p->model.data());
  }
  return p;
}

void search(faiss::IndexHNSWFlat* index, const Run& run, Prepared& p, idx_t k) {
  index->hnsw.efSearch = run.ef;
  float* D = p.D.data();
  idx_t* I = p.I.data();
  if (run.mode == "faiss") index->search(p.n, p.x, k, D, I);
  if (run.mode == "baseline") index->search_baseline(p.n, p.x, k, D, I, p.collector.get());
  if (run.mode == "darth") index->search_DARTH(p.n, p.x, k, D, I, p.darth.get());
  if (run.mode == "darth_plus") {
    // Their pipeline computes these before its clock starts; a served query
    // pays for them, so every timed pass does too.
    p.manager->precompute_query_dimension_features();
    index->search_DARTH_plus(p.n, p.x, k, D, I, p.darth_plus.get());
  }
  if (run.mode == "laet") index->search_LAET(p.n, p.x, k, D, I, p.laet.get());
}

std::map<std::string, std::string> parse_args(int argc, char** argv) {
  std::map<std::string, std::string> a = {{"k", "10"}, {"reps", "5"}, {"warmup", "50"}};
  for (int i = 1; i + 1 < argc; i += 2) {
    require(std::strncmp(argv[i], "--", 2) == 0, std::string("bad option ") + argv[i]);
    a[argv[i] + 2] = argv[i + 1];
  }
  for (const char* key : {"index", "queries", "gt", "runs", "out"})
    require(a.count(key), std::string("missing --") + key);
  return a;
}

}  // namespace

int main(int argc, char** argv) try {
  auto args = parse_args(argc, argv);
  omp_set_num_threads(1);  // set before any predictor sizes its worker pool
  const idx_t k = std::stoi(args["k"]);
  const int reps = std::stoi(args["reps"]);
  const std::string out = args["out"];

  std::unique_ptr<faiss::Index> owner(faiss::read_index(args["index"].c_str()));
  auto* index = dynamic_cast<faiss::IndexHNSWFlat*>(owner.get());
  require(index != nullptr, "expected an IndexHNSWFlat");
  auto* flat = dynamic_cast<faiss::IndexFlat*>(index->storage);
  require(flat != nullptr, "expected flat storage");

  Queries q;
  q.k = k;
  q.x.reset(fvecs_read(args["queries"].c_str(), &q.d, &q.n));
  require(q.d == size_t(index->d), "query and index dimensions differ");
  size_t gk, gn;
  std::unique_ptr<int[]> gt(ivecs_read(args["gt"].c_str(), &gk, &gn));
  require(gn == q.n && gk >= size_t(k), "ground truth does not match the queries");
  for (size_t i = 0; i < q.n; ++i)
    for (idx_t j = 0; j < k; ++j) {
      q.gt.push_back(gt[i * gk + j]);
      q.gt_dist.push_back(faiss::fvec_L2sqr(q.x.get() + i * q.d,
                                            flat->get_xb() + gt[i * gk + j] * q.d, q.d));
    }

  const auto runs = read_runs(args["runs"]);
  const size_t warm = std::min<size_t>(std::stoul(args["warmup"]), q.n);
  std::vector<std::unique_ptr<Prepared>> full, warmup;
  for (const auto& run : runs) {
    full.push_back(prepare(run, q, q.n, flat->get_xb(), index->ntotal));
    warmup.push_back(prepare(run, q, warm, flat->get_xb(), index->ntotal));
  }

  // Counting pass (untimed): every distance through the wrapped storage.
  std::vector<std::vector<int32_t>> ids(runs.size());
  std::vector<size_t> layer0(runs.size());
  bb_baselines::CountingStorage counting(index->storage);
  for (size_t r = 0; r < runs.size(); ++r) {
    faiss::Index* real = index->storage;
    index->storage = &counting;
    counting.counts.clear();
    faiss::hnsw_stats.reset();
    search(index, runs[r], *full[r], k);
    index->storage = real;
    layer0[r] = faiss::hnsw_stats.ndis;
    require(counting.counts.size() == q.n, "counting pass lost queries");
    ids[r].assign(full[r]->I.begin(), full[r]->I.end());
    std::vector<int32_t> nd(counting.counts.begin(), counting.counts.end());
    bb_baselines::write_ivecs(out + "/" + runs[r].name + ".ids.ivecs", ids[r].data(), q.n, k);
    bb_baselines::write_ivecs(out + "/" + runs[r].name + ".ndist.ivecs", nd.data(), q.n, 1);
  }

  // DARTH+'s query-vector features alone, once per run, outside the timed passes.
  std::vector<double> feature_seconds(runs.size(), 0.0);
  for (size_t r = 0; r < runs.size(); ++r) {
    if (runs[r].mode != "darth_plus") continue;
    const auto start = std::chrono::steady_clock::now();
    full[r]->manager->precompute_query_dimension_features();
    const auto stop = std::chrono::steady_clock::now();
    feature_seconds[r] = std::chrono::duration<double>(stop - start).count();
  }

  // Timed passes: pass p visits the runs rotated left by p * runs / reps.
  std::vector<std::vector<double>> seconds(runs.size());
  std::vector<bool> same(runs.size(), true);
  std::vector<std::vector<size_t>> orders;
  for (int p = 0; p < reps; ++p) {
    std::vector<size_t> order;
    const size_t shift = p * runs.size() / reps;
    for (size_t i = 0; i < runs.size(); ++i) order.push_back((i + shift) % runs.size());
    for (size_t r : order) {
      search(index, runs[r], *warmup[r], k);
      const auto start = std::chrono::steady_clock::now();
      search(index, runs[r], *full[r], k);
      const auto stop = std::chrono::steady_clock::now();
      seconds[r].push_back(std::chrono::duration<double>(stop - start).count());
      for (size_t i = 0; i < ids[r].size(); ++i)
        same[r] = same[r] && ids[r][i] == full[r]->I[i];
    }
    orders.push_back(order);
  }

  std::vector<bb_baselines::RunSummary> summaries;
  for (size_t r = 0; r < runs.size(); ++r)
    summaries.push_back({runs[r].name, runs[r].mode, runs[r].ef, layer0[r], same[r],
                         feature_seconds[r], seconds[r]});
  bb_baselines::write_summary(out + "/summary.json", q.n, k, reps, warm, omp_get_max_threads(),
                              summaries, orders);
  return 0;
} catch (const std::exception& e) {
  std::cerr << "bb_official_driver: " << e.what() << "\n";
  return 1;
}
