// The live loop on the SSD search (task K1-a); the passes are in
// bb/ssd_timed_search.h.
//
// run_query_ssd is run_query (bb/runner.h) on an SsdSearcher: the same stages,
// features (FeatureExtractor) and policy calls (one decision code path), with no
// trace sink and no load scaling. run_query_ssd_probed adds the clocks of
// run_query_probed; its loop is compiled separately, so the timed loop holds no
// clock or counter. tests/test_ssd.py checks both against the in-RAM loops.
#pragma once

#include <vector>

#include "bb/features.h"
#include "bb/graph.h"
#include "bb/policy.h"
#include "bb/runner.h"
#include "bb/ssd_searcher.h"

namespace bb {

QueryResult run_query_ssd(SsdSearcher& searcher, FeatureExtractor& features,
                          const std::vector<int>& schedule, const Policy* policy,
                          const float* query, int32_t* out_ids, float* out_dists);

QueryResult run_query_ssd_probed(SsdSearcher& searcher, FeatureExtractor& features,
                                 const std::vector<int>& schedule, const Policy* policy,
                                 const float* query, QueryProbe& out);

}  // namespace bb
