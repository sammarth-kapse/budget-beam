"""Screen phrases the backend writes in more than one place, kept here so they stay
identical (round 2 wording fix). No imports: the fallback figure uses them too."""

TEST_QUERIES = "test queries (not used to train the model or choose its settings)"
MATCHED_NOTE = "Fixed ef is matched to Budget Beam's recall on these same test queries."
# Shown wherever a method is described (meta.method_notes beside meta.method_labels).
METHOD_NOTES = {"fixed_matched": MATCHED_NOTE}

# Load Test page (task B1). Plain labels for the methods served under load; the ids are
# the app's (demo/methods.py), budget_beam+load_control is the recorded `loaded` row's.
LOADTEST_LABELS = {
    "fixed": "fixed ef",
    "budget_beam": "Budget Beam (default configuration)",
    "budget_beam+load_control": "Budget Beam with load control (searches less when the "
                                "queue is long; gives up some recall by design)",
    "one_shot_chosen": "one-shot at its chosen cap for this target (tuned)",
    "one_shot": "one-shot (LAET-style)",
}
LOADTEST_RECORDED = "recorded, quiet machine (quiet run 2, Nov 15)"
LOADTEST_REAL = "this laptop, real load; not a committed quiet-machine record"
LOADTEST_NOT_QUIET = "not a quiet machine"
LOADTEST_ENGINE = "no web server; requests come from a timetable in the same program"
LOADTEST_ENGINE_CLOSED = "no web server; the users are threads in the same program"
LOADTEST_OPEN = ("requests arrive on a timetable whatever the server does (open loop); "
                 "latency includes the time a request waits in the queue")
LOADTEST_CLOSED = ("N users each waiting for their answer (closed loop: the users slow down "
                   "when the server does)")
# Task B2: shown on every closed-loop block and beside load control's capacity.
LOADTEST_CLOSED_NOTE = ("N users each waiting; do not compare these milliseconds with the "
                        "timetable view")
LOADTEST_NOT_COMPARABLE = ("load control shortens searches when the queue is long, so this is "
                           "not its capacity at equal recall")
LOADTEST_KNOB_SOURCE = {
    "calibration": "set on the calibration queries (not the test queries)",
    "matched": "set on the calibration queries, then made more thorough until its recall on "
               "the served requests is at least fixed ef's",
    "load_control": "Budget Beam's matched setting; under load it searches less by design",
}
# The experiments' screen names (app/server/engine.py serves the same): the four graphs
# of the headline, then task K1's SSD experiment (Results, Live and a separate Overview
# row; never on the Load Test page, which lists its own experiments).
GRAPH_LABELS = {"msmarco1m": "MS MARCO 1M · HNSW", "msmarco1m_nsg": "MS MARCO 1M · NSG",
                "msmarco1m_vamana": "MS MARCO 1M · Vamana", "gist1m": "GIST1M · HNSW",
                "msmarco1m_vamana_ssd": "MS MARCO 1M · Vamana · SSD, real reads"}
HEADLINE_GRAPHS = ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m")
# Task K1-b: shown on every block of an SSD experiment (storage: ssd, DECISIONS 69).
SSD_NOTE = ("Each expanded node is read from the SSD, uncached, one read at a time. "
            "Distances use vectors held in memory, so this is not DiskANN.")
SSD_TIME_LABEL = "timed on this laptop, node reads uncached"
NOT_RUN_FOR_GRAPH = "not run for this graph"
# Task UI-EB: the bge-base experiments (EB1, DECISIONS 71), Results page only: never in the
# live engine (GRAPH_LABELS), the Overview (HEADLINE_GRAPHS) or the Load Test page.
EMBEDDING_LABELS = {"msmarco1m_bgebase": "MS MARCO 1M · HNSW · bge-base",
                    "msmarco1m_bgebase_nsg": "MS MARCO 1M · NSG · bge-base",
                    "msmarco1m_bgebase_vamana": "MS MARCO 1M · Vamana · bge-base"}
EMBEDDING_NOTE = "a separate run from bge-small, not paired: compare ratios within one embedding"
FAISS_HNSW_ONLY = ("plain search is checked against Faiss HNSW only on this graph (hnswlib was "
                   "not timed beside it, DECISIONS 72)")
NOT_RUN_FOR_EMBEDDING = "not run for this embedding"
