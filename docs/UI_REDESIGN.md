# Budget Beam UI redesign

November 19, 2026. Codex owns UI design, implementation and verification. Use this plan alongside UI_CONTEXT.md for research constraints and UI_HANDOFF.md for the latest completed milestone. This plan supersedes the original single-example interaction on Results. Keep the larger U2 record explorer in the backlog and give the demo path priority.

## Ownership

Codex owns frontend presentation, interaction and UI tests. Claude owns search, backend, exports and numerical definitions. The November 20 data handoff defines the current contracts. Record discrepancies in CLAUDE_UI_DATA_REQUESTS.md.

## Starting point

The live checkout is ~/Code/budget-beam. The November 19 Terminal Playwright report says passed, and the generated Results and Live Search screenshots show the graphite design, an expanded drawer and the single-query controls. The VS Code browser launcher previously failed on this Mac. Reuse the working Chrome channel in Terminal if required. Preserve the existing uncommitted work. Treat data and research outputs as read-only inputs. Generate new derived assets separately.

The screenshot shows test query 711. At MS MARCO 1M HNSW, target 0.95, both methods reached recall@10 of 1.0 on this query. Budget Beam used 383 distance calculations and matched fixed ef used 1,154. The difference, 771, is the saving. The target is a mean across queries. The selected example need not land at 0.95. For this graph and target the Hard pool has 101 members and picks 2193. The Loss pool has 440 members. The present export has detailed replays for 39 distinct queries across all six targets. Its population size is 2,500.

## Interaction and wording

Results opens on All at MS MARCO HNSW, target 0.95. Both charts follow the selected group. Show one achieved mean recall and mean distance point per method, then the distance ratios and paired intervals against matched fixed ef for the same queries. Show the group definition, count, and availability. Keep the published benchmark below these charts with its own denominator and provenance. Individual query selection belongs on Live Search. Preserve replay access for legacy exports.

Use the existing matched fixed-ef comparison, which matches mean recall over the reporting population. Do not rematch on each subgroup. Hard means Budget Beam stops at a larger list size and retrieves more true neighbors. The existing Loss flag means more distance calculations OR lower recall. Expose it as “More work or lower recall” with separate flags for each condition. A query can be Hard and also cost more. These filters overlap.

Easy comprises the lowest quarter by plain-search distance count to reach its best recall. Typical savings comprises the middle half ranked by matched fixed-ef distances minus Budget Beam distances. The exporter breaks ties by test index and supplies membership, rules and representative eligibility. Random sample draws from the currently eligible group.

Live Search starts with a search bar, optional difficulty filter and held-out sample dropdown. Show the returned query text, ranked neighbors by method, exact nearest by vector, then the search path, decisions and method comparisons. Identify typed MS MARCO text as a custom query outside the benchmark. GIST supports held-out descriptor IDs. Check response identity on graph, target and query changes.

Navigation starts with the icon rail on each fresh page load, including when an old saved open preference exists. Keep state across in-app route changes on desktop. The existing orange diamond at the top is the toggle with a keyboard-accessible name, focus state, tooltip and expanded state. Preserve named rail links, Escape and narrow-screen overlay dismissal.

Retain the dark appearance. Make the population count and the actual query or answer the strongest elements. Move seeds, tie-breaking and instrumented timing methodology into accessible details. Keep loss flags, metric units, data-source labels and target meaning visible. Preserve the method colors, shapes, hollow tuned markers and oracle semantics.

## Execution order and acceptance

1. **Shell and navigation.** Implement and test the collapsed rail and diamond interaction across direct loads, keyboard use, in-app navigation and narrow overlays. Record a fresh screenshot. This can ship independently.
2. **Results groups.** Read the verified group file, handle missing groups and legacy exports, and check both charts across all four graphs, targets and groups. Keep published comparisons independent of group selection.
3. **Live Search.** Reuse the same membership index. Ship group → query → Run → ranked neighbors → charts end to end. Verify two distinct queries from one group, a direct ID, random selection, graph switches and pending/error states. Check returned top-k against the actual search output. Enable the secondary custom input only when an existing endpoint supports it. Where an asset is unavailable, document it and preserve the working ID-based flow.
4. **Demo and dark UI review.** Walk through All → Hard → one query → retrieved passages → work/recall tradeoff. Check keyboard and focus, narrow layout and the three existing desktop viewport sizes. Run the production build, relevant data tests and Playwright. Inspect real screenshots of Results and Live Search. Update UI_CONTEXT.md for decisions that changed and UI_HANDOFF.md for changed files, exact tests, screenshots, limitations and the next action. Keep older screenshot and test results labeled as baseline.

Run each milestone through its acceptance checks. Split a Codex thread after the handoff for navigation, Results, or Live Search. Keep an active failure and its fix together. Hand off mid-milestone only with a reproducible failure and named next step. For design review in Chat, attach the handoff and current screenshots if the repository is inaccessible. A new session normally needs the plan and latest handoff, plus the source files for its milestone. Consult the original Claude documents for unresolved research questions.
