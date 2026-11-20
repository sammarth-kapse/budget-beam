// Apply only to explanatory copy from the export. IDs, passages and query text are data.
export const POPULATION = "test queries (not used to train the model or choose its settings)";
export const MATCHED = "fixed ef (matched)";
export const MATCH_NOTE = "Fixed ef is matched to Budget Beam's recall on these same test queries.";

export function screenText(value: string): string {
  return value
    .replace(/ *\(the export's hard pick pool\)/g, "")
    .replace(/half[ -]B:\s*(?=all )/gi, "")
    .replace(/(?:half[ -]B|held-out)(?: \(held-out\))? quer(y|ies)/gi, "test quer$1")
    .replace(/half[ -]B[’']s recall/gi, "recall on test queries")
    .replace(/half[ -]B|held-out/gi, "test queries")
    .replace(/every test query (?=\()/gi, "all test queries ")
    .replace(/test quer(?:y|ies)(?:, | \()(?:never used to train or tune|not used to train the model or choose its settings)\)?/gi, POPULATION)
    .replace(/half[ -]A (knob|knobs|price|cap)/gi, "$1 chosen on calibration queries")
    .replace(/half[ -]A/gi, "calibration queries")
    .replace(/matched fixed ef/gi, MATCHED);
}

export function ruleText(rule: string, note = MATCH_NOTE) {
  let text = screenText(rule);
  if (!text.includes(POPULATION)) {
    text = text.replace(/\ball test queries\b/i, `all ${POPULATION}`);
  }
  return text.includes(MATCHED) && !text.includes(note) ? `${text}${/[.!?]$/.test(text) ? "" : "."} ${note}` : text;
}
