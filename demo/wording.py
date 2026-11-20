"""Screen phrases the backend writes in more than one place, kept here so they stay
identical (round 2 wording fix). No imports: the fallback figure uses them too."""

TEST_QUERIES = "test queries (not used to train the model or choose its settings)"
MATCHED_NOTE = "Fixed ef is matched to Budget Beam's recall on these same test queries."
# Shown wherever a method is described (meta.method_notes beside meta.method_labels).
METHOD_NOTES = {"fixed_matched": MATCHED_NOTE}
