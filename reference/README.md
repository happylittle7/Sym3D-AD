# Historical numerical records

These files were copied unchanged from the research backup:

| File | Original record |
|---|---|
| `asn_test_stats.json` | `out_casl_sym_fusion/results.json` |
| `asn_train_stats.json` | `out_casl_sym_fusion_train/results.json` |
| `r3d_test_stats.json` | `out_r3d_casl_sym_fusion/results.json` |

Per-category `best_alpha` fields in these historical files are oracle summaries
and are **not** the fixed-weight reported method. `sanity_check=MISMATCH` can
reflect the old top-10% versus top-2% comparison; see the reproduction guide.
The new CLI does not choose a different alpha independently for each test category.

Recalculate means and LOCO with `python tools/audit_reference.py`.
