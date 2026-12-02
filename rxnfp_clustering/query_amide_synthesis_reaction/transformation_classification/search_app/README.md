# ModelSEED Functional-Group Transformation (FGT) Search Prototype

A self-contained, indexed SQLite database, direction-canonicalised reaction fingerprint store, Python search API, and lightweight local web demo built on top of the ModelSEED Functional-Group Transformation census (`fg_panel.py`, `transformation_signatures.tsv`, `transformation_assignments.tsv`).

## Environment

Uses the existing `palm` Conda environment (which already provides `rdkit`, `numpy`, `drfp`, `pandas`, and `pytest`) plus Python stdlib (`sqlite3`, `http.server`, `json`, `urllib.parse`):

```bash
PY=/nfs/lambda_stor_01/homes/rzhu/miniforge3/envs/palm/bin/python
```

## Quick Start

### 1. Rebuild the SQLite Index & Fingerprint Store

```bash
$PY build_index.py --workers 16
# Fast SQLite-only rebuild (reuses fingerprints.npz):
$PY build_index.py --db-only
```

Generates:
- `transformation_search.db` — SQLite database with indexed tables (`transformation_types`, `reactions`, `transformation_tokens`, `reaction_cofactors`), including `exact_cofactor_tags`, `energy_coupling`, `has_wildcard`, and `stripped_rxn_smiles`.
- `fingerprints.npz` — direction-canonicalised 2048-bit packed DRFP (`uint8`, 256 bytes/reaction) and chiral L2-normalised 2048-dim ECFP4-diff (`float32`) for **both** full and cofactor-stripped reaction SMILES, plus aligned precomputed RXNFP embeddings (`shift_rxnfp_modelseed.npy`) where available.

> **Note on RXNFP vs. DRFP/Hybrid:** DRFP Tanimoto and Hybrid cosine are computed on direction-canonicalised reaction SMILES and work for **both** database `rxn_id` seeds and arbitrary custom reaction SMILES. RXNFP cosine uses the precomputed `shift_rxnfp_modelseed.npy` embeddings (DB orientation) and is available for database `rxn_id` seeds that appear in `shift_modelseed.parquet`.

### 2. Run the Test Suite

```bash
$PY -m pytest -v test_search_app.py
```

### 3. Launch the Local Web Demo

```bash
$PY server.py --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser. The server binds strictly to loopback (`127.0.0.1`), opens SQLite in read-only mode (`?mode=ro`), enforces strict CSP/clickjacking/nosniff headers, validates all inputs, and applies per-IP rate limiting.

## Database Schema

- **`transformation_types`**: `transformation_id` (PK), `signature`, `human_label`, `n_reactions`, `n_tokens`, `top_ec3`, `top_ec3_frac`, `cofactor_summary`, `example_rxn_ids`
- **`reactions`**: `rxn_id` (PK), `status`, `transformation_id`, `written_opposite_to_label`, `residual`, `cofactor_tags`, `net_delta_db_direction`, `ec`, `name`, `definition`, `rxn_smiles`, `canonical_rxn_smiles`, `fp_idx`
- **`transformation_tokens`**: `transformation_id`, `token`, `sign` (`+1` or `-1`), indexed on `(token, sign)` and `transformation_id`
- **`reaction_cofactors`**: `rxn_id`, `cofactor_tag`, `sign`, indexed on `cofactor_tag` and `rxn_id`

## HTTP API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/stats` | Index counts, available FG tokens, and cofactor tags |
| `GET` | `/api/types` | Search transformation types (`q`, `transformation_id`, `ec3`, `include_plus`, `include_minus`, `cofactor_tag`, `direction_agnostic`, `limit`, `offset`) |
| `GET` | `/api/types/<T00001>/reactions` | Paginated reactions in a transformation type (`cofactor_tag`, `ec`, `text`, `limit`, `offset`) |
| `POST` | `/api/classify` | Classify a reaction SMILES via `fg_panel` and return matching DB reactions |
| `POST` | `/api/similar` | Within-type similarity search from `rxn_id` or custom `rxn_smiles` (`metric`: `hybrid` \| `drfp` \| `rxnfp` \| `substrate` \| `combined`, `top_k`, `same_cofactor`, `strip_cofactors`, `energy_coupling`, `exclude_uncoupled_hydrolysis`, `include_wildcards`, `broaden`) |
