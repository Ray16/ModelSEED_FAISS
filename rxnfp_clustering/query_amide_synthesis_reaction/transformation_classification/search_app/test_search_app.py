"""Comprehensive pytest suite for the ModelSEED FGT Search Prototype."""
from __future__ import annotations

import http.client
import json
import sqlite3
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from fingerprints import (
    compute_drfp_packed,
    compute_ecfp4_diff,
    flip_rxn_smiles,
    hybrid_cosine_batch,
)
from search_engine import TransformationSearchEngine, ValidationError
from server import FGTSearchHTTPServer, create_server

DB_PATH = APP_DIR / "transformation_search.db"
FP_PATH = APP_DIR / "fingerprints.npz"

GLUTARATE_CADAVERINE_ATP_AMP = (
    "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+]."
    "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
    ">>"
    "O=C([O-])CCCC(=O)NCCCCC[NH3+]."
    "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])[O-])[C@@H](O)[C@H]1O."
    "O=P([O-])([O-])OP(=O)([O-])O"
)


@pytest.fixture(scope="module")
def engine():
    eng = TransformationSearchEngine(db_path=DB_PATH, fp_path=FP_PATH, read_only=True)
    yield eng
    eng.close()


@pytest.fixture(scope="module")
def http_server():
    srv = create_server(
        host="127.0.0.1",
        port=0,
        db_path=DB_PATH,
        fp_path=FP_PATH,
        rate_limit_rpm=500,
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield ("127.0.0.1", port)
    finally:
        srv.shutdown()
        srv.server_close()
        srv.engine.close()
        thread.join(timeout=5)


def _request(
    addr: tuple[str, int],
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=15)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


# ------------------------------------------------------------------
# 1. Database & Fingerprint Integrity
# ------------------------------------------------------------------
AMIDE_LIGASE_SIG = "+amide, -amine_primary, -carboxylic_acid"


def test_db_integrity_and_indexes(engine: TransformationSearchEngine):
    stats = engine.get_stats()
    assert stats["n_transformation_types"] == 3049
    assert stats["n_reactions_total"] == 33246
    assert stats["n_reactions_classified"] == 29221
    assert stats["n_reactions_exact"] == 21459
    assert stats["n_reactions_wildcard"] == 7762
    assert stats["n_rxnfp_available"] > 25000

    conn = engine._get_conn()
    indexes = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    assert "idx_tokens_token_sign" in indexes
    assert "idx_tokens_tid" in indexes
    assert "idx_cofactors_tag" in indexes
    assert "idx_rxn_tid" in indexes
    assert "idx_rxn_wildcard" in indexes

    # Verify read-only mode rejects writes
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM reactions WHERE rxn_id = 'rxn05123'")


def test_fingerprint_store_and_hybrid_math(engine: TransformationSearchEngine):
    assert engine.drfp_packed.shape == (29221, 256)
    assert engine.drfp_packed.dtype == np.uint8
    assert engine.ecfp4_diff_unit.shape == (29221, 2048)
    assert engine.ecfp4_diff_unit.dtype == np.float32
    assert engine.stripped_drfp_packed.shape == (29221, 256)
    assert engine.stripped_ecfp4_diff_unit.shape == (29221, 2048)

    # Verify hybrid_cosine_batch matches explicit [ECFP4-diff || DRFP] L2-normalised cosine
    smi_a = "CCO.CC(=O)O>>CCOC(=O)C.O"
    smi_b = "CCCO.CC(=O)O>>CCCOC(=O)C.O"
    ua, na = compute_ecfp4_diff(smi_a)
    ub, nb = compute_ecfp4_diff(smi_b)
    pa, popa = compute_drfp_packed([smi_a])
    pb, popb = compute_drfp_packed([smi_b])

    fast_cos = float(
        hybrid_cosine_batch(
            ua, na, pa[0], int(popa[0]), ub[None, :], np.array([nb], np.float32), pb, popb
        )[0]
    )
    ba = np.unpackbits(pa[0]).astype(np.float32)
    bb = np.unpackbits(pb[0]).astype(np.float32)
    ha = np.concatenate([ua * na, ba])
    hb = np.concatenate([ub * nb, bb])
    exact_cos = float((ha @ hb) / (np.linalg.norm(ha) * np.linalg.norm(hb)))
    assert abs(fast_cos - exact_cos) < 1e-5


def test_chiral_ecfp4_stereo_only():
    # L-alanine -> D-alanine epimerisation must yield non-zero chiral ECFP4-diff
    unit, norm = compute_ecfp4_diff("N[C@@H](C)C(=O)O>>N[C@H](C)C(=O)O")
    assert norm > 0.0
    assert abs(float(np.linalg.norm(unit)) - 1.0) < 1e-5


# ------------------------------------------------------------------
# 2. Function 1: Search by Transformation Type
# ------------------------------------------------------------------
def test_browse_and_search_types(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    res = engine.search_transformation_types(limit=10, offset=0)
    assert res["total"] == 3049
    assert res["items"][0]["transformation_id"] == "T00001"
    assert "alcohol" in res["items"][0]["human_label"].lower()

    # Keyword + EC3 search
    amide = engine.search_transformation_types(query="amide", ec3="6.3.2")
    tids = [it["transformation_id"] for it in amide["items"]]
    assert amide_tid in tids


def test_token_search_forward_and_reverse(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    fwd = engine.search_transformation_types(
        include_plus=["amide"],
        include_minus=["amine_primary", "carboxylic_acid"],
        direction_agnostic=True,
    )
    assert any(it["transformation_id"] == amide_tid for it in fwd["items"])

    # Reverse orientation with direction_agnostic=True MUST also find amide_tid
    rev_ag = engine.search_transformation_types(
        include_minus=["amide"],
        include_plus=["amine_primary", "carboxylic_acid"],
        direction_agnostic=True,
    )
    assert any(it["transformation_id"] == amide_tid for it in rev_ag["items"])

    # Reverse orientation with direction_agnostic=False should NOT match amide_tid
    rev_strict = engine.search_transformation_types(
        include_minus=["amide"],
        include_plus=["amine_primary", "carboxylic_acid"],
        direction_agnostic=False,
    )
    assert not any(it["transformation_id"] == amide_tid for it in rev_strict["items"])


def test_cofactor_filter_and_type_reactions(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    res = engine.get_transformation_reactions(
        amide_tid, cofactor_tag="NTP>NMP+PPi", limit=20
    )
    assert res["transformation"]["transformation_id"] == amide_tid
    assert res["total"] > 0
    for rxn in res["reactions"]:
        assert "NTP>NMP+PPi" in rxn["cofactor_tags"]


def test_classify_custom_smiles(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    res = engine.classify_reaction_smiles(GLUTARATE_CADAVERINE_ATP_AMP, limit=10)
    cls = res["classification"]
    assert cls["status"] == "ok"
    assert cls["transformation_id"] == amide_tid
    assert cls["has_wildcard"] is False
    assert cls["cofactor_tags"].get("NTP>NMP+PPi") == 1
    assert res["total_matches"] >= 193
    assert len(res["reactions"]) == 10


# ------------------------------------------------------------------
# 3. Function 2: Within-Type Seed-Reaction Similarity Search
# ------------------------------------------------------------------
def test_similar_db_seed_rxn05123(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    for metric in ("hybrid", "drfp", "rxnfp"):
        res = engine.search_similar_reactions(rxn_id="rxn05123", metric=metric, top_k=10)
        assert res["seed"]["transformation_id"] == amide_tid
        assert len(res["hits"]) == 10
        assert all(h["transformation_id"] == amide_tid for h in res["hits"])
        assert all(h["rxn_id"] != "rxn05123" for h in res["hits"])
        assert all(not h["has_wildcard"] for h in res["hits"])
        scores = [h["score"] for h in res["hits"]]
        assert scores == sorted(scores, reverse=True)


def test_similar_direction_alignment_reverse_query(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    conn = engine._get_conn()
    row = conn.execute(
        "SELECT canonical_rxn_smiles FROM reactions WHERE rxn_id = 'rxn05123'"
    ).fetchone()
    reversed_smi = flip_rxn_smiles(row["canonical_rxn_smiles"])

    res = engine.search_similar_reactions(
        rxn_smiles=reversed_smi, metric="hybrid", top_k=5
    )
    assert res["seed"]["transformation_id"] == amide_tid
    assert res["seed"]["direction_aligned"] is True
    assert res["hits"][0]["rxn_id"] == "rxn05123"
    assert res["hits"][0]["drfp_tanimoto"] == pytest.approx(1.0, abs=1e-4)
    assert res["hits"][0]["hybrid_cosine"] >= 0.999


def test_similar_custom_glutarate_cadaverine(engine: TransformationSearchEngine):
    amide_tid = engine.sig_to_tid[AMIDE_LIGASE_SIG]
    res = engine.search_similar_reactions(
        rxn_smiles=GLUTARATE_CADAVERINE_ATP_AMP,
        metric="hybrid",
        top_k=10,
        same_cofactor=True,
    )
    assert res["seed"]["transformation_id"] == amide_tid
    assert len(res["hits"]) == 10
    assert all(h["transformation_id"] == amide_tid for h in res["hits"])
    assert all("NTP>NMP+PPi" in h["cofactor_tags"] for h in res["hits"])
    assert res["hits"][0]["hybrid_cosine"] > 0.6


def test_cofactor_stripped_similarity(engine: TransformationSearchEngine):
    full = engine.search_similar_reactions(
        rxn_smiles=GLUTARATE_CADAVERINE_ATP_AMP,
        metric="drfp",
        top_k=10,
        same_cofactor=True,
        strip_cofactors=False,
    )
    stripped = engine.search_similar_reactions(
        rxn_smiles=GLUTARATE_CADAVERINE_ATP_AMP,
        metric="drfp",
        top_k=10,
        same_cofactor=True,
        strip_cofactors=True,
    )
    assert stripped["strip_cofactors"] is True
    assert len(stripped["hits"]) == 10
    # Stripping ATP/AMP/PPi changes the DRFP scores to pure organic substrate similarity
    assert [h["drfp_tanimoto"] for h in full["hits"]] != [
        h["drfp_tanimoto"] for h in stripped["hits"]
    ]


def test_wildcard_provenance_gating(engine: TransformationSearchEngine):
    exact_only = engine.search_similar_reactions(
        rxn_id="rxn05123", metric="hybrid", top_k=10, include_wildcards=False
    )
    with_wc = engine.search_similar_reactions(
        rxn_id="rxn05123", metric="hybrid", top_k=10, include_wildcards=True
    )
    assert exact_only["include_wildcards"] is False
    assert all(not h["has_wildcard"] for h in exact_only["hits"])
    assert with_wc["include_wildcards"] is True
    assert with_wc["candidate_pool_size"] >= exact_only["candidate_pool_size"]

    # Custom balanced-wildcard SMILES classifies cleanly with has_wildcard=True
    wc_cls = engine.classify_reaction_smiles("*CC(=O)O.CCN>>*CC(=O)NCC.O", limit=5)
    assert wc_cls["classification"]["status"] == "ok"
    assert wc_cls["classification"]["has_wildcard"] is True


def test_stage1_energy_coupling_and_hydrolysis_guard(engine: TransformationSearchEngine):
    # Filter specifically for ATP->AMP+PPi (excludes GTP/CTP and ATP->ADP+Pi)
    amp_only = engine.search_similar_reactions(
        rxn_smiles=GLUTARATE_CADAVERINE_ATP_AMP,
        metric="drfp",
        top_k=10,
        strip_cofactors=True,
        energy_coupling="atp_amp_ppi",
    )
    assert len(amp_only["hits"]) == 10
    assert all(h["energy_coupling"] == "atp_amp_ppi" for h in amp_only["hits"])
    assert all("ATP>AMP+PPi" in h["exact_cofactor_tags"] for h in amp_only["hits"])

    # Direct condensation query with exclude_uncoupled_hydrolysis=True must filter out EC 3.5.1 hydrolases
    hyd_query = "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+]>>O=C([O-])CCCC(=O)NCCCCC[NH3+].O"
    no_hyd = engine.search_similar_reactions(
        rxn_smiles=hyd_query,
        metric="drfp",
        top_k=10,
        exclude_uncoupled_hydrolysis=True,
    )
    assert all(h["energy_coupling"] != "hydrolysis_uncoupled" for h in no_hyd["hits"])
    # The 3 ATP-coupled siderophore trimerisations (rxn21296/21300/21301) survive!
    assert any(h["rxn_id"] == "rxn21296" for h in no_hyd["hits"])


def test_stage2b_whole_substrate_and_combined_ranking(engine: TransformationSearchEngine):
    # Glutarate + cadaverine ATP->ADP+Pi: combined metric must rank rxn05123
    # (glutamate + putrescine) #1 and penalise giant UDP-MurNAc-peptide rxn22343 via size_ratio
    ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
    ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
    PI = "O=P([O-])([O-])O"
    q_adp = f"O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+].{ATP}>>O=C([O-])CCCC(=O)NCCCCC[NH3+].{ADP}.{PI}"

    res = engine.search_similar_reactions(
        rxn_smiles=q_adp,
        metric="combined",
        top_k=10,
        energy_coupling="atp_adp_pi",
    )
    assert len(res["hits"]) == 10
    assert res["hits"][0]["rxn_id"] == "rxn05123"
    assert res["hits"][0]["size_ratio"] > 0.75
    assert res["hits"][0]["substrate_tanimoto"] > 0.3

    # Verify substrate metric works standalone too
    sub_res = engine.search_similar_reactions(
        rxn_smiles=q_adp,
        metric="substrate",
        top_k=5,
        energy_coupling="atp_adp_pi",
    )
    assert sub_res["hits"][0]["rxn_id"] == "rxn05123"
    assert all("substrate_score" in h and "size_ratio" in h for h in sub_res["hits"])

    # Strict substrate filters: exclude_self_condensation + min_size_ratio=0.60
    # must exclude self-condensation rxn21314 (size_ratio=0.47) and promote rxn21038 to #1
    strict_amp = engine.search_similar_reactions(
        rxn_smiles=GLUTARATE_CADAVERINE_ATP_AMP,
        metric="combined",
        top_k=10,
        energy_coupling="atp_amp_ppi",
        min_size_ratio=0.60,
        exclude_self_condensation=True,
    )
    assert strict_amp["hits"][0]["rxn_id"] == "rxn21038"
    assert all(not h["is_self_condensation"] for h in strict_amp["hits"])
    assert all(h["size_ratio"] >= 0.60 for h in strict_amp["hits"])
    assert all(h["rxn_id"] != "rxn21314" for h in strict_amp["hits"])


def test_similar_broaden_fallback_for_rare_class(engine: TransformationSearchEngine):
    conn = engine._get_conn()
    rare = conn.execute(
        """
        SELECT r.rxn_id, r.transformation_id
        FROM reactions r
        JOIN transformation_types t ON t.transformation_id = r.transformation_id
        WHERE r.status = 'ok' AND t.n_reactions = 1 AND t.n_tokens >= 2
        LIMIT 1
        """
    ).fetchone()
    assert rare is not None

    narrow = engine.search_similar_reactions(
        rxn_id=rare["rxn_id"], metric="hybrid", top_k=5, broaden=False
    )
    assert narrow["candidate_pool_size"] == 0
    assert narrow["hits"] == []

    wide = engine.search_similar_reactions(
        rxn_id=rare["rxn_id"], metric="hybrid", top_k=5, broaden=True
    )
    assert wide["broadened"] is True
    assert len(wide["hits"]) == 5
    assert all(h["match_scope"] in ("token_overlap", "corpus_fallback") for h in wide["hits"])


# ------------------------------------------------------------------
# 4. HTTP API & Security Verification
# ------------------------------------------------------------------
def test_refuses_non_loopback_bind(engine: TransformationSearchEngine):
    with pytest.raises(ValueError):
        FGTSearchHTTPServer(("0.0.0.0", 0), engine=engine)


def test_http_endpoints_and_security_headers(http_server):
    # Static assets
    for path, expected_ct in (
        ("/", "text/html"),
        ("/static/app.js", "application/javascript"),
        ("/static/styles.css", "text/css"),
    ):
        status, hdrs, body = _request(http_server, "GET", path)
        assert status == 200
        assert expected_ct in hdrs["content-type"]
        csp = hdrs.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "style-src 'self'" in csp
        assert "object-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-inline" not in csp
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert "camera=()" in hdrs.get("permissions-policy", "")
        assert len(body) > 0

    # Valid GET API endpoints
    for path in (
        "/api/health",
        "/api/stats",
        "/api/types?q=amide&limit=5",
        "/api/types/T00023/reactions?limit=5",
    ):
        status, hdrs, body = _request(http_server, "GET", path)
        assert status == 200
        assert hdrs.get("cache-control") == "no-store"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert isinstance(json.loads(body.decode("utf-8")), dict)

    # Valid POST endpoints
    payload = json.dumps({"rxn_smiles": GLUTARATE_CADAVERINE_ATP_AMP, "limit": 5}).encode()
    status, hdrs, body = _request(
        http_server,
        "POST",
        "/api/classify",
        body=payload,
        headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
    )
    assert status == 200
    assert json.loads(body)["classification"]["signature"] == AMIDE_LIGASE_SIG

    sim_payload = json.dumps(
        {
            "rxn_id": "rxn05123",
            "metric": "hybrid",
            "top_k": 5,
            "strip_cofactors": True,
            "include_wildcards": False,
        }
    ).encode()
    status, hdrs, body = _request(
        http_server,
        "POST",
        "/api/similar",
        body=sim_payload,
        headers={"Content-Type": "application/json", "Content-Length": str(len(sim_payload))},
    )
    assert status == 200
    assert len(json.loads(body)["hits"]) == 5


def test_http_invalid_inputs_sqli_and_methods(http_server):
    # Disallowed HTTP methods -> 405
    for method in ("PUT", "DELETE", "PATCH", "TRACE"):
        status, hdrs, _ = _request(http_server, method, "/api/types")
        assert status == 405
        assert hdrs.get("allow") == "GET, POST"

    # SQLi / invalid patterns -> 400 with generic error (never 500 or SQL trace)
    for bad_path in (
        "/api/types?transformation_id=T00001%27%20OR%201%3D1--",
        "/api/types?ec3=1;DROP%20TABLE%20reactions",
        "/api/types?limit=999999",
    ):
        status, _, body = _request(http_server, "GET", bad_path)
        assert status == 400
        text = body.decode("utf-8").lower()
        assert "sqlite" not in text
        assert "traceback" not in text

    bad_sim = json.dumps(
        {"rxn_id": "rxn05123' OR '1'='1", "metric": "hybrid"}
    ).encode()
    status, _, body = _request(
        http_server,
        "POST",
        "/api/similar",
        body=bad_sim,
        headers={"Content-Type": "application/json", "Content-Length": str(len(bad_sim))},
    )
    assert status == 400
    assert "sqlite" not in body.decode("utf-8").lower()

    # Path traversal attempt -> 404
    status, _, _ = _request(http_server, "GET", "/static/../server.py")
    assert status == 404


def test_frontend_static_security_invariants():
    app_js = (APP_DIR / "static" / "app.js").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert forbidden not in app_js, f"Forbidden DOM sink {forbidden} found in app.js"

    index_html = (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in index_html.lower()
    assert "style=" not in index_html.lower()
    assert "<style" not in index_html.lower()
