"""Census of TRANSFORMATION classes in ModelSEED from functional-group change.

A reaction's signature = which panel groups / small species are net CREATED (+)
or DESTROYED (-) across the arrow, after conjugate cofactor pairs are removed.
Signatures are direction-folded (a reaction and its reverse share a class),
because ModelSEED reaction direction is arbitrary.  See fg_panel.py for the
panel, standardisation and cofactor rules (and the v1 defects they fix);
verify_panel.py holds the tests.

Pipeline:
  1. load reactions; collect UNIQUE species SMILES;
  2. featurise each unique species once, in parallel (fork pool, default 32
     workers, BLAS/OMP threads capped at 1 per worker);
  3. assemble every reaction (cofactor removal, net group change, residual
     sub-type for empty signatures);
  4. write per-reaction assignments, per-class table and a summary with
     support-threshold sensitivity and agreement with EC numbers.

Usage:
  python transformation_signature_census.py [--tsv PATH] [--workers 32]
         [--outdir DIR] [--compound-db DIR] [--tautomer] [--wildcard exclude|methyl]
Outputs (--outdir, default: this directory):
  transformation_assignments.tsv  one row per reaction (status, class, signature)
  transformation_signatures.tsv   one row per class (support, EC make-up, examples)
  census_summary.md               provenance, sensitivity table, EC agreement, top classes
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import csv
import math
import re
import sys
import time

import fg_panel as F

_FEAT_OPTS = {}


def _feat_worker(smi):
    return smi, F.featurize_species(smi, **_FEAT_OPTS)


def first_ec(ec_field):
    for tok in re.split(r"[|;,\s{}\[\]'\"]+", ec_field or ""):
        if re.match(r"^\d+(\.[\d\-n]+){0,3}$", tok):
            return tok
    return ""


def ec_prefix(ec, depth):
    parts = ec.split(".")
    if len(parts) < depth or any(p in ("-", "") for p in parts[:depth]):
        return ""
    return ".".join(parts[:depth])


def _entropy(counter):
    n = sum(counter.values())
    return -sum(v / n * math.log(v / n) for v in counter.values() if v)


def _cond_entropy(pairs):
    """H(A | B) for a list of (a, b)."""
    by_b = collections.defaultdict(collections.Counter)
    for a, b in pairs:
        by_b[b][a] += 1
    n = len(pairs)
    return sum(sum(c.values()) / n * _entropy(c) for c in by_b.values())


def agreement(pairs):
    """(homogeneity, completeness, V, purity) of clustering b vs labels a."""
    if not pairs:
        return (float("nan"),) * 4
    ha = _entropy(collections.Counter(a for a, _ in pairs))
    hb = _entropy(collections.Counter(b for _, b in pairs))
    h = 1 - _cond_entropy(pairs) / ha if ha else 1.0
    c = 1 - _cond_entropy([(b, a) for a, b in pairs]) / hb if hb else 1.0
    v = 2 * h * c / (h + c) if h + c else 0.0
    by_b = collections.defaultdict(collections.Counter)
    for a, b in pairs:
        by_b[b][a] += 1
    pur = sum(cc.most_common(1)[0][1] for cc in by_b.values()) / len(pairs)
    return h, c, v, pur


def class_key(fsig, residual):
    return fsig if fsig else (("(empty)", residual or "?"),)


def class_label(key, reverse=False):
    """Human label.  `reverse` flips the display orientation only (the class
    key itself is direction-folded and unaffected)."""
    if key and key[0][0] == "(empty)":
        return f"(no FG change: {key[0][1]})"
    if reverse:
        key = tuple(sorted((n, -v) for n, v in key))
    return F.label(key)


def _default_tsv(here):
    for rel in (
        os.path.join("..", "results", "glutarate_cadaverine_20261126", "reactions", "all_reaction_scores.tsv"),
        os.path.join("..", "archive", "glutarate_cadaverine_fresh_20261102", "reactions", "all_reaction_scores.tsv"),
    ):
        p = os.path.normpath(os.path.join(here, rel))
        if os.path.isfile(p):
            return p
    return os.path.normpath(os.path.join(
        here, "..", "results", "glutarate_cadaverine_20261126",
        "reactions", "all_reaction_scores.tsv"))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tsv", default=_default_tsv(here))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TC_WORKERS", "32")))
    ap.add_argument("--outdir", default=here)
    ap.add_argument("--compound-db", default=F.default_compound_db())
    ap.add_argument("--tautomer", action="store_true",
                    help="canonicalise tautomers before FG counting (off by default)")
    ap.add_argument("--wildcard", choices=("exclude", "methyl", "balanced_methyl"),
                    default="balanced_methyl",
                    help="R-group reactions: balanced_methyl (default, requires balanced *), "
                         "exclude, or methyl")
    ap.add_argument("--keep-stoichiometry", action="store_true",
                    help="preserve net delta magnitudes (+2 vs +1) in signatures")
    ap.add_argument("--min-support", type=int, default=5)
    args = ap.parse_args()
    workers = max(1, min(args.workers, os.cpu_count() or 1))
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    # ---- 1. load ------------------------------------------------------
    rows = []
    with open(args.tsv) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append((r.get("rxn_id", ""), r.get("rxn_smiles", "") or "",
                         first_ec(r.get("ec", "")) or first_ec(r.get("ec_all", "")),
                         r.get("name", "")))
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate rxn_id in input")
    species = sorted({s for _, smi, _, _ in rows if ">>" in smi
                      for s in smi.replace(">>", ".").split(".") if s})
    cof_table = F.load_cofactor_table(args.compound_db)
    print(f"reactions: {len(rows)} | unique species: {len(species)} | "
          f"cofactor keys: {len(cof_table)} | workers: {workers}", flush=True)

    # ---- 2. featurise unique species in parallel ------------------------
    _FEAT_OPTS.update(tautomer=args.tautomer, wildcard=args.wildcard)
    feats = {}
    if workers == 1:
        for s in species:
            feats[s] = F.featurize_species(s, **_FEAT_OPTS)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for i, (s, rec) in enumerate(pool.imap(_feat_worker, species, chunksize=32), 1):
                feats[s] = rec
                if i % 4000 == 0:
                    print(f"  featurised {i}/{len(species)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"featurised in {time.time()-t0:.0f}s", flush=True)

    # ---- 3. assemble reactions -----------------------------------------
    out = []      # dicts, one per reaction
    status_n = collections.Counter()
    cof_tag_n = collections.Counter()
    for rid, smi, ec, name in rows:
        res = F.assemble(smi, feats, cof_table, wildcard=args.wildcard) if ">>" in smi \
            else F.RxnResult("no_arrow")
        status_n[res.status] += 1
        rec = {"rxn_id": rid, "ec": ec, "name": name, "status": res.status,
               "residual": res.residual, "delta": res.delta, "cofactor": res.cofactor,
               "exact_cofactor": res.exact_cofactor, "energy_coupling": res.energy_coupling,
               "has_wildcard": int(res.has_wildcard), "stripped_smiles": res.stripped_smiles}
        if res.status == "ok":
            raw = F.signature(res.delta, keep_stoichiometry=args.keep_stoichiometry)
            fsig, flipped = F.fold(raw)
            full, _ = F.fold(F.signature(res.delta, res.cofactor,
                                         keep_stoichiometry=args.keep_stoichiometry))
            org = tuple(t for t in raw if not t[0].startswith("sp:"))
            rec.update(raw=raw, fsig=fsig, flipped=flipped, full=full,
                       org_fsig=F.fold(org)[0], key=class_key(fsig, res.residual))
            for k in res.cofactor:
                cof_tag_n[k] += 1
        out.append(rec)
    ok = [r for r in out if r["status"] == "ok"]
    n_arrow = sum(v for k, v in status_n.items() if k != "no_arrow")
    print(f"assembled in {time.time()-t0:.0f}s | status: {dict(status_n)}", flush=True)

    # ---- classes ---------------------------------------------------------
    cls = collections.defaultdict(list)
    for r in ok:
        cls[r["key"]].append(r)
    order = sorted(cls, key=lambda k: (-len(cls[k]), class_label(k)))
    cid = {k: f"T{i:05d}" for i, k in enumerate(order, 1)}
    supp = {k: len(v) for k, v in cls.items()}
    # Display each class in the orientation most of its members are WRITTEN in
    # (ModelSEED mostly follows the physiological direction), so labels read
    # "-alcohol, +ketone" rather than the arbitrary lexicographic fold.
    rev = {k: sum(r["flipped"] for r in v) * 2 > len(v) for k, v in cls.items()}
    lab = {k: class_label(k, rev[k]) for k in cls}

    # ---- 4a. per-reaction assignments --------------------------------------
    def fmt_delta(d):
        return ";".join(f"{k}:{v:+d}" for k, v in sorted(d.items()))

    with open(os.path.join(args.outdir, "transformation_assignments.tsv"), "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["rxn_id", "ec", "status", "class_id", "class_support", "class_signature",
                    "written_opposite_to_label", "residual", "cofactor_tags", "net_delta_db_direction",
                    "name", "has_wildcard", "stripped_rxn_smiles", "exact_cofactor_tags",
                    "energy_coupling"])
        for r in out:
            if r["status"] != "ok":
                w.writerow([r["rxn_id"], r["ec"], r["status"], "", "", "", "", "", "", "",
                            r["name"], r["has_wildcard"], "", "", ""])
                continue
            w.writerow([r["rxn_id"], r["ec"], "ok", cid[r["key"]], supp[r["key"]],
                        lab[r["key"]], int(r["flipped"] != rev[r["key"]]), r["residual"],
                        fmt_delta(r["cofactor"]), fmt_delta(r["delta"]), r["name"],
                        r["has_wildcard"], r["stripped_smiles"],
                        fmt_delta(r["exact_cofactor"]), r["energy_coupling"]])

    # ---- 4b. per-class table ---------------------------------------------
    with open(os.path.join(args.outdir, "transformation_signatures.tsv"), "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["class_id", "n_reactions", "n_tokens", "signature", "n_with_ec",
                    "ec1_counts", "top_ec3", "top_ec3_frac", "cofactor_tags", "example_rxn_ids"])
        for k in order:
            members = cls[k]
            ecs = [r["ec"] for r in members if r["ec"]]
            ec1 = collections.Counter(ec_prefix(e, 1) or "?" for e in ecs)
            ec3 = collections.Counter(ec_prefix(e, 3) for e in ecs if ec_prefix(e, 3))
            top3 = ec3.most_common(1)[0] if ec3 else ("", 0)
            tags = collections.Counter(t for r in members for t in r["cofactor"])
            ntok = 0 if k[0][0] == "(empty)" else len(k)
            w.writerow([cid[k], len(members), ntok, lab[k], len(ecs),
                        ";".join(f"{a}:{b}" for a, b in sorted(ec1.items())),
                        top3[0], f"{top3[1]/sum(ec3.values()):.2f}" if ec3 else "",
                        ";".join(f"{a}:{b}" for a, b in tags.most_common(3)),
                        ";".join(sorted(r["rxn_id"] for r in members)[:3])])

    # ---- 4c. summary -----------------------------------------------------
    def thresholds(keys):
        c = collections.Counter(keys)
        n = len(keys)
        row = [len(c)] + [sum(1 for v in c.values() if v >= t) for t in (2, 5, 10)]
        cov = sum(v for v in c.values() if v >= args.min_support) / n if n else 0
        return row, cov

    variants = [
        ("**primary**: groups + species, cofactor pairs removed, dir-folded",
         [r["key"] for r in ok]),
        ("same, NOT direction-folded",
         [class_key(r["raw"], r["residual"]) for r in ok]),
        ("same + cofactor tokens in the signature",
         [class_key(r["full"], r["residual"]) for r in ok]),
        ("organic groups only (no H2O/CO2/NH3/Pi... tokens)",
         [class_key(r["org_fsig"], r["residual"]) for r in ok]),
    ]
    L = []
    L.append("# ModelSEED transformation-signature census (v3)\n")
    L.append(f"- Corpus: `{os.path.relpath(args.tsv, args.outdir)}` ({len(rows)} rows)")
    L.append(f"- Reactions with arrow: **{n_arrow}**")
    L.append(f"- Status: " + ", ".join(f"{k} {v}" for k, v in sorted(status_n.items())))
    n_wc_ok = sum(r["has_wildcard"] for r in ok)
    n_exact_ok = len(ok) - n_wc_ok
    if args.wildcard == "exclude":
        L.append(f"- R-group/wildcard reactions excluded: **{status_n['wildcard']} "
                 f"({100*status_n['wildcard']/n_arrow:.1f}%)**")
    elif args.wildcard == "balanced_methyl":
        L.append(f"- R-group/wildcard policy: `balanced_methyl` — **{n_wc_ok}** balanced wildcard "
                 f"reactions classified with `has_wildcard=1` alongside **{n_exact_ok}** exact reactions")
    else:
        L.append(f"- R-group atoms approximated as CH3 (`--wildcard methyl`, {n_wc_ok} with `has_wildcard=1`)")
    L.append(f"- Heavy-atom-unbalanced reactions (not classified; signature would be an "
             f"artefact): **{status_n['unbalanced']}**")
    L.append(f"- Classified reactions: **{len(ok)}**")
    L.append(f"- Panel: {len(F.PANEL)} SMARTS groups + {len(F.SKELETON)} skeleton counts + "
             f"{len(F.INORGANIC)} small-species tokens; tautomer canonicalisation: "
             f"{'on' if args.tautomer else 'off'}")
    L.append(f"- Cofactor pairs removed (reactions carrying each tag): " +
             ", ".join(f"{k} {v}" for k, v in cof_tag_n.most_common()))
    ecoup_n = collections.Counter(r["energy_coupling"] for r in ok)
    L.append(f"- Stage-1 energy coupling: " +
             ", ".join(f"{k} {v}" for k, v in ecoup_n.most_common()))
    L.append("")
    L.append(f"| variant | distinct | ≥2 | ≥5 | ≥10 | reactions in classes ≥{args.min_support} |")
    L.append("|---|--:|--:|--:|--:|--:|")
    for name, keys in variants:
        (d, g2, g5, g10), cov = thresholds(keys)
        L.append(f"| {name} | {d} | {g2} | {g5} | {g10} | {100*cov:.0f}% |")
    L.append("\nThe ≥5 count is the defensible number of populated classes; the distinct "
             "total is dominated by a singleton tail of rare combinations.\n")

    res_n = collections.Counter(r["residual"] for r in ok if not r["fsig"])
    L.append("## Reactions with no group change, by sub-type\n")
    L.append("| sub-type | n | meaning |\n|---|--:|---|")
    meaning = {"identical_sides": "same species both sides (transport / duplicate)",
               "stereo_only": "epimerase / racemase / anomerase",
               "cofactor_only": "only cofactor pairs changed (e.g. NDP kinase)",
               "isomerisation": "one species -> one species, same heavy formula and groups "
                                "(mutase, skeletal rearrangement)",
               "cofactor_group_transfer": "cofactor donated/accepted atoms (e.g. SAM C-/N-methylation, "
                                          "THF C1 transfer) with no net FG-panel change",
               "group_transfer": "groups move between molecules with no net change "
                                 "(transaminase, transferase); needs atom mapping to resolve"}
    for k, v in res_n.most_common():
        L.append(f"| {k} | {v} | {meaning.get(k, '')} |")
    L.append("")

    L.append("## Agreement with EC (reactions with an EC number)\n")
    L.append("Homogeneity = do classes stay within one EC group; completeness = does one EC "
             "group stay in one class; purity = share of reactions matching their class's "
             "majority EC.  High homogeneity + low completeness = classes are finer than / "
             "cut across EC, which is expected for a transformation scheme.\n")
    L.append("| EC depth | n rxns | n EC groups | n classes | homogeneity | completeness | V | purity |")
    L.append("|---|--:|--:|--:|--:|--:|--:|--:|")
    for depth in (1, 2, 3):
        pairs = [(ec_prefix(r["ec"], depth), r["key"]) for r in ok if ec_prefix(r["ec"], depth)]
        h, c, v, p = agreement(pairs)
        L.append(f"| EC{depth} | {len(pairs)} | {len({a for a, _ in pairs})} | "
                 f"{len({b for _, b in pairs})} | {h:.3f} | {c:.3f} | {v:.3f} | {p:.3f} |")
    n_ec = sum(1 for r in ok if r["ec"])
    L.append(f"\nEC coverage of classified reactions: {n_ec}/{len(ok)} "
             f"({100*n_ec/len(ok):.0f}%); every classified reaction gets a class.\n")

    L.append("## Top 25 classes\n")
    L.append("| class | # rxns | signature | top EC3 (share) | example rxn_ids |")
    L.append("|---|--:|---|---|---|")
    for k in order[:25]:
        m = cls[k]
        ec3 = collections.Counter(ec_prefix(r["ec"], 3) for r in m if ec_prefix(r["ec"], 3))
        top = f"{ec3.most_common(1)[0][0]} ({ec3.most_common(1)[0][1]/sum(ec3.values()):.0%})" \
            if ec3 else "-"
        L.append(f"| {cid[k]} | {len(m)} | {lab[k]} | {top} | "
                 f"{', '.join(sorted(r['rxn_id'] for r in m)[:3])} |")
    L.append("\n## Panel\n")
    L.append("| group | SMARTS | meaning |\n|---|---|---|")
    for n, s, _, d in F.PANEL:
        L.append(f"| {n} | `{s.replace('|', chr(92) + '|')}` | {d} |")
    for n, d in F.SKELETON:
        L.append(f"| {n} | (computed) | {d} |")
    summary = "\n".join(L) + "\n"
    with open(os.path.join(args.outdir, "census_summary.md"), "w") as fh:
        fh.write(summary)
    print("\n".join(L[:40]))
    print(f"\nWROTE {args.outdir}/transformation_assignments.tsv, transformation_signatures.tsv, "
          f"census_summary.md  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
