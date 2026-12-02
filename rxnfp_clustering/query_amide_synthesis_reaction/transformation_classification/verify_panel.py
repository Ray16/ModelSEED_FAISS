"""Tests for fg_panel.py.  Exit code = number of failures (0 = all pass).

  A. every panel group: exact expected counts on positives AND zero on
     near-miss negatives (exclusivity between overlapping groups);
  B. charge invariance: pH-7 microspecies count the same as neutral forms;
  C. cofactor pairing rules on synthetic reactions;
  D. end-to-end signatures on real ModelSEED reactions.

    python verify_panel.py            # quiet, prints failures + summary
    python verify_panel.py -v         # prints every check
"""
import sys
import fg_panel as F

VERBOSE = "-v" in sys.argv
FAIL = []


def check(ok, msg):
    if not ok:
        FAIL.append(msg)
    if VERBOSE or not ok:
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")


def counts(smi):
    r = F.featurize_species(smi)
    assert r["ok"], smi
    return r["counts"]


# ---------------------------------------------------------------- A. panel
# group -> list of (label, smiles, expected count of THAT group)
GLC_PYR = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
ME_GLC = "CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"
PROBES = {
    "alcohol": [("ethanol", "CCO", 1), ("t-butanol", "CC(C)(C)O", 1),
                ("glucose (4 ring OH + CH2OH, anomeric excluded)", GLC_PYR, 4),
                ("acetic acid", "CC(=O)O", 0), ("phenol", "Oc1ccccc1", 0),
                ("hemiacetal 1-methoxyethanol", "CC(O)OC", 0), ("hydrate", "CC(O)O", 0),
                ("hemiaminal", "CC(O)N", 0), ("hemithioacetal", "CC(O)SC", 0)],
    "hemiacetal": [("glucose", GLC_PYR, 1), ("1-methoxyethanol", "CC(O)OC", 1),
                   ("methyl glucoside", ME_GLC, 0), ("ethanol", "CCO", 0)],
    "gem_diol": [("acetaldehyde hydrate", "CC(O)O", 1), ("ethylene glycol", "OCCO", 0)],
    "hemiaminal": [("1-aminoethanol", "CC(O)N", 1), ("N-hydroxymethylacetamide", "CC(=O)NCO", 1),
                   ("ethanol", "CCO", 0)],
    "hemithioacetal": [("1-(methylthio)ethanol", "CC(O)SC", 1), ("ethanol", "CCO", 0)],
    "phenol": [("phenol", "Oc1ccccc1", 1), ("ethanol", "CCO", 0)],
    "enol": [("vinyl alcohol", "C=CO", 1), ("allyl alcohol", "C=CCO", 0),
             ("phenol", "Oc1ccccc1", 0)],
    "ether": [("diethyl ether", "CCOCC", 1), ("anisole", "COc1ccccc1", 1),
              ("THF", "C1CCOC1", 1), ("ester", "CC(=O)OC", 0),
              ("glucose ring O (hemiacetal)", GLC_PYR, 0),
              ("methyl glucoside (acetal O's)", ME_GLC, 0), ("epoxide", "C1CO1", 0),
              ("furan (aromatic)", "c1ccoc1", 0), ("phosphate ester", "COP(=O)(O)O", 0),
              ("AMP ring O (N,O-acetal via aromatic n)",
               "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])[O-])[C@@H](O)[C@H]1O", 0),
              ("thioglycoside ring O", "CS[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", 0)],
    "epoxide": [("ethylene oxide", "C1CO1", 1), ("THF", "C1CCOC1", 0)],
    "acetal": [("dimethoxymethane", "COCOC", 1), ("acetaldehyde diethyl acetal", "CC(OCC)OCC", 1),
               ("methyl glucoside (glycosidic, not plain acetal)", ME_GLC, 0)],
    "O_glycoside": [("methyl glucoside", ME_GLC, 1),
                    ("maltose", "OC[C@H]1O[C@H](O[C@H]2[C@H](O)[C@@H](O)C(O)O[C@@H]2CO)"
                                "[C@H](O)[C@@H](O)[C@@H]1O", 1),
                    ("glucose", GLC_PYR, 0), ("glucose-1-phosphate", "OC[C@H]1O[C@H](OP(=O)(O)O)"
                                              "[C@H](O)[C@@H](O)[C@@H]1O", 0)],
    "N_glycoside": [("adenosine", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O", 1),
                    ("glucose", GLC_PYR, 0)],
    "S_glycoside": [("methyl thioglucoside", "CS[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", 1),
                    ("methyl glucoside", ME_GLC, 0)],
    "glycosyl_phosphate": [("glucose-1-phosphate", "OC[C@H]1O[C@H](OP(=O)(O)O)"
                                                   "[C@H](O)[C@@H](O)[C@@H]1O", 1),
                           ("glucose-6-phosphate", "O=P(O)(O)OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", 0)],
    "aldehyde": [("acetaldehyde", "CC=O", 1), ("formaldehyde", "C=O", 1),
                 ("acetone", "CC(C)=O", 0), ("formic acid", "OC=O", 0),
                 ("formamide", "NC=O", 0)],
    "ketone": [("acetone", "CC(C)=O", 1), ("pyruvate", "CC(=O)C(=O)O", 1),
               ("acetaldehyde", "CC=O", 0), ("acetic acid", "CC(=O)O", 0)],
    "arom_carbonyl": [("uracil", "O=c1cc[nH]c(=O)[nH]1", 2), ("coumarin", "O=c1ccc2ccccc2o1", 1),
                      ("acetone", "CC(C)=O", 0)],
    "carboxylic_acid": [("acetic acid", "CC(=O)O", 1), ("acetate", "CC(=O)[O-]", 1),
                        ("formic acid", "OC=O", 1), ("succinate", "OC(=O)CCC(=O)O", 2),
                        ("ester", "CC(=O)OC", 0), ("carbamic acid", "NC(=O)O", 0),
                        ("bicarbonate (species token instead)", "OC(=O)O", 0)],
    "ester": [("methyl acetate", "CC(=O)OC", 1), ("methyl formate", "COC=O", 1),
              ("lactone", "O=C1CCCO1", 0), ("thioester", "CC(=O)SC", 0),
              ("carbamate", "NC(=O)OC", 0), ("acetyl phosphate", "CC(=O)OP(=O)(O)O", 0),
              ("acetic anhydride", "CC(=O)OC(C)=O", 0)],
    "lactone": [("gamma-butyrolactone", "O=C1CCCO1", 1), ("methyl acetate", "CC(=O)OC", 0),
                ("succinic anhydride (not lactone)", "O=C1CCC(=O)O1", 0),
                ("ethylene carbonate (not lactone)", "O=C1OCCO1", 0),
                ("oxazolidinone (not lactone)", "O=C1NCCO1", 0)],
    "anhydride": [("acetic anhydride", "CC(=O)OC(C)=O", 1), ("succinic anhydride", "O=C1CCC(=O)O1", 1),
                  ("ester", "CC(=O)OC", 0)],
    "carbonate": [("dimethyl carbonate", "COC(=O)OC", 1), ("ethylene carbonate", "O=C1OCCO1", 1),
                  ("ester", "CC(=O)OC", 0), ("bicarbonate", "OC(=O)[O-]", 0)],
    "hydroperoxide": [("methyl hydroperoxide", "COO", 1), ("peracetic acid (separate)", "CC(=O)OO", 0),
                      ("H2O2 (species)", "OO", 0)],
    "peroxyacid": [("peracetic acid", "CC(=O)OO", 1), ("methyl hydroperoxide", "COO", 0)],
    "peroxide": [("dimethyl peroxide", "COOC", 1), ("methyl hydroperoxide", "COO", 0)],
    "amide": [("acetamide", "CC(N)=O", 1), ("N-methylacetamide", "CNC(C)=O", 1),
              ("dipeptide Gly-Gly", "NCC(=O)NCC(=O)O", 1), ("formamide", "NC=O", 1),
              ("urea", "NC(N)=O", 0), ("carbamate", "NC(=O)OC", 0), ("imide", "CC(=O)NC(C)=O", 0),
              ("lactam", "O=C1CCCN1", 0), ("uracil (aromatic C=O)", "O=c1cc[nH]c(=O)[nH]1", 0),
              ("hydroxamic acid", "CC(=O)NO", 0)],
    "lactam": [("pyrrolidone", "O=C1CCCN1", 1), ("acetamide", "CC(N)=O", 0)],
    "hydroxamic_acid": [("acetohydroxamic acid", "CC(=O)NO", 1), ("acetamide", "CC(N)=O", 0)],
    "imide": [("diacetamide", "CC(=O)NC(C)=O", 1), ("acetamide", "CC(N)=O", 0)],
    "urea": [("urea", "NC(N)=O", 1), ("acetamide", "CC(N)=O", 0)],
    "carbamate": [("methyl carbamate", "NC(=O)OC", 1), ("oxazolidinone", "O=C1NCCO1", 1),
                  ("urea", "NC(N)=O", 0)],
    "carbamic_acid": [("carbamic acid", "NC(=O)O", 1), ("carbamate", "NC(=O)OC", 0)],
    "thioester": [("S-methyl thioacetate", "CC(=O)SC", 1), ("ester", "CC(=O)OC", 0),
                  ("thioether", "CSC", 0)],
    "acyl_phosphate": [("acetyl phosphate", "CC(=O)OP(=O)(O)O", 1),
                       ("methyl phosphate", "COP(=O)(O)O", 0)],
    "amine_primary": [("ethylamine", "CCN", 1), ("ethylammonium", "CC[NH3+]", 1),
                      ("glycine zwitterion", "[NH3+]CC(=O)[O-]", 1), ("acetamide", "CC(N)=O", 0),
                      ("aniline", "Nc1ccccc1", 0), ("ammonia (species)", "N", 0)],
    "amine_secondary": [("dimethylamine", "CNC", 1), ("proline", "OC(=O)C1CCCN1", 1),
                        ("N-methylacetamide", "CNC(C)=O", 0)],
    "amine_tertiary": [("trimethylamine", "CN(C)C", 1), ("protonated", "C[NH+](C)C", 1),
                       ("choline (quaternary)", "C[N+](C)(C)CCO", 0),
                       ("N,N-dimethylaniline (aryl_amine)", "CN(C)c1ccccc1", 0)],
    "ammonium_quaternary": [("choline", "C[N+](C)(C)CCO", 1),
                            ("ethylammonium (neutralised)", "CC[NH3+]", 0)],
    "aryl_amine": [("aniline", "Nc1ccccc1", 1), ("N-methylaniline", "CNc1ccccc1", 1),
                   ("N,N-dimethylaniline (3deg)", "CN(C)c1ccccc1", 1), ("ethylamine", "CCN", 0)],
    "enamine": [("vinylamine", "C=CN", 1), ("N,N-dimethylvinylamine", "C=CN(C)C", 1),
                ("ethylamine", "CCN", 0), ("aniline", "Nc1ccccc1", 0)],
    "imine": [("N-methyl ethanimine", "CC=NC", 1), ("amidine", "CC(=N)N", 0),
              ("oxime", "CC=NO", 0), ("hydrazone", "CC=NN", 0), ("guanidine", "NC(=N)N", 0)],
    "iminium": [("N,N-dimethyl iminium", "CC=[N+](C)C", 1),
                ("protonated imine (neutralises to imine)", "CC=[NH+]C", 0),
                ("amidinium", "CC(N)=[NH2+]", 0), ("nitrone", "CC=[N+](C)[O-]", 0)],
    "amidine": [("acetamidine", "CC(=N)N", 1), ("guanidine", "NC(=N)N", 0)],
    "guanidine": [("guanidine", "NC(=N)N", 1),
                  ("arginine (pH 7)", "NC(=[NH2+])NCCC[C@H]([NH3+])C(=O)[O-]", 1),
                  ("urea", "NC(N)=O", 0)],
    "nitrile": [("acetonitrile", "CC#N", 1), ("HCN (species)", "C#N", 0)],
    "oxime": [("acetaldoxime", "CC=NO", 1), ("imine", "CC=NC", 0)],
    "hydrazone": [("acetaldehyde hydrazone", "CC=NN", 1), ("imine", "CC=NC", 0)],
    "hydroxylamine": [("N-methylhydroxylamine", "CNO", 1), ("oxime", "CC=NO", 0),
                      ("hydroxamic acid", "CC(=O)NO", 0)],
    "nitro": [("nitromethane", "C[N+](=O)[O-]", 1), ("nitrosomethane", "CN=O", 0)],
    "nitroso": [("nitrosomethane", "CN=O", 1), ("nitromethane", "C[N+](=O)[O-]", 0)],
    "azo": [("azobenzene", "c1ccc(N=Nc2ccccc2)cc1", 1)],
    "hydrazine": [("methylhydrazine", "CNN", 1), ("methylamine", "CN", 0)],
    "N_oxide": [("trimethylamine N-oxide", "C[N+](C)(C)[O-]", 1),
                ("nitromethane", "C[N+](=O)[O-]", 0)],
    "thiol": [("ethanethiol", "CCS", 1), ("thioether", "CSC", 0)],
    "thioether": [("dimethyl sulfide", "CSC", 1), ("methionine", "CSCC[C@H](N)C(=O)O", 1),
                  ("thioester", "CC(=O)SC", 0), ("thiophene (aromatic)", "c1ccsc1", 0)],
    "disulfide": [("dimethyl disulfide", "CSSC", 1), ("thioether", "CSC", 0),
                  ("persulfide (separate)", "CSS", 0)],
    "persulfide": [("methyl persulfide", "CSS", 1), ("dimethyl disulfide", "CSSC", 0)],
    "thiosulfinate": [("allicin-like", "CSS(=O)C", 1), ("dimethyl disulfide", "CSSC", 0)],
    "sulfonium": [("trimethylsulfonium", "C[S+](C)C", 1), ("thioether", "CSC", 0),
                  ("dipolar DMSO (not sulfonium)", "C[S+]([O-])C", 0)],
    "sulfoxide": [("DMSO", "CS(C)=O", 1), ("dipolar DMSO", "C[S+]([O-])C", 1),
                  ("sulfone", "CS(C)(=O)=O", 0)],
    "sulfone": [("dimethyl sulfone", "CS(C)(=O)=O", 1), ("DMSO", "CS(C)=O", 0)],
    "sulfenic_acid": [("methanesulfenic acid", "CSO", 1), ("methanesulfonic acid", "CS(=O)(=O)O", 0)],
    "sulfinic_acid": [("methanesulfinic acid", "CS(=O)O", 1), ("methanesulfonic acid", "CS(=O)(=O)O", 0)],
    "sulfonic_acid": [("methanesulfonic acid", "CS(=O)(=O)O", 1),
                      ("taurine", "NCCS(=O)(=O)O", 1), ("methyl sulfate", "COS(=O)(=O)O", 0)],
    "sulfonate_ester": [("methyl mesylate", "CS(=O)(=O)OC", 1),
                        ("methanesulfonic acid", "CS(=O)(=O)O", 0)],
    "sulfonamide": [("methanesulfonamide", "CS(=O)(=O)N", 1), ("sulfamate", "CNS(=O)(=O)O", 0)],
    "sulfate_ester": [("methyl sulfate", "COS(=O)(=O)O", 1),
                      ("methanesulfonic acid", "CS(=O)(=O)O", 0)],
    "sulfamate": [("sulfamic acid N-methyl", "CNS(=O)(=O)O", 1)],
    "thiourea": [("thiourea", "NC(N)=S", 1), ("thioacetone", "CC(C)=S", 0)],
    "isothiocyanate": [("methyl isothiocyanate", "CN=C=S", 1), ("thioacetone", "CC(C)=S", 0)],
    "thiocarbonyl": [("thioacetone", "CC(C)=S", 1), ("acetone", "CC(C)=O", 0),
                     ("thiourea (separate)", "NC(N)=S", 0), ("isothiocyanate (separate)", "CN=C=S", 0)],
    "C-O-P_ester": [("methyl phosphate", "COP(=O)(O)O", 1),
                    ("dimethyl phosphate", "COP(=O)(O)OC", 2),
                    ("PEP (enol, separate token)", "C=C(OP(=O)(O)O)C(=O)O", 0),
                    ("acetyl phosphate", "CC(=O)OP(=O)(O)O", 0),
                    ("Pi (species)", "OP(=O)(O)O", 0)],
    "enol-O-P": [("PEP", "C=C(OP(=O)(O)O)C(=O)O", 1), ("methyl phosphate", "COP(=O)(O)O", 0)],
    "P-O-P_anhydride": [("ATP tail", "COP(=O)(O)OP(=O)(O)OP(=O)(O)O", 2),
                        ("methyl phosphate", "COP(=O)(O)O", 0)],
    "P-O-S_anhydride": [("APS core", "COP(=O)(O)OS(=O)(=O)O", 1)],
    "N-P": [("creatine phosphate", "CN(CC(=O)O)C(=N)NP(=O)(O)O", 1),
            ("methyl phosphate", "COP(=O)(O)O", 0)],
    "C-P": [("methylphosphonate", "CP(=O)(O)O", 1), ("methyl phosphate", "COP(=O)(O)O", 0)],
    "heteroarom_N": [("pyridine", "c1ccncc1", 1), ("adenine", "Nc1ncnc2[nH]cnc12", 4),
                     ("aniline", "Nc1ccccc1", 0)],
    "heteroarom_O": [("furan", "c1ccoc1", 1), ("THF", "C1CCOC1", 0)],
    "heteroarom_S": [("thiophene", "c1ccsc1", 1), ("dimethyl sulfide", "CSC", 0)],
    "organohalide": [("chloromethane", "CCl", 1), ("chlorobenzene", "Clc1ccccc1", 1),
                     ("chloride ion", "[Cl-]", 0)],
    "organoselenium": [("selenocysteine", "NC(C[SeH])C(=O)O", 1), ("cysteine", "NC(CS)C(=O)O", 0)],
    "organoarsenic": [("methylarsonate", "C[As](=O)(O)O", 1), ("arsenate", "O=[As](O)(O)O", 0)],
    "alkene": [("propene", "C=CC", 1), ("fumarate", "OC(=O)/C=C/C(=O)O", 1),
               ("benzene", "c1ccccc1", 0), ("imine", "CC=NC", 0)],
    "alkyne": [("propyne", "C#CC", 1)],
    "ring": [("cyclohexane", "C1CCCCC1", 1), ("naphthalene", "c1ccc2ccccc2c1", 2),
             ("hexane", "CCCCCC", 0)],
    "arom_ring": [("benzene", "c1ccccc1", 1), ("cyclohexene", "C1=CCCCC1", 0)],
}

missing = set(F.PANEL_NAMES) - set(PROBES)
check(not missing, f"every panel group has probes (missing: {sorted(missing)})")
for grp, probes in PROBES.items():
    check(grp in F.PANEL_NAMES, f"probe group '{grp}' exists in panel")
    has_pos = False
    for lbl, smi, exp in probes:
        got = counts(smi).get(grp, 0)
        has_pos |= exp > 0
        check(got == exp, f"A {grp:18s} {lbl}: expected {exp}, got {got}")
    check(has_pos, f"A {grp}: has at least one positive probe")

# imidic-acid tautomers (as stored in ModelSEED) normalise to amide / urea
for smi, grp, exp in [("NC(=[NH2+])[O-]", "urea", 1), ("CNC([O-])=[NH+]C", "urea", 1),
                      ("CCCCCC([O-])=[NH+]C", "amide", 1), ("C=CC(=[NH2+])O", "amide", 1),
                      ("N=C([O-])c1ccc[n+](C)c1", "amide", 1)]:
    got = counts(smi).get(grp, 0)
    check(got == exp, f"A imidic-acid fix {smi} -> {grp}={exp} (got {counts(smi)})")

# species tokens
for smi, tok in [("O", "sp:H2O"), ("[NH4+]", "sp:NH3"), ("O=P([O-])([O-])O", "sp:Pi"),
                 ("O=P([O-])([O-])OP(=O)([O-])O", "sp:PPi"), ("O=C=O", "sp:CO2"),
                 ("O=C([O-])O", "sp:HCO3"), ("O=O", "sp:O2"), ("OO", "sp:H2O2"),
                 ("O=S(=O)([O-])[O-]", "sp:sulfate"), ("[SH-]", "sp:H2S"),
                 ("[HH]", "sp:H2"), ("[H][H]", "sp:H2"),
                 ("N#[N+][O-]", "sp:N2O"), ("[N-]=[N+]=O", "sp:N2O"),
                 ("[Cl-]", "sp:Cl"), ("[Br-]", "sp:Br"), ("[F-]", "sp:F"), ("[I-]", "sp:I"),
                 ("[Fe+2]", "sp:metal_ion"), ("[Co+2]", "sp:metal_ion"),
                 ("[S]", "sp:S0"), ("O=[As](O)(O)O", "sp:arsenate")]:
    check(counts(smi) == {tok: 1}, f"A species {smi} -> {tok} (got {counts(smi)})")
check(counts("[H+]") == {}, f"A bare proton [H+] ignored (got {counts('[H+]')})")

# ---------------------------------------------------------------- B. charge
for neutral, charged in [("NCC(=O)O", "[NH3+]CC(=O)[O-]"),
                         ("COP(=O)(O)O", "COP(=O)([O-])[O-]"),
                         ("NC(=N)NCCCC(N)C(=O)O", "NC(=[NH2+])NCCCC([NH3+])C(=O)[O-]"),
                         ("CN(C)C", "C[NH+](C)C")]:
    check(counts(neutral) == counts(charged),
          f"B charge-invariant {neutral} vs {charged}: {counts(neutral)} | {counts(charged)}")

# ---------------------------------------------------------------- C/D. reactions
COF = F.load_cofactor_table()


def run(rxn, wildcard="exclude"):
    sp = F.split_rxn(rxn)
    feats = {s: F.featurize_species(s, wildcard=wildcard) for s in sp[0] + sp[1]}
    return F.assemble(rxn, feats, COF, wildcard=wildcard)


ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
AMP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O"
GTP = "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1"
GDP = "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1"
PI, PPI = "OP(=O)(O)O", "OP(=O)(O)OP(=O)(O)O"
NAD = ("NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H]"
       "(n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1")
NADH = ("NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H]"
        "(n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1")

CASES = [
    # (label, rxn, expected delta, expected cofactor tags, expected residual)
    ("kinase ATP+glucose->ADP+G6P", f"{ATP}.{GLC_PYR}>>{ADP}.OC1OC(COP(=O)(O)O)C(O)C(O)C1O",
     {"alcohol": -1, "C-O-P_ester": 1}, {"NTP>NDP": 1}, ""),
    ("amide ligase ATP->AMP+PPi", f"{ATP}.CC(=O)O.CCN>>{AMP}.{PPI}.CC(=O)NCC",
     {"carboxylic_acid": -1, "amine_primary": -1, "amide": 1}, {"NTP>NMP+PPi": 1}, ""),
    ("ATP-grasp ATP->ADP+Pi", f"{ATP}.CC(=O)O.CCN>>{ADP}.{PI}.CC(=O)NCC",
     {"carboxylic_acid": -1, "amine_primary": -1, "amide": 1}, {"NTP>NDP+Pi": 1}, ""),
    ("ADH reversed (NADH on left)", f"{NADH}.CC(C)=O>>{NAD}.CC(C)O",
     {"ketone": -1, "alcohol": 1}, {"NAD(P)H": -1}, ""),
    ("NDP kinase ATP+GDP->ADP+GTP", f"{ATP}.{GDP}>>{ADP}.{GTP}", {}, {"NTP>NDP": 0}, "cofactor_only"),
    ("ATPase", f"{ATP}.O>>{ADP}.{PI}", {"sp:H2O": -1}, {"NTP>NDP+Pi": 1}, ""),
    ("phosphorylase keeps Pi (no NTP partner)",
     f"{ME_GLC}.{PI}>>CO.OC[C@H]1O[C@H](OP(=O)(O)O)[C@H](O)[C@@H](O)[C@@H]1O",
     {"O_glycoside": -1, "sp:Pi": -1, "alcohol": 1, "C-O-P_ester": 1, "glycosyl_phosphate": 1}, {}, ""),
    ("SAM C-methylation is cofactor_group_transfer:C_mod, NOT isomerisation",
     "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O.c1ccccc1"
     ">>N[C@@H](CCSC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O)C(=O)O.Cc1ccccc1",
     {}, {"SAM>SAH": 1}, "cofactor_group_transfer:C_mod"),
    ("SAM amide N-methylation is cofactor_group_transfer:N_mod",
     "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O.CC(N)=O"
     ">>N[C@@H](CCSC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O)C(=O)O.CC(=O)NC",
     {}, {"SAM>SAH": 1}, "cofactor_group_transfer:N_mod"),
    ("transport (identical sides)", f"{GLC_PYR}>>{GLC_PYR}", {}, {}, "identical_sides"),
    ("epimerase (stereo only)", "N[C@@H](C)C(=O)O>>N[C@H](C)C(=O)O", {}, {}, "stereo_only"),
    ("transamination (group transfer subtype)", "NC(C)C(=O)O.O=C(CCC(=O)O)C(=O)O>>CC(=O)C(=O)O.NC(CCC(=O)O)C(=O)O",
     {}, {}, "group_transfer:amine_primary<->ketone"),
    ("mutase (isomerisation)", "CC(C(=O)O)C(=O)SC>>OC(=O)CCC(=O)SC", {}, {}, "isomerisation"),
    ("urease on DB iminol-urea", "NC(=[NH2+])[O-].O>>[NH4+].[NH4+].O=C=O",
     {"urea": -1, "sp:H2O": -1, "sp:NH3": 2, "sp:CO2": 1}, {}, ""),
    ("lone NAD without NADH is NOT removed", f"{NAD}.CCO>>{NAD}.CCO", {}, {}, "identical_sides"),
    ("decarboxylation", "CC(=O)C(=O)O>>CC=O.O=C=O",
     {"carboxylic_acid": -1, "ketone": -1, "aldehyde": 1, "sp:CO2": 1}, {}, ""),
    ("wildcard excluded by default", "*CC(=O)O>>*CC=O", None, None, None),
    ("unbalanced hydroxylation (no O2)", "CCC>>CC(O)C", "unbalanced", None, None),
]
for lbl, rxn, d_exp, c_exp, r_exp in CASES:
    res = run(rxn)
    if d_exp is None or isinstance(d_exp, str):
        want = d_exp or "wildcard"
        check(res.status == want, f"C {lbl}: status {want} (got {res.status})")
        continue
    check(res.status == "ok", f"C {lbl}: status ok (got {res.status})")
    check(res.delta == d_exp, f"C {lbl}: delta {res.delta} == {d_exp}")
    c_exp = {k: v for k, v in c_exp.items() if v}
    check(res.cofactor == c_exp, f"C {lbl}: cofactor {res.cofactor} == {c_exp}")
    check(res.residual == r_exp, f"C {lbl}: residual '{res.residual}' == '{r_exp}'")
# NDP kinase: both pairs consumed, net tag zero, nothing left
res = run(f"{ATP}.{GDP}>>{ADP}.{GTP}")
check(res.residual == "cofactor_only" and not res.delta,
      f"C NDP kinase fully cofactor-only ({res.residual}, {res.delta})")
# direction fold
s1 = F.fold(F.signature(run(f"{ATP}.CC(=O)O.CCN>>{AMP}.{PPI}.CC(=O)NCC").delta))[0]
s2 = F.fold(F.signature(run(f"{AMP}.{PPI}.CC(=O)NCC>>{ATP}.CC(=O)O.CCN").delta))[0]
check(s1 == s2, "C fold: forward and reverse amidation share a class")

# balanced_methyl wildcard mode + cofactor-stripped SMILES
wc_bal = run("*CC(=O)O.CCN>>*CC(=O)NCC.O", wildcard="balanced_methyl")
check(wc_bal.status == "ok" and wc_bal.has_wildcard and wc_bal.delta.get("amide") == 1,
      f"C balanced_methyl accepts balanced wildcard ({wc_bal.status}, wc={wc_bal.has_wildcard}, delta={wc_bal.delta})")
wc_unbal = run("*CC(=O)O.CCN>>CC(=O)NCC.O", wildcard="balanced_methyl")
check(wc_unbal.status == "unbalanced",
      f"C balanced_methyl rejects unbalanced wildcard ({wc_unbal.status})")
stripped = F.strip_cofactors_smiles(f"{ATP}.CC(=O)O.CCN>>{AMP}.{PPI}.CC(=O)NCC", COF)
check(stripped == "CC(=O)O.CCN>>CC(=O)NCC", f"C strip_cofactors_smiles -> {stripped}")

# Stage-1 exact cofactor tags and energy_coupling classification
r_amp = run(f"{ATP}.CC(=O)O.CCN>>{AMP}.{PPI}.CC(=O)NCC")
check(r_amp.exact_cofactor == {"ATP>AMP+PPi": 1} and r_amp.energy_coupling == "atp_amp_ppi",
      f"C exact_cofactor/coupling ATP->AMP+PPi: {r_amp.exact_cofactor} / {r_amp.energy_coupling}")
r_adp = run(f"{ATP}.CC(=O)O.CCN>>{ADP}.{PI}.CC(=O)NCC")
check(r_adp.exact_cofactor == {"ATP>ADP+Pi": 1} and r_adp.energy_coupling == "atp_adp_pi",
      f"C exact_cofactor/coupling ATP->ADP+Pi: {r_adp.exact_cofactor} / {r_adp.energy_coupling}")
r_gtp = run(f"{GTP}.CC(=O)O.CCN>>{GDP}.{PI}.CC(=O)NCC")
check(r_gtp.exact_cofactor == {"GTP>GDP+Pi": 1} and r_gtp.energy_coupling == "ntp_other",
      f"C exact_cofactor/coupling GTP->GDP+Pi: {r_gtp.exact_cofactor} / {r_gtp.energy_coupling}")
r_hyd = run("CC(=O)NCC.O>>CC(=O)O.CCN")
check(r_hyd.energy_coupling == "hydrolysis_uncoupled",
      f"C energy_coupling amide hydrolysis: {r_hyd.energy_coupling}")
r_thio = run("CC(=O)SC.CCN>>CC(=O)NCC.CS")
check(r_thio.energy_coupling == "thioester",
      f"C energy_coupling thioester aminolysis: {r_thio.energy_coupling}")

# D. real ModelSEED rows (SMILES copied verbatim from the corpus)
REAL = {
    "rxn04042 ADP:glucose 6-phosphotransferase": (
        "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O."
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O>>Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])[O-])"
        "[C@@H](O)[C@H]1O.O=P([O-])([O-])OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        {"alcohol": -1, "C-O-P_ester": 1}, {"NDP>NMP": 1}),
    "rxn14181 N-acetylbialaphos amidohydrolase": (
        "O.CC(=O)N[C@@H](CCP(C)(=O)[O-])C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)[O-]>>CC(=O)[O-]."
        "C[C@H](NC(=O)[C@H](C)NC(=O)[C@@H]([NH3+])CCP(C)(=O)[O-])C(=O)[O-]",
        {"sp:H2O": -1, "amide": -1, "carboxylic_acid": 1, "amine_primary": 1}, {}),
    "rxn00148 pyruvate kinase": (
        "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O."
        "CC(=O)C(=O)[O-]>>Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)"
        "[C@H]1O.C=C(OP(=O)([O-])[O-])C(=O)[O-]",
        {"ketone": -1, "enol-O-P": 1, "alkene": 1}, {"NTP>NDP": 1}),
}
for lbl, (rxn, d_exp, c_exp) in REAL.items():
    res = run(rxn)
    check(res.status == "ok" and res.delta == d_exp and res.cofactor == c_exp,
          f"D {lbl}: delta {res.delta} cof {res.cofactor}")

print(f"\n==== {len(FAIL)} failure(s) ====")
sys.exit(len(FAIL))
