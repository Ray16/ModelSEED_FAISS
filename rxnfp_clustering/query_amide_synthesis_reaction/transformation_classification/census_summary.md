# ModelSEED transformation-signature census (v3)

- Corpus: `../results/glutarate_cadaverine_20261126/reactions/all_reaction_scores.tsv` (33246 rows)
- Reactions with arrow: **33246**
- Status: ok 29221, unbalanced 4025
- R-group/wildcard policy: `balanced_methyl` — **7762** balanced wildcard reactions classified with `has_wildcard=1` alongside **21459** exact reactions
- Heavy-atom-unbalanced reactions (not classified; signature would be an artefact): **4025**
- Classified reactions: **29221**
- Panel: 85 SMARTS groups + 2 skeleton counts + 40 small-species tokens; tautomer canonicalisation: off
- Cofactor pairs removed (reactions carrying each tag): NAD(P)H 6134, SAM>SAH 1098, NTP>NDP 691, NTP>NMP+PPi 591, NTP>NDP+Pi 343, PAPS>PAP 142, quinol 129, FMNH2 68, NDP>NMP 34, ascorbate 23, 510meTHF>THF 13, NDP>NMP+Pi 12, 5mTHF>THF 11, F420H2 11, 10fTHF>THF 10, 510methenylTHF>THF 1, 5fTHF>THF 1
- Stage-1 energy coupling: uncoupled 9545, hydrolysis_uncoupled 8273, redox 6108, thioester 2417, group_donor 1225, atp_phospho 579, atp_amp_ppi 576, atp_adp_pi 314, ntp_other 184

| variant | distinct | ≥2 | ≥5 | ≥10 | reactions in classes ≥5 |
|---|--:|--:|--:|--:|--:|
| **primary**: groups + species, cofactor pairs removed, dir-folded | 3049 | 1513 | 632 | 362 | 87% |
| same, NOT direction-folded | 3342 | 1616 | 670 | 373 | 86% |
| same + cofactor tokens in the signature | 3419 | 1661 | 667 | 372 | 85% |
| organic groups only (no H2O/CO2/NH3/Pi... tokens) | 2277 | 1208 | 550 | 328 | 91% |

The ≥5 count is the defensible number of populated classes; the distinct total is dominated by a singleton tail of rare combinations.

## Reactions with no group change, by sub-type

| sub-type | n | meaning |
|---|--:|---|
| stereo_only | 311 | epimerase / racemase / anomerase |
| isomerisation | 277 | one species -> one species, same heavy formula and groups (mutase, skeletal rearrangement) |
| group_transfer | 249 | groups move between molecules with no net change (transaminase, transferase); needs atom mapping to resolve |
| group_transfer:amine_primary<->ketone | 193 |  |
| cofactor_group_transfer:C_mod | 162 |  |
| cofactor_group_transfer:N_mod | 106 |  |
| group_transfer:alcohol<->ester | 83 |  |
| cofactor_only | 55 | only cofactor pairs changed (e.g. NDP kinase) |
| group_transfer:O_glycoside+alcohol | 51 |  |
| group_transfer:carboxylic_acid | 50 |  |
| group_transfer:alcohol | 35 |  |
| group_transfer:thioester<->thiol | 31 |  |
| group_transfer:C-O-P_ester+alcohol | 18 |  |
| group_transfer:C-O-P_ester+amine_primary<->alcohol | 14 |  |
| group_transfer:alcohol<->alkene+ester | 12 |  |
| group_transfer:C-O-P_ester+ammonium_quaternary<->alcohol | 12 |  |
| group_transfer:C-O-P_ester<->alcohol | 10 |  |
| group_transfer:alkene | 7 |  |
| group_transfer:alcohol+carboxylic_acid | 7 |  |
| group_transfer:P-O-P_anhydride | 6 |  |
| group_transfer:aldehyde<->amine_primary | 6 |  |
| group_transfer:alcohol<->ketone | 6 |  |
| group_transfer:alcohol+amide | 6 |  |
| group_transfer:alcohol+amide<->ester | 6 |  |
| group_transfer:alcohol<->amine_primary+ester | 6 |  |
| group_transfer:alcohol<->alkene | 5 |  |
| group_transfer:thiol | 5 |  |
| group_transfer:amide+carboxylic_acid | 5 |  |
| group_transfer:alcohol<->ether | 5 |  |
| cofactor_group_transfer:O_mod | 5 |  |
| group_transfer:C-O-P_ester+ester<->alcohol | 5 |  |
| group_transfer:ketone | 5 |  |
| group_transfer:amine_primary | 4 |  |
| group_transfer:amine_primary<->guanidine | 4 |  |
| group_transfer:amine_primary<->ammonium_quaternary | 4 |  |
| group_transfer:carboxylic_acid<->heteroarom_N | 4 |  |
| group_transfer:thioether | 4 |  |
| group_transfer:alcohol+thioester<->thiol | 4 |  |
| group_transfer:carboxylic_acid+thioester<->thiol | 3 |  |
| group_transfer:amine_primary+carboxylic_acid<->ammonium_quaternary | 3 |  |
| group_transfer:ammonium_quaternary | 3 |  |
| group_transfer:alcohol+ketone<->aldehyde | 3 |  |
| group_transfer:imine | 3 |  |
| group_transfer:amide<->aryl_amine | 3 |  |
| group_transfer:amide+thiol | 3 |  |
| group_transfer:ketone<->oxime | 3 |  |
| group_transfer:amine_secondary | 2 |  |
| group_transfer:ester+ether | 2 |  |
| group_transfer:ester+ketone | 2 |  |
| group_transfer:aryl_amine<->phenol | 2 |  |
| group_transfer:carboxylic_acid<->ketone | 2 |  |
| group_transfer:amide<->carboxylic_acid | 2 |  |
| group_transfer:alkene+carboxylic_acid | 2 |  |
| group_transfer:amine_primary<->heteroarom_N | 2 |  |
| group_transfer:aryl_amine+heteroarom_N<->carboxylic_acid | 2 |  |
| group_transfer:amide+guanidine<->heteroarom_N | 2 |  |
| group_transfer:carboxylic_acid<->ether+heteroarom_N | 2 |  |
| group_transfer:alkene+thioester<->thiol | 2 |  |
| group_transfer:alkene+ketone<->phenol | 2 |  |
| group_transfer:C-O-P_ester<->sulfonic_acid | 2 |  |
| group_transfer:aryl_amine | 2 |  |
| group_transfer:aryl_amine+thioester<->thiol | 1 |  |
| group_transfer:alkene+ester | 1 |  |
| group_transfer:alcohol<->amide | 1 |  |
| group_transfer:amine_secondary+ketone<->lactam | 1 |  |
| group_transfer:heteroarom_N | 1 |  |
| group_transfer:amine_primary<->carboxylic_acid | 1 |  |
| group_transfer:alcohol+heteroarom_S | 1 |  |
| group_transfer:alcohol+alkene | 1 |  |
| group_transfer:alkene<->amide+thiol | 1 |  |
| group_transfer:heteroarom_N<->nitrile | 1 |  |
| group_transfer:sulfonium | 1 |  |
| group_transfer:sulfinic_acid | 1 |  |
| group_transfer:alcohol+ketone | 1 |  |
| group_transfer:ammonium_quaternary+ketone | 1 |  |
| group_transfer:carboxylic_acid<->heteroarom_N+phenol | 1 |  |
| group_transfer:organohalide | 1 |  |
| group_transfer:thioether<->thiol | 1 |  |
| group_transfer:phenol | 1 |  |
| group_transfer:amide<->amine_primary | 1 |  |
| group_transfer:ester | 1 |  |
| group_transfer:ether | 1 |  |
| group_transfer:alcohol+ester<->ammonium_quaternary | 1 |  |
| group_transfer:C-O-P_ester+ammonium_quaternary | 1 |  |
| group_transfer:alcohol<->ammonium_quaternary | 1 |  |
| group_transfer:alkene+amine_primary<->ammonium_quaternary | 1 |  |
| group_transfer:C-O-P_ester+ammonium_quaternary<->alkene | 1 |  |
| group_transfer:alcohol+alkene<->ammonium_quaternary | 1 |  |
| group_transfer:C-O-P_ester+alcohol<->alkene | 1 |  |
| group_transfer:C-O-P_ester<->P-O-P_anhydride+alcohol | 1 |  |
| group_transfer:heteroarom_N+thioester<->thiol | 1 |  |
| group_transfer:C-O-P_ester+ether<->alcohol | 1 |  |
| group_transfer:carboxylic_acid<->lactam | 1 |  |

## Agreement with EC (reactions with an EC number)

Homogeneity = do classes stay within one EC group; completeness = does one EC group stay in one class; purity = share of reactions matching their class's majority EC.  High homogeneity + low completeness = classes are finer than / cut across EC, which is expected for a transformation scheme.

| EC depth | n rxns | n EC groups | n classes | homogeneity | completeness | V | purity |
|---|--:|--:|--:|--:|--:|--:|--:|
| EC1 | 14128 | 6 | 1721 | 0.918 | 0.227 | 0.364 | 0.961 |
| EC2 | 14093 | 65 | 1718 | 0.920 | 0.513 | 0.658 | 0.912 |
| EC3 | 13937 | 246 | 1705 | 0.894 | 0.636 | 0.743 | 0.866 |

EC coverage of classified reactions: 14128/29221 (48%); every classified reaction gets a class.

## Top 25 classes

| class | # rxns | signature | top EC3 (share) | example rxn_ids |
|---|--:|---|---|---|
| T00001 | 1447 | -C-O-P_ester, +O_glycoside, -alcohol, -glycosyl_phosphate | 2.4.1 (90%) | rxn00356, rxn00581, rxn00618 |
| T00002 | 1305 | -alcohol, +ketone | 1.1.1 (87%) | rxn00004, rxn00145, rxn00146 |
| T00003 | 855 | -alcohol, +ester, -thioester, +thiol | 2.3.1 (99%) | rxn00423, rxn00753, rxn01133 |
| T00004 | 690 | +alkene | 1.3.1 (60%) | rxn00284, rxn00668, rxn00800 |
| T00005 | 626 | +alcohol, +carboxylic_acid, -ester, -sp:H2O | 3.1.1 (99%) | rxn00038, rxn00235, rxn00754 |
| T00006 | 619 | -amide, +amine_primary, +carboxylic_acid, -sp:H2O | 3.5.1 (52%) | rxn00044, rxn00291, rxn00318 |
| T00007 | 589 | -alcohol, +aldehyde | 1.1.1 (79%) | rxn00324, rxn00328, rxn00331 |
| T00008 | 549 | +alcohol, +sp:H2O, -sp:O2 | 1.14.13 (68%) | rxn00843, rxn00844, rxn01061 |
| T00009 | 547 | -O_glycoside, +alcohol, +hemiacetal, -sp:H2O | 3.2.1 (98%) | rxn00016, rxn00020, rxn00022 |
| T00010 | 498 | +C-O-P_ester, -alcohol | 2.7.1 (93%) | rxn00077, rxn00078, rxn00100 |
| T00011 | 432 | -alcohol, +alkene, +sp:H2O | 4.2.1 (95%) | rxn00799, rxn00974, rxn01388 |
| T00012 | 387 | -C-O-P_ester, +alcohol, -sp:H2O, +sp:Pi | 3.1.3 (97%) | rxn00088, rxn00123, rxn00132 |
| T00013 | 363 | +amide, -amine_primary, -thioester, +thiol | 2.3.1 (94%) | rxn00192, rxn00316, rxn00344 |
| T00014 | 340 | -aldehyde, +carboxylic_acid, -sp:H2O | 1.2.1 (91%) | rxn00149, rxn00150, rxn00183 |
| T00015 | 327 | +ether, -phenol | 2.1.1 (99%) | rxn00596, rxn00922, rxn01426 |
| T00016 | 324 | -carboxylic_acid, +thioester, -thiol | 6.2.1 (99%) | rxn00172, rxn00175, rxn00285 |
| T00017 | 318 | -C-O-P_ester, +O_glycoside, -glycosyl_phosphate, -phenol | 2.4.1 (99%) | rxn00923, rxn00967, rxn01557 |
| T00018 | 311 | (no FG change: stereo_only) | 5.1.3 (41%) | rxn00193, rxn00214, rxn00283 |
| T00019 | 288 | -carboxylic_acid, +sp:CO2 | 4.1.1 (87%) | rxn00103, rxn00127, rxn00162 |
| T00020 | 277 | (no FG change: isomerisation) | 5.3.1 (26%) | rxn00195, rxn00223, rxn00321 |
| T00021 | 267 | +alcohol, +arom_ring, -aryl_amine, +heteroarom_N, +sp:H2O, -sp:O2 | 1.14.14 (94%) | rxn25044, rxn26815, rxn26840 |
| T00022 | 249 | (no FG change: group_transfer) | 2.7.8 (19%) | rxn00068, rxn00074, rxn00224 |
| T00023 | 240 | +phenol, +sp:H2O, -sp:O2 | 1.14.13 (87%) | rxn00524, rxn00586, rxn00959 |
| T00024 | 234 | +amide, -amine_primary, -carboxylic_acid | 6.3.2 (67%) | rxn00351, rxn00528, rxn00646 |
| T00025 | 214 | +carboxylic_acid, -sp:H2O, -thioester, +thiol | 3.1.2 (88%) | rxn00170, rxn00287, rxn00352 |

## Panel

| group | SMARTS | meaning |
|---|---|---|
| alcohol | `[OX2H1][CX4;!$(C([OX2H1])[OX2,NX3,SX2])]` | aliphatic OH (excludes hemiacetal/gem-diol/hemiaminal/hemithioacetal carbons) |
| hemiacetal | `[OX2H1][CX4]([OX2][#6])` | hemiacetal/hemiketal OH (cyclic sugars) |
| gem_diol | `[OX2H1][CX4][OX2H1]` | carbonyl hydrate C(OH)2 |
| hemiaminal | `[OX2H1][CX4;!$(C([OX2H1])[OX2])]([NX3])` | carbinolamine / hemiaminal C(OH)(N) |
| hemithioacetal | `[OX2H1][CX4;!$(C([OX2H1])[OX2,NX3])]([SX2][#6])` | hemithioacetal C(OH)(SR) |
| phenol | `[OX2H1]c` | aromatic OH |
| enol | `[OX2H1][CX3]=[CX3]` | enol OH |
| ether | `[OX2;!a;!r3]([#6;!$([#6]=[O,S,N]);!$([CX4]([OX2])[OX2,#7,#16])])[#6;!$([#6]=[O,S,N]);!$([CX4]([OX2])[OX2,#7,#16])]` | C-O-C ether (excludes acetal/hemiacetal/ester/epoxide/glycoside O) |
| epoxide | `[OX2r3]([#6])[#6]` | epoxide O |
| acetal | `[CX4;!$(C([OX2;R])[OX2;!R])]([OX2][#6])[OX2][#6]` | acetal/ketal C that is not a glycosidic centre |
| O_glycoside | `[CX4;R]([OX2;R][#6])[OX2;!R][#6]` | glycosidic C: ring-O + exocyclic O-C |
| N_glycoside | `[CX4;R]([OX2;R][#6])[#7]` | N-glycosidic C (nucleosides, glycosylamines) |
| S_glycoside | `[CX4;R]([OX2;R][#6])[SX2;!R][#6]` | S-glycosidic C (thioglycosides, glucosinolates) |
| glycosyl_phosphate | `[CX4;R]([OX2;R][#6])[OX2;!R][PX4]` | anomeric glycosyl phosphate C (sugar-1-phosphates, NDP-sugars) |
| aldehyde | `[CX3;$([CH1][#6]),$([CH2])]=[OX1]` | aldehyde C |
| ketone | `[#6][CX3](=[OX1])[#6]` | ketone C |
| arom_carbonyl | `[cX3](=[OX1])` | aromatic ring carbonyl C (nucleobases, pyrones, coumarins, flavins) |
| carboxylic_acid | `[CX3;$(C[#6]),$([CH1])](=[OX1])[OX2H1,OX1-]` | carboxylic acid / carboxylate |
| ester | `[CX3;$(C[#6]),$([CH1])](=[OX1])!@[OX2][#6;!$([#6]=[OX1])]` | acyclic carboxylic ester (excludes anhydrides) |
| lactone | `[CX3;$(C[#6]),$([CH1])](=[OX1])@[OX2;R][#6;!$([#6]=[OX1])]` | cyclic ester (excludes cyclic anhydrides/carbonates/carbamates) |
| anhydride | `[CX3](=[OX1])[OX2][CX3]=[OX1]` | carboxylic anhydride (bridging O) |
| carbonate | `[CX3;!$(C[#6]);!$(C[#7])](=[OX1])([OX2][#6])[OX2,OX1-]` | carbonate (mono/di)ester |
| hydroperoxide | `[OX2H1][OX2][#6;!$([#6]=[OX1])]` | C-O-OH (excludes peroxyacids) |
| peroxyacid | `[CX3;$(C[#6]),$([CH1])](=[OX1])[OX2][OX2H1]` | peroxycarboxylic acid C(=O)OOH |
| peroxide | `[#6][OX2][OX2][#6]` | C-O-O-C |
| amide | `[CX3;$(C[#6]),$([CH1])](=[OX1])!@[NX3;!$(N([CX3]=[OX1])[CX3]=[OX1]);!$(N[OX2H1])]` | acyclic carboxamide incl. peptide (excludes imide/urea/carbamate/hydroxamic acid) |
| lactam | `[CX3;$(C[#6]),$([CH1])](=[OX1])@[NX3;R;!$(N([CX3]=[OX1])[CX3]=[OX1]);!$(N[OX2H1])]` | cyclic amide |
| hydroxamic_acid | `[CX3;$(C[#6]),$([CH1])](=[OX1])[NX3][OX2H1]` | hydroxamic acid C(=O)-N-OH |
| imide | `[CX3](=[OX1])[NX3][CX3]=[OX1]` | imide N |
| urea | `[NX3][CX3](=[OX1])[NX3]` | urea C |
| carbamate | `[NX3][CX3](=[OX1])[OX2][#6]` | carbamate ester C |
| carbamic_acid | `[NX3][CX3](=[OX1])[OX2H1,OX1-]` | carbamic acid (e.g. carboxy-lysine, carboxybiotin) |
| thioester | `[CX3;$(C[#6]),$([CH1])](=[OX1])[SX2][#6]` | thioester C |
| acyl_phosphate | `[CX3](=[OX1])[OX2][PX4]` | acyl phosphate / acyl adenylate (C(=O)-O-P) |
| amine_primary | `[NX3;H2;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16])][CX4]` | aliphatic R-NH2 |
| amine_secondary | `[NX3;H1;!a;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16]);!$(Na)]([CX4])[CX4]` | aliphatic R2NH |
| amine_tertiary | `[NX3;H0;!a;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16]);!$(Na)]([CX4])([CX4])[CX4]` | aliphatic R3N |
| ammonium_quaternary | `[NX4+;H0]` | permanent R4N+ |
| aryl_amine | `[NX3;!a;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16])]c` | aromatic C-NH2/NHR/NR2 |
| enamine | `[NX3;!a;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16]);!$(Na)][CX3]=[CX3]` | enamine C=C-NR2 |
| imine | `[CX3;!$(C(~[#7])~[#7]);!$(C[OX2,SX2])]=[NX2;!a;!$(N[#7,#8])]` | C=N imine / Schiff base (excludes amidine/oxime/hydrazone) |
| iminium | `[CX3;!$(C(~[#7])~[#7])]=[NX3+;!a;!$(N~[OX1-])]` | C=N+R2 iminium that cannot be neutralised (tertiary) |
| amidine | `[CX3;$(C[#6]),$([CH1])](=[NX2;!$(N[#7,#8])])[NX3]` | amidine C |
| guanidine | `[NX3][CX3](=[NX2])[NX3]` | guanidine C |
| nitrile | `[NX1]#[CX2]` | nitrile C |
| oxime | `[CX3]=[NX2][OX2H1]` | oxime N |
| hydrazone | `[CX3]=[NX2][NX3]` | hydrazone C=N-N |
| hydroxylamine | `[NX3;!$(N=*);!$(N[#6]=[O,S,N])][OX2H1]` | N-OH |
| nitro | `[$([NX3+](=[OX1])[OX1-]),$([NX3](=[OX1])=[OX1])][#6]` | nitro N |
| nitroso | `[#6][NX2]=[OX1]` | C-N=O |
| azo | `[#6][NX2]=[NX2][#6]` | azo N=N |
| hydrazine | `[NX3][NX3]` | N-N single bond |
| N_oxide | `[#7+;!$([#7]=[OX1])][OX1-]` | N-oxide (nitro excluded) |
| thiol | `[SX2H1][#6]` | R-SH |
| thioether | `[SX2;!a]([#6;!$([#6]=[O,S,N])])[#6;!$([#6]=[O,S,N])]` | C-S-C (excludes thioester S) |
| disulfide | `[SX2;!H1][SX2;!H1]` | R-S-S-R (excludes persulfide) |
| persulfide | `[SX2H1][SX2][#6]` | R-S-SH persulfide |
| thiosulfinate | `[SX2][SX3](=[OX1])[#6]` | R-S-S(=O)-R |
| sulfonium | `[SX3+;!$([SX3+][OX1-])][#6]` | R3S+ (excludes dipolar sulfoxide) |
| sulfoxide | `[$([SX3](=[OX1])([#6])[#6]),$([SX3+]([OX1-])([#6])[#6])]` | R2S=O (hypervalent or dipolar) |
| sulfone | `[SX4](=[OX1])(=[OX1])([#6])[#6]` | R2SO2 |
| sulfenic_acid | `[SX2]([#6])[OX2H1,OX1-]` | R-S-OH |
| sulfinic_acid | `[SX3](=[OX1])([#6])[OX2H1,OX1-]` | R-S(=O)-OH |
| sulfonic_acid | `[SX4](=[OX1])(=[OX1])([#6])[OX2H1,OX1-]` | C-SO3H |
| sulfonate_ester | `[SX4](=[OX1])(=[OX1])([#6])[OX2][#6]` | C-SO2-O-C |
| sulfonamide | `[SX4](=[OX1])(=[OX1])([#6])[NX3]` | C-SO2-NR2 |
| sulfate_ester | `[#6][OX2][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]` | O-sulfate monoester (sulfotransferase product) |
| sulfamate | `[NX3][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]` | N-sulfate |
| thiourea | `[NX3][CX3](=[SX1])[NX3]` | thiourea C |
| isothiocyanate | `[NX2]=[CX2]=[SX1]` | isothiocyanate N=C=S |
| thiocarbonyl | `[#6;!$([#6]([NX3])[NX3]);!$([CX2]=[NX2])]=[SX1]` | C=S (excludes thiourea/isothiocyanate) |
| C-O-P_ester | `[CX4,c][OX2][PX4]` | phosphate ester link from sp3/aryl C (each C-O-P counts) |
| enol-O-P | `[CX3]=[CX3][OX2][PX4]` | enol phosphate link (PEP) |
| P-O-P_anhydride | `[PX4][OX2][PX4]` | phosphoanhydride bridge |
| P-O-S_anhydride | `[PX4][OX2][SX4]` | phospho-sulfate anhydride (APS/PAPS) |
| N-P | `[#7][PX4]` | phosphoramidate N-P |
| C-P | `[#6][PX4]` | phosphonate C-P |
| heteroarom_N | `[n]` | aromatic ring N (pyridine, pyrrole, purine, pyrimidine) |
| heteroarom_O | `[o]` | aromatic ring O (furan, oxazole) |
| heteroarom_S | `[s]` | aromatic ring S (thiophene, thiazole) |
| organohalide | `[#6][F,Cl,Br,I]` | C-halogen |
| organoselenium | `[#6][Se]` | C-Se (selenocysteine, selenomethionine) |
| organoarsenic | `[#6][As]` | C-As organoarsenic |
| alkene | `[CX3]=[CX3]` | non-aromatic C=C (enol C=C included) |
| alkyne | `[CX2]#[CX2]` | C#C |
| ring | (computed) | SSSR ring count |
| arom_ring | (computed) | aromatic ring count |
