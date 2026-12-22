# Thermal metrology for sampled wafer control

**Pilot fast optical measurements on representative pads.** In the [50–200 nm thickness window](https://www.freepatentsonline.net/4522510.html), the heat path can change measurably even when the instrument averages many lines. A buried defect must intercept enough heat flow to produce contrast. Sparse sampling can flag systematic drift but will miss randomly located voids.

## Speed and incumbent benchmarks

Published examples use different recipes. Acquisition excludes loading, alignment, preparation and fitting unless specified. Vendor figures are claims. A point time alone cannot establish wafers per hour.

| Method | Evidence |
|---|---|
| TDTR | [Full delay scan about 2 min/point. Fixed delay under 0.5 s including motion, 10,000 points in about 80 min](https://patrickehopkins.com/wp-content/uploads/2025/03/milich2025aa.pdf#page=3) on thermally grown oxide. The shortcut assumes other parameters remain stable. |
| FDTR | [Six-frequency imaging, 0.12 s/pixel and 50 min per image set](https://www.researchgate.net/profile/Carlo-Maragliano/publication/258250435_Thermal_property_microscopy_with_frequency_domain_thermoreflectance/links/02e7e5269a6337a1ed000000/Thermal-property-microscopy-with-frequency-domain-thermoreflectance.pdf#page=8). This is a selected-frequency recipe. |
| Commercial thermoreflectance | Laser Thermal specifies [SSTR-F under 30 s/location](https://laserthermal.com/wp-content/uploads/2023/12/SSTR-F_SpecsSheet-4.pdf#page=3) and [FASTR typically under 1 s for SSTR and under 90 s for FDTR per location](https://laserthermal.com/products/fastr-thermal-metrology-instrument/). Production cycle times UNCONFIRMED. |
| Therma-Probe, modulated optical reflectance | [About 1 s per measurement](https://backend.orbit.dtu.dk/ws/portalfiles/portal/7831934/Dirch_Hjorth_Petersen_phdthesis_2009.pdf#page=42) in an anneal-monitor comparison. A separate [electron-beam study mapped 121 sites/wafer](https://patents.google.com/patent/US20050184257A1/en). A [TP-500 reseller quotes up to 120 wafers/h](https://caeonline.com/buy/wafer-testing-and-metrology/kla-tencor-therma-wave-tp-500/293823526), UNCONFIRMED by manufacturer or matched recipe. [Lattice damage contributes to the reading](https://patents.google.com/patent/US6426644B1/en). |
| [3ω](https://pubmed.ncbi.nlm.nih.gov/41532786/) and suspended devices | [Frequency modulation reduced hours to minutes](https://pubmed.ncbi.nlm.nih.gov/41532786/). Exact time for the [Shin group’s dual-domain method](https://www.citedrive.com/en/discovery/a-dual-domain-3b-i%CF%89i-b-method-for-measuring-the-in-plane-thermal-conductivity-of-high-conductive-thin-films/) or suspended thermometry UNCONFIRMED. Patterning, release where required and electrical probing favor dedicated monitors. |
| SThM | [Reported 5 vs 50 ms/point, estimated 6 vs 60 min for 256 × 256 pixels](https://pmc.ncbi.nlm.nih.gov/articles/PMC9419519/pdf/#page=6) with microfabricated vs Wollaston probes. |
| Picosecond ultrasonics | [Rudolph MetaPULSE, 70 wafers/h, 1–2% accuracy, 0.5% repeatability](https://www.sec.gov/Archives/edgar/vprr/0305/03057117.pdf#page=8), historical opaque-film specification. Current Onto recipe UNCONFIRMED. Thickness comes from acoustic travel time. |
| OCD | [KLA SpectraCD-XT under 2 s move-acquire-measure and over 100 wafers/h](https://d1io3yog0oux5.cloudfront.net/_3695b1767b1d7e5550a3c21cb5c3e250/klatencor/db/1157/9971/annual_report/2007_AR.pdf#page=21). Separate [etched polysilicon study, 250 nm nominal, static/dynamic CD repeatability 0.63/0.78 nm at 3σ](https://scispace.com/papers/scatterometry-for-cd-measurements-of-etched-structures-5dn5j2i859). |
| Ellipsometry | [Film Sense typical 49-point map in 2.5 min on 300 mm wafers, 0.002 nm typical thickness repeatability](https://film-sense.com/film-sense-automated-mapping-systems/). |

Other reference points include [XRR repeatability contributions of 0.001–0.030 nm for hafnia](https://www.bipm.org/documents/20126/66459791/CCQM-P190.pdf/5eaf9732-659b-fc91-c1b9-7d14f25112d1?t=1792660072448&version=1.5#page=71) and [Hitachi’s general CD-SEM estimate of about 1% at 3σ](https://www.hitachi-hightech.com/global/en/knowledge/semiconductor/room/manufacturing/cd-sem.html). These statistics cover different samples and measurands. They cannot establish relative accuracy on a common wafer.

## What dimensions were actually measured?

**Metal thickness, yes.** Schmidt et al. [simultaneously fitted in-plane conductivity and thermal mass for Au and Al on fused silica over roughly 20–100 nm](https://www.conoptics.com/wp-content/uploads/2013/08/Characterization_of_thin_metal_films_via_fdt.pdf#page=3). Thickness requires assumed density and heat capacity. [Figure 3 shows one pair near 70 and 61 nm, roughly 9 nm apart, and another near 96 and 94 nm, roughly 2 nm apart](https://www.conoptics.com/wp-content/uploads/2013/08/Characterization_of_thin_metal_films_via_fdt.pdf#page=3). These are approximate graph readings against AFM. Axis labels and caption reverse the assignments. Neither difference measures repeatability.

A [thermal-wave patent reports Al/Si and Al/oxide/Si data, ±2% thickness sensitivity over 50–2,500 nm with 1 s averaging](https://www.freepatentsonline.net/4522510.html). [Coated Al photothermal measurements achieved few-nm resolution](https://iopscience.iop.org/issue/1347-4065/44/6S). Independent production accuracy and isolated dielectric thickness repeatability in the target range remain UNCONFIRMED. [FDTR also fitted wedged silicon down to 100 nm](https://nanoheat.stanford.edu/wp-content/uploads/2021/09/Simultaneous-thickness-and-thermal-conductivity-measurements-of-thinned-silicon-from-100-nanometers-to-17-microns.pdf#page=4), a semiconductor example.

Direct thermal extraction of lateral CD, linewidth, pitch, trench or etch depth at target dimensions with validated precision is UNCONFIRMED. Changes in fill fraction, conductivity and interface resistance can produce similar signals.

## Thickness limits for conductivity

These are thin examples found. Absolute records are UNCONFIRMED.

- [Liu et al., APL, DOI 10.1063/5.0154177](https://doi.org/10.1063/5.0154177) report [300 nm Cu at 346 W m⁻¹ K⁻¹](https://www.citedrive.com/en/discovery/a-dual-domain-3b-i%CF%89i-b-method-for-measuring-the-in-plane-thermal-conductivity-of-high-conductive-thin-films/) using a low-conductivity substrate and electrode array. No lower cutoff appears in the abstract. A full-text limit is UNCONFIRMED. At fixed conductivity, lateral sheet conductance scales with thickness. [At 50 nm it would be one-sixth of the 300 nm case](https://www.citedrive.com/en/discovery/a-dual-domain-3b-i%CF%89i-b-method-for-measuring-the-in-plane-thermal-conductivity-of-high-conductive-thin-films/) by scaling alone. Recheck substrate leakage, electrode shunting and fit uncertainty on a thickness ladder.
- [Cross-plane 3ω reached 8 nm in a dielectric series](https://www.tandfonline.com/doi/abs/10.1080/108939597200421), with interfaces depressing apparent conductivity. [Modified in-plane 3ω measured nominally 125 nm Al](https://www.sciencedirect.com/science/article/pii/S1359645410005380) using a different geometry.
- [TDTR included 1 nm titania in a thickness series](https://www.researchgate.net/publication/325138540_Thermal_conductivity_and_thermal_boundary_resistance_of_atomic_layer_deposited_high-_k_dielectric_aluminum_oxide_hafnium_oxide_and_titanium_oxide_thin_films_on_silicon). Independent intrinsic conductivity from that specimen alone is UNCONFIRMED. [TDTR probed 27 nm Cu](https://patrickehopkins.com/wp-content/uploads/2024/11/islam2024ab.pdf#page=17). [FDTR reached about 20 nm for metal films](https://www.conoptics.com/wp-content/uploads/2013/08/Characterization_of_thin_metal_films_via_fdt.pdf#page=4), and [49–56 nm titania measured by FDTR included both interfaces](https://www.sciencedirect.com/science/article/abs/pii/S1359645424005160).
- Other conductivity examples include [20 nm Cu on glass, 109 ± 55 W m⁻¹ K⁻¹](https://www.researchgate.net/publication/304403271_Thermal_Diffusivity_and_Thermal_Conductivity_of_Copper_Thin_Films_at_Ambient_Conditions), [Ru and W series starting at 20 nm by SSTR, conference abstract](https://meetings-archive.aps.org/mar/2023/t00/105/), [roughly 100 nm Co](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.92.214410), [102 nm Mo](https://kyutech.repo.nii.ac.jp/record/3632/files/ApplPhysLett_98_023114.pdf#page=3) and [86 nm TiN](https://www.sciencedirect.com/org/science/article/pii/S2516023025005623).

## Buried defects and arrays

The smallest clearly dimensioned buried void I verified was [250 nm wide between Al wires](https://theses.gla.ac.uk/3134/1/1999millsphd.pdf#page=126). After oxide thinning, [maximum detectable cover was 225 ± 25 nm](https://theses.gla.ac.uk/3134/1/1999millsphd.pdf#page=109). Scan duration and isolated target-range void or delamination detection are UNCONFIRMED. The SThM timing above belongs to another experiment.

[FDTR detected base voids and sidewall gaps in micrometre-scale Cu pads with FIB-SEM confirmation](https://www.sciencedirect.com/science/article/pii/S1359431126006472). [Blind TSV test keys produced measurable differential resistance before thinning](https://imapsource.org/article/57019-feasibility-study-of-a-3d-ic-integration-system-in-packaging-sip-from-a-300mm-multi-project-wafer-mpw.pdf#page=4). A calibrated average signal specific to nanoscale line or hole fill seams remains UNCONFIRMED.

## Ranked pilot choices

- **First — implant or anneal drift.** Benchmark against incumbent Therma-Probe and sheet resistance. Retain MOR where damage contrast predicts excursions earlier.
- **Second — blanket dielectric or bond-stack thermal resistance.** Use fixed-delay TDTR against ellipsometry plus bond acoustic microscopy. Require extra sensitivity to thermally poor interfaces at unchanged thickness.
- **Third — metal heat spreading on witness pads.** Compare SSTR against four-point probe plus MetaPULSE. Proceed only if thermal data predict failures beyond resistivity and thickness.
- **Fourth — systematic fill loss on dense arrays.** Compare differential thermal pads against via-chain resistance and OCD, with destructive cross-section validation. Reject if geometry variation masks fill loss.

Time the complete wafer recipe, including any transducer deposition. I see no throughput advantage for routine CD, pitch, film thickness or random-defect searches. Reserve contact scans and fabricated electrical structures for diagnosis and calibration.

END OF FINDINGS
