# Should a memory metrology and inspection team work with NUS HEAT Lab?

**Decision as of 22 December 2026 — decline as lead for inline 10–20 nm defect discovery. Invite a scoped discussion on wafer-test cooling and film thermal metrology.** For buried bond defects, first require a partner with validated thermoreflectance mapping and independent defect ground truth. The most directly relevant industrial evidence is [NUS’s description of high-power wafer testing](https://cde.nus.edu.sg/news-detail/shine-and-tsmc-launch-collaborative-research-initiative/). The strongest metrology evidence is [electrical measurement of Cu films](https://doi.org/10.1063/5.0154177) and [suspended measurements on individual crystals](https://doi.org/10.1039/D5NR02286J).

The decision criterion here is finding an unknown defect on a patterned wafer. A thin test layer, a nanoscale specimen, an instrument’s surface resolution, and the diameter of a detectable buried void are four different quantities. No source below establishes blind detection at 10–20 nm with measured false calls, coverage and wafer throughput. Even a 10 nm surface thermal map would need defect-specific contrast and a viable search area.

## What the collaboration could cover

**Confirmed industry scope.** [HEAT news](https://sites.google.com/view/heatlabatnus/news) dates the start to May 2024. [NUS Engineering](https://cde.nus.edu.sg/news-detail/shine-and-tsmc-launch-collaborative-research-initiative/) identifies the 21 May SHINE–TSMC kickoff, Aaron Thean as lead and Sunmi Shin as co-investigator for thermoelectric temperature management during high-power wafer tests. The other project concerned waveguides and microlenses under a different lead. Current status, financial terms, hardware, achieved wafer temperature uniformity, specific memory products, inspection work and IP rights are **UNCONFIRMED**. Do not attribute the [wearable cooler result](https://doi.org/10.1038/s44435-025-00002-1) to this contract.

**Proposed first experiment, not a reported result.** Give HEAT blinded blanket Cu/dielectric splits and patterned surrogate coupons with known film thickness, line fill and thermal history. Compare dual-domain 3ω with four-point electrical data, thickness metrology and a reference thermal method. Require separate estimates of repeatability, between-coupon variation, heater contact bias, model sensitivity and time per site. Proceed only if known process splits separate reproducibly after thickness and fill corrections.

**Optional bond experiment.** Use deliberately varied unbonded areas and depths plus clean controls on matched Si/oxide and Cu/dielectric coupons. Start with micrometre-scale targets. Have an FDTR partner map the samples without target coordinates and verify a stratified sample by acoustic imaging and FIB cross-section. Score probability of detection by size and depth, nuisance calls per area, localization error and preparation plus acquisition time. If only aggregate resistance separates, keep it as process metrology. Require a separate blind trial on real memory patterns before making an inspection claim. These are recommendations based on the [fusion-bond experiment](https://doi.org/10.1063/5.0224398), not HEAT capabilities.

## Technique-by-technique evidence

“HEAT” includes NUS co-authored work. Equipment ownership and the site of each measurement cannot be inferred from authorship. All wafer-per-hour rates and all 10–20 nm buried-defect limits in this table are **UNCONFIRMED**.

| Method | HEAT evidence | Independent evidence and throughput | MI judgment |
|---|---|---|---|
| Suspended microthermometers | [F16CuPc](https://pubs.rsc.org/en/content/articlepdf/2025/nr/d5nr02286j) ribbons grown 1–10 µm wide, measured lengths 5.6–17.2 µm. [Silica polaritons](https://doi.org/10.1021/acsnano.5c04594) and [bilayer emissivity](https://doi.org/10.1021/acs.nanolett.6c00126) extend the platform’s subject matter. | [Three-island study](https://www.sciencedirect.com/science/article/pii/S0921510726002564) cites 5–10 pW/K for existing devices. That is conductance sensitivity. Each bridge needs an integrated specimen. Cycle time UNCONFIRMED. | Strong for isolated lines and material physics. Suspension changes the environment and precludes intact buried-stack screening. |
| 3ω | [Dual-domain experiment](https://doi.org/10.1063/5.0154177) used 1 µm wide, 2 mm long electrodes spaced 2–11 µm apart, 5/50 nm Ti/Al metallization and a 300 nm Cu test film. | [Independent parylene C work](https://doi.org/10.1007/s10973-020-09612-z) used 210, 440 and 760 nm films to study interface contributions. Patterning plus electrical sweeps, elapsed time UNCONFIRMED. | Direct fit for coupon conductivity. Separate interface resistance through calibrated thickness series. A heater averages over its thermal field. |
| Scanning thermal microscopy (SThM) | HEAT operation UNCONFIRMED. | [Secondary review](https://doi.org/10.1021/acsmeasuresciau.5c00003) quotes 10 nm and 10 mK. [Buried-void experiment](https://www.sciencedirect.com/science/article/abs/pii/S0304399199000479) detected contrast through over 200 nm of passivation, but initially missed 0.25 µm wide voids before thinning. Serial probe raster, representative patterned-wafer speed UNCONFIRMED. | Possible targeted surface failure analysis. Best surface figures do not predict buried resolution. Control topography and contact force. |
| Reflectance thermography and TDTR | [Ultrafast acoustic spectroscopy](https://doi.org/10.1016/j.pacs.2023.100489) probes carrier coupling. Independent HEAT TDTR maps UNCONFIRMED. | [Optical thermoreflectance imaging](https://par.nsf.gov/servlets/purl/10180296) reports ~200–250 nm surface resolution. [Dual-frequency TDTR](https://doi.org/10.1021/acsami.1c06212) mapped weak Ga₂O₃/SiC bonding at ≤20 MW m⁻² K⁻¹ over 200 × 200 µm. [Sparse TDTR](https://doi.org/10.1038/s44435-026-00022-5) reports ~1 hour for 20 × 20 pixels, 0.25 s per measurement point. | Spot-check thermal boundary conductance and multilayers. Field of view and time-delay resolution are not defect resolution. The three numbers come from separate systems. |
| FDTR | HEAT operation UNCONFIRMED. [GaN/BAs](https://doi.org/10.1002/advs.77516) is computational. | [Fusion-bond study](https://doi.org/10.1063/5.0224398) measured 0.2 and 0.5 m² K/MW and mapped void regions ~15 µm below the surface. [Hybrid-bond Cu study](https://www.sciencedirect.com/science/article/pii/S1359431126006472) measured 160–220 W m⁻¹ K⁻¹ in pads of 5 µm radius. [TIM study](https://www.sciencedirect.com/science/article/pii/S1359431126012500) reports ~10 µm spatial resolution. Multifrequency spot scans, production rate UNCONFIRMED. | Best outside precedent for buried bond contrast. A pad measurement does not demonstrate void detection in that pad. |
| Thermal emission and mid-IR | [GST/silica](https://doi.org/10.1039/D3NR02079G) and [h-BN/silica](https://doi.org/10.1021/acs.nanolett.6c00126) measure engineered emitters. [Earlier pre-NUS work](https://pmc.ncbi.nlm.nih.gov/articles/PMC6435684/) used 100 nm thick ribbons. | [IR photothermal overview](https://cdn.leonardodrs.com/uploads/wp-content/uploads/sites/3/2017/08/Chemical-Imaging-using-Infrared-Photo-thermal-Microspectroscopy.pdf) discusses conventional IR scale around 10 µm. HEAT emission experiments give specimen-integrated signals. Mapping rate UNCONFIRMED. | Consider patterned-array emissivity or coating changes. No demonstrated isolated nanoscale flaw localization. |
| Photothermal and related photoacoustic | HEAT defect imaging UNCONFIRMED. [Metal-assisted acoustic method](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128220) measures deformation potential. | [Video-rate mid-IR photothermal microscopy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10266719/) reports down to 230 nm and a 10 fps spectral sweep on biological samples. [Photoacoustic imaging](https://doi.org/10.1063/1.1150553) showed voids in directly bonded silicon including IR-opaque conditions. Minimum void and rate UNCONFIRMED. | Distinguish chemical absorption imaging from acoustic detection of heat. Neither result transfers directly to patterned memory. |

### Memory-specific evidence from other teams

- [3D NAND package study](https://doi.org/10.1109/TED.2026.3667123) used optical-fiber sensing and IR imaging on a decapsulated module to validate heat-flow modeling. This supports package thermal characterization. Individual word-line or channel-hole defect discovery is UNCONFIRMED.
- [Logic plus WideIO DRAM](https://doi.org/10.1109/TCAD.2015.2474382) used test-chip heaters and temperature sensors to validate thermal models. This is a useful wafer-test analogy. Cell-defect localization is UNCONFIRMED.
- [HBM joint resistance study](https://ieeexplore.ieee.org/abstract/document/10195397/) considers 12 stacks and beyond and predicts remaining thermal challenges even with very low joint resistance. [Hybrid-bond Cu pad measurements](https://www.sciencedirect.com/science/article/pii/S1359431126006472) support process monitoring. Neither establishes a blind HBM void screen. HEAT demonstrations on all three memory families are UNCONFIRMED.

## Singapore groups to approach first for physical defect review

These are facilities or research groups with relevant probes. None of these links establishes production-scale 10–20 nm defect discovery. For unknown locations, qualify automated wafer search separately from high-resolution review at known coordinates.

1. **NTU FACTS** — [electron microscopy clusters](https://www.ntu.edu.sg/facts) and [Zeiss Crossbeam Ga FIB](https://www.ntu.edu.sg/facts/facilities/equipment/detail/zeiss-crossbeam-540). First choice for a correlative workflow from localized feature to destructive cross-section and TEM.
2. **A*STAR IMRE, Advanced Nanoanalysis** — [advanced TEM at nano and atomic scales](https://www.a-star.edu.sg/imre/research-departments/advanced-characterization-and-instrumentation/advanced-nanoanalysis). Ask about interface disorder and compositional contrast in thin lamellae.
3. **NUS TEM/EDX research facility** — [internal structure and elemental analysis with stated subnanometre imaging capability](https://research.nus.edu.sg/research-facilities/project/tem-edx/). Ask for blind comparisons of known-good and suspect sites. EDX chemical resolution and foil preparation yield require separate qualification.

## People, support and practical facilities

The [HEAT roster](https://sites.google.com/view/heatlabatnus/team) is a public snapshot. All titles and interests below are as listed, with continued appointments on the cutoff date UNCONFIRMED. The [PI biography](https://sites.google.com/view/heatlabatnus/team/pi) records an NUS research assistant professorship from August 2019 and assistant professorship from August 2020 after UC San Diego.

| Listed role | Names and focus from the [team page](https://sites.google.com/view/heatlabatnus/team) |
|---|---|
| PI | Sunmi Shin, Mechanical Engineering. Nanoscale thermal transport, thermoelectric conversion and thermal regulation. |
| Research fellows | Akash Mohapatra and Sichao Li, both nanoscale heat transfer. Li also appears as a PhD alumnus. |
| PhD candidates | Yi-Ming Zhao, computational and machine-learning discovery of 2D thermoelectrics. Yue Wen, nanoscale heat transfer. |
| PhD students | An Chao, micro-thermoelectrics, also listed as research engineer with planned January 2026 PhD transition. Abdul Saalim Mohamed Ibrahim, heat transfer and energy systems. |
| MSc and research assistant | Anumalasetty Venkata Chaitanya, prediction of thermal hot spots in heterogeneous integration. This is the closest listed chip topic. |
| Visiting doctoral researchers | Zihan Wang, multifunctional thermal regulation. Jiahao Zhao, fabricated boiling structures. Zhi Ma, gradient nanowire thermoelectrics. |
| Undergraduate projects | Xu Kexin, Lu Zhengye, Poh Jun Hui, Chua Yi Ru, Shawn Yeo Yong Wei, Dylan Wong Eng Wai and Benjamin Chan Yu Bin are still marked current from 2021. Treat this section as stale. |
| Alumni | Doctoral graduates Jingxuan Wang, Sichao Li and Liang Zhang. MEng Paiting Liu and Pengpeng Zhang. MSc Zonglin Li and Prasad Harinder. Visiting alumni Hetao Guo, Linfeng Yu, Kefan Wu, Xue Han, Tian Li, Luyang Liang, Tianying Qin, Wenqi Wang and Duo Pan. Earlier undergraduate projects and dates are on the roster. |

- **Support.** The [2026 cooler acknowledgements](https://www.nature.com/articles/s44435-025-00002-1#Ack1) identify Singapore MOE AcRF Tier 1 A-8002147-00-00. The [2023 Photoacoustics paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10119802/) acknowledges Tier 1 A-0009121-10-00 and A-0009061-10-00 among several grants. Individual award ownership, budgets and current balances are UNCONFIRMED.
- **Recognition.** The [PI record](https://sites.google.com/view/heatlabatnus/team/pi) lists the 2023 Nanoscale Emerging Investigators selection, 2022 KOFST Engineer of the Year and American Ceramic Society Global Young Investigator awards, and 2021 MIT Technology Review Innovators Under 35 Asia Pacific. [Lab news](https://sites.google.com/view/heatlabatnus/news) reports Li’s 2024 MRS graduate silver and Wang’s MRS poster award.
- **Patent.** [US20190035996A1](https://patents.google.com/patent/US20190035996A1/en) names Sunmi Shin among five inventors for thermoelectric material ink and devices. Application 16/048,686 matches [her Scholar profile](https://scholar.google.com/citations?user=6UOpRIQAAAAJ&hl=en&sortby=pubdate&pagesize=100). Original assignees are Samsung Electronics and the University of California system. This predates HEAT. NUS-owned inspection patents, grant status for any related filings and licensing availability are UNCONFIRMED.
- **Facilities.** The [PI page](https://sites.google.com/view/heatlabatnus/team/pi) lists TPL 1 (EA-05-50) and NET (E6-02-04). [Published experiments](https://sites.google.com/view/heatlabatnus/publications) support suspended electrical thermometry, patterned AC measurements, Joule-heated emitters and cooler testing. [Ribbon characterization](https://pubs.rsc.org/en/content/articlepdf/2025/nr/d5nr02286j) includes SEM, TEM and height profiling. Dedicated ownership, tool models, wafer diameter, cleanroom access, SThM, TDTR, FDTR, scanning acoustic microscopy, production wafer stages and optical defect tools are UNCONFIRMED. Request the actual tool list, measurement location and operator before sending samples.

## Figure permissions and direct files

For a corporate deck, prioritize the first two rows. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits commercial reuse and adaptation with attribution, source, license link and indication of changes. Check panel-specific credit exclusions. [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) does not give blanket commercial or adapted redistribution rights. Obtain separate permission for that use. The assessment covers published licenses, not company-specific legal clearance.

| Paper and license evidence | Figure and direct file | Use |
|---|---|---|
| [Yu et al., Advanced Science, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13658892/), [CC BY 4.0](https://api.crossref.org/works/10.1002/advs.77516) | [Fig. 2 multiscale simulation workflow](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/63e9/13658892/0f0d54b449cc/ADVS-9999-e77516-g002.webp) and [Fig. 3 alumina interface benchmark](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/63e9/13658892/9c4fa01e6ffe/ADVS-9999-e77516-g003.webp) | Best match. Label as simulation. |
| [Sim et al., Advanced Science, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12561449/), [CC BY 4.0](https://api.crossref.org/works/10.1002/advs.202509170) | [Fig. 1 FET mobility mechanisms](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/3caf/12561449/e713137f078c/ADVS-12-e09170-g001.jpg) | Review schematic cites other work. Verify component credits. |
| [Ji et al., Materials, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9866837/), CC BY 4.0 | [Fig. 1](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/2687/9866837/dc5ad4699831/materials-16-00785-g001.jpg) | Specimen geometry, low MI relevance. |
| [Shin et al., Nature Communications, 2019](https://doi.org/10.1038/s41467-019-09378-5), CC BY 4.0 | [Fig. 1 polaritonic emitter concept](https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fs41467-019-09378-5/MediaObjects/41467_2019_9378_Fig1_HTML.png) | Historical, outside period and before HEAT. |
| [Wang et al., 2026](https://www.nature.com/articles/s44435-025-00002-1), CC BY-NC-ND 4.0 | [Fig. 1](https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fs44435-025-00002-1/MediaObjects/44435_2025_2_Fig1_HTML.png) | Direct PNG verified on retry. Commercial reuse UNCONFIRMED. |
| [Zhang et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10119802/), [CC BY-NC-ND 4.0](https://api.crossref.org/works/10.1016/j.pacs.2023.100489) | [Fig. 1](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/c01f/10119802/46550cc0aee9/gr1.jpg) | Commercial reuse UNCONFIRMED. |

Example credit for the first image — Linfeng Yu et al., Advanced Science (2026), [doi:10.1002/advs.77516](https://doi.org/10.1002/advs.77516), Fig. 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), unchanged. Update the last word for any edits.

**Lab images for reference only.** [Projects](https://sites.google.com/view/heatlabatnus/projects) · [direct project PNG](https://sites.google.com/sitesv-images-rt/APXyLQcIwzbXuA_5hsb99dWuuDsHcIUGKly9MP35FuAK5KIqmQbsGMXP6Yv0oE1Pdu_TYYjxh-QctG_y1wIChhVAQ8Q2iOI-3gRB5ZgSxE7N4opZeEkGCTUCLI9mwnT_0wyrFTnRuq4B44xa4ZtuoWFF3Jqgd24MC-akckKpNfyu8Vz5MAmjqXuWrpn6SW6JFRgY9FfF02wMCo2YUvyTwsE=w1280) · [News](https://sites.google.com/view/heatlabatnus/news) · [direct news JPEG](https://sites.google.com/sitesv-images-rt/APXyLQeEeDQMYPT54adHL3sqHNFqWAtsLKpWi4m-Og0XNnNoW9IpYLE1z4Do7hWYUZI9xLpiZ5QP_ly_bdBReRQsaSWhJnuSRHoTALumk0wfSoIDRn-MCw4MT-9U75-YYpZnQaEb4LNQZ4FeNfs1cTwKuU2v-JxkyI0hTF69sG-TCD3tz8ecEwFuBTwNMegLtSCeScO2p-N-DY3HipynIXCSkL8HPNvEPuycojFY2CSf=w1280). Both served image content. Google-hosted links may expire. Reuse rights UNCONFIRMED. Ask the lab for originals and permission.

## Publication register · 1 December 2022 through 22 December 2026

**38 journal records plus two invited meeting abstracts** (6 and 16), ordered by OpenAlex publication date. The opening two appeared online in November 2026 with 2027 issue dates. No December 2022 item was verified. [Webinar](https://doi.org/10.52843/cassyni.2byxd5) and [talk](https://doi.org/10.52843/cassyni.2byxd5.2) are separate outreach records. The [Scholar](https://scholar.google.com/citations?user=6UOpRIQAAAAJ&hl=en&sortby=pubdate&pagesize=100) conference heading for the 26th EPTC lacks a verified research-paper identity. Its status is UNCONFIRMED. The [lab bibliography](https://sites.google.com/view/heatlabatnus/publications) lists the cooler twice and uses some provisional titles. Counted once by DOI.

**Method and limitations.** Screened individual NUS affiliations across [main OpenAlex ID](https://openalex.org/A5022209577), [second ID](https://openalex.org/A5124761975) and [third ID](https://openalex.org/A5121840683), then compared with the lab and Scholar. Excluded unrelated records such as [Korean manufacturing research](https://doi.org/10.3390/ma18061308) and unverified health citations. DOI links support article claims, OpenAlex links expose affiliations and indexing, and Crossref links identify metadata retrieved for this register. Author order and title follow indexed records, with markup and formula spacing normalized. Years can differ online versus issue. Correspondence follows OpenAlex and the lab’s dagger notation where available. **No†** means unflagged in OpenAlex and independently UNCONFIRMED. Positive flags outside the lab list are index evidence. No guarantee of complete indexing through the cutoff.

The [NUS staff endpoint](https://cde.nus.edu.sg/me/staff/shin-sunmi/) returned a challenge. Scholar initially failed in the web reader but the public sorted page was retrievable. Some Crossref requests returned HTTP 429. Some RSC HTML and MDPI publisher requests returned HTTP 403. Used indexed extracts, PDFs, abstracts and PMC where available. Full text was not verified for every paper. **For every item without a specimen dimension or sensitivity below, both are UNCONFIRMED. Where only one is supplied, the other is UNCONFIRMED.** Dimensions are the smallest verified relevant examples in the material inspected, not guaranteed absolute minima. Model inputs, film thickness, power output, temperature range and conductivity are not spatial sensitivity.

1. **[Multifunctional edge functionalised graphene–LCE composite for thermal management](https://doi.org/10.1016/j.carbon.2026.122342)**  
    Carbon · online 2026, issue 2027 · [10.1016/j.carbon.2026.122342](https://doi.org/10.1016/j.carbon.2026.122342) · [Crossref](https://api.crossref.org/works/10.1016/j.carbon.2026.122342) · [OpenAlex](https://openalex.org/W7236782170) · Shin corresponding **Yes**  
    Akash Mohapatra, Hetao Guo, Gavin K.W. Koon, A.H. Castro Neto, Sunmi Shin  
    [Composite thermal tests](https://eurekamag.com/research/112/856/112856640.php) give in-plane conductivity around 3.55 W m⁻¹ K⁻¹ and anisotropy up to about 11.

2. **[Thermogalvanic cells driven by thermo-osmosis-assisted trans-phase cycling](https://doi.org/10.1016/j.nanoen.2026.112626)**  
    Nano Energy · online 2026, issue 2027 · [10.1016/j.nanoen.2026.112626](https://doi.org/10.1016/j.nanoen.2026.112626) · [Crossref](https://api.crossref.org/works/10.1016/j.nanoen.2026.112626) · [OpenAlex](https://openalex.org/W7234186962) · Shin corresponding **No†**  
    Yijie Liu, Zichun Zhu, Chao An, Binting Huang, Siqi Liu, Cheng Xu, Yedong Ma, Feng Cao, Sunmi Shin, Chaobin He  
    [Thermocell testing](https://scixplorer.org/abs/2027NEne..16212626L/abstract) shows trans-phase transport sustains concentration differences and yields −8.8 mV K⁻¹ for a reported redox pair. Online 2026, issue 2027.

3. **[Ultrahigh Interfacial Thermal Conductance across GaN/BAs Interfaces via Atomic‐Level Engineering](https://doi.org/10.1002/advs.77516)**  
    Advanced Science · 2026 · [10.1002/advs.77516](https://doi.org/10.1002/advs.77516) · [OpenAlex](https://openalex.org/W7221633224) · Shin corresponding **Yes**  
    Linfeng Yu, Hongkai Zhang, Haofeng Qin, Yi Zhang, Jinyuan Xu, Yiming Zhao, Dongliang Ding, Jianbin Xu, Sunmi Shin, Zhuhua Zhang, Guangzhao Qin  
    [Atomistic and finite-element simulations](https://pmc.ncbi.nlm.nih.gov/articles/PMC13658892/) predict roughly 2,000 MW m⁻² K⁻¹ at the engineered interface. Reference model includes ~2 nm Al₂O₃.

4. **[Enhanced Thermoelectric Performance of GeTe‐Sb₂Te₃ Pseudo‐Binary Phase Change Material Through Stoichiometry Optimization](https://doi.org/10.1002/aelm.70609)**  
    Advanced Electronic Materials · 2026 · [10.1002/aelm.70609](https://doi.org/10.1002/aelm.70609) · [Crossref](https://api.crossref.org/works/10.1002/aelm.70609) · [OpenAlex](https://openalex.org/W7221640774) · Shin corresponding **Yes**  
    Nur Qalishah Adanan, Sichao Li, Syed Zulfiqar Hussain Shah, Durga Venkata Maheswar Repaka, Joel K. W. Yang, Iris Nandhakumar, Kedar Hippalgaonkar, Sunmi Shin, Robert E. Simpson, Pawan Kumar  
    Co-sputtering and thermoelectric mapping identify composition-dependent performance in Ge–Sb–Te films in a single run.

5. **[MXene-Enabled Flash Sintering Toward Scalable Flexible Thermoelectric Development](https://doi.org/10.1021/acsaelm.6c01358)**  
    ACS Applied Electronic Materials · 2026 · [10.1021/acsaelm.6c01358](https://doi.org/10.1021/acsaelm.6c01358) · [Crossref](https://api.crossref.org/works/10.1021/acsaelm.6c01358) · [OpenAlex](https://openalex.org/W7214741881) · Shin corresponding **No†**  
    Srushti Kulkarni, Jacob Lombardo, Rohan Ambade, Swapnil Ambade, Arnab Pal, Zong-Hong Lin, Shenqiang Ren, Sichao Li, An Chao, Sunmi Shin, Deepa Madan  
    Flash sintering and electrical load tests yield 171.7 µW at ΔT = 30 K. Thick films >200 µm, a lower bound.

6. **[( Invited ) Scalable Thermoelectric Device Using 2D Mxene and Its Application As Power Supply](https://doi.org/10.1149/ma2026-01341539mtgabs)**  
    ECS Meeting Abstracts · 2026 · [10.1149/ma2026-01341539mtgabs](https://doi.org/10.1149/ma2026-01341539mtgabs) · [Crossref](https://api.crossref.org/works/10.1149/ma2026-01341539mtgabs) · [OpenAlex](https://openalex.org/W7168500636) · Shin corresponding **No†**  
    Deepa Madan, Jiyuan Huang, Srushti Kulkarni, Priyanshu Banerjee, Swapnil B. Ambade, Rohan B. Ambade, Jacob Lombardo, Zeev Rosenzweig, Howard Fairbrother, Sunmi Shin, Sichao Li  
    Invited meeting abstract reports binder, pressure and film optimization for scalable flexible thermoelectric power generation.

7. **[Flexible SiO2/Co@CNT composite fiber membrane via in-situ growth: monolithic construction for efficient thermal insulation and EMI shielding](https://doi.org/10.1016/j.cej.2026.176903)**  
    Chemical Engineering Journal · 2026 · [10.1016/j.cej.2026.176903](https://doi.org/10.1016/j.cej.2026.176903) · [Crossref](https://api.crossref.org/works/10.1016/j.cej.2026.176903) · [OpenAlex](https://openalex.org/W7160044499) · Shin corresponding **No†**  
    Junting Lei, Shuaimin Zheng, Songqi Liu, Duo Pan, Sunmi Shin, Chuntai Liu, Xun Cao, Changyu Shen  
    [Insulation and shielding tests](https://www.sciencedirect.com/science/article/pii/S1385894726043640) give 0.05176 W m⁻¹ K⁻¹ and mean shielding of 52.86 dB for one membrane.

8. **[Enhanced Far-Field Emission Via Dual Reststrahlen Bands in h-BN/SiO₂ Bilayer](https://doi.org/10.1021/acs.nanolett.6c00126)**  
    Nano Letters · 2026 · [10.1021/acs.nanolett.6c00126](https://doi.org/10.1021/acs.nanolett.6c00126) · [Crossref](https://api.crossref.org/works/10.1021/acs.nanolett.6c00126) · [OpenAlex](https://openalex.org/W7150942665) · Shin corresponding **Yes**  
    Yue Wen, Sichao Li, Wonjae Jeong, Akash Mohapatra, Jingxuan Wang, Kostya S. Novoselov, Renkun Chen, Sunmi Shin  
    Thermal bridge measurements and mode modeling show 3.4× emissivity enhancement and a peak of 0.6 for h-BN on silica.

9. **[High performance wearable thermoelectric coolers with 3D structural thermoelectric pillars](https://doi.org/10.1038/s44435-025-00002-1)**  
    npj Thermal Science and Engineering · 2026 · [10.1038/s44435-025-00002-1](https://doi.org/10.1038/s44435-025-00002-1) · [Crossref](https://api.crossref.org/works/10.1038/s44435-025-00002-1) · [OpenAlex](https://openalex.org/W7127081183) · Shin corresponding **Yes**  
    Jingxuan Wang, Hongkun Li, Sunmi Shin  
    Thermoelectric cooling tests with air removed show roughly 30 °C cooling using folded heat paths in compact pillars.

10. **[Towards low-carbon construction: Nature-inspired internal patterns for thermal insulation in lightweight concrete component cast using 3D-printed formwork](https://doi.org/10.1016/j.enbuild.2026.116944)**  
    Energy and Buildings · 2026 · [10.1016/j.enbuild.2026.116944](https://doi.org/10.1016/j.enbuild.2026.116944) · [Crossref](https://api.crossref.org/works/10.1016/j.enbuild.2026.116944) · [OpenAlex](https://openalex.org/W7118086251) · Shin corresponding **Yes**  
    Hanmo Wang, Yujia Wan, Shawn Owyong, En Tian Connie Lim, Abhimanyu Goel, Anqi Shi, Zhuyin Lu, Tam H Nguyen, Harn Wei Kua, Sunmi Shin, Alexander Lin  
    Simulations and block testing show irregular geometry reduces conductivity by up to 52.9% against solid blocks.

11. **[Nonequilibrium analysis in metal transducer-assisted acoustic deformation potential characterization of semiconductors](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128220)**  
    International Journal of Heat and Mass Transfer · 2026 · [10.1016/j.ijheatmasstransfer.2025.128220](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128220) · [Crossref](https://api.crossref.org/works/10.1016/j.ijheatmasstransfer.2025.128220) · [OpenAlex](https://openalex.org/W7115718705) · Shin corresponding **No**  
    Yuhang Cai, Liang Zhang, Shengyun Feng, Wenshuai Feng, Rui-Tao Wen, Sunmi Shin, Liang Guo  
    Transducer-assisted coherent acoustic analysis yields GaAs deformation potentials within 9% for Ti versus Cu. This is inter-method agreement.

12. **[An n‐type Polymer with High‐Performance Thermoelectric Properties by Solvent‐Mediated Oxidation](https://doi.org/10.1002/aenm.202502996)**  
    Advanced Energy Materials · 2025 · [10.1002/aenm.202502996](https://doi.org/10.1002/aenm.202502996) · [OpenAlex](https://openalex.org/W4415059895) · Shin corresponding **No†**  
    Zhijun Chen, Yue Wen, Yuzhi Hu, Chunlin Wu, Cheng Xu, Tongwei Zhang, Qingyang Ni, Sunmi Shin, Kuan Sun, Jianyong Ouyang  
    FeCl₃ treatment and thermoelectric measurements show solvent choice controls PBFDO dedoping and the trade-off between thermopower and conductivity.

13. **[Thermal conductivity of individual single-crystalline F16CuPc nanoribbons](https://doi.org/10.1039/d5nr02286j)**  
    Nanoscale · 2025 · [10.1039/d5nr02286j](https://doi.org/10.1039/d5nr02286j) · [OpenAlex](https://openalex.org/W4413265602) · Shin corresponding **Yes**  
    Yue Wen, Jeongho Cho, Linfeng Yu, Yi-Ming Zhao, Jingxuan Wang, Lei Shen, Guangzhao Qin, Seok Min Yoon, Jongwoo Lim, Sunmi Shin  
    [Suspended bridge measurements](https://pubmed.ncbi.nlm.nih.gov/40891800/) on individual ribbons (grown widths 1–10 µm, [paper](https://pubs.rsc.org/en/content/articlepdf/2025/nr/d5nr02286j)) give nearly 0.3 W m⁻¹ K⁻¹ at room temperature, supported by molecular dynamics.

14. **[Strategic Mobility Engineering in 2D Semiconductor‐based FETs for Enhanced Electronic Devices](https://doi.org/10.1002/advs.202509170)**  
    Advanced Science · 2025 · [10.1002/advs.202509170](https://doi.org/10.1002/advs.202509170) · [Crossref](https://api.crossref.org/works/10.1002/advs.202509170) · [OpenAlex](https://openalex.org/W4414277999) · Shin corresponding **No**  
    Sheila Sim, Sichao Li, Weifan Cai, Baiyu Yu, Xin Ju, Jing Cao, Zhaogang Dong, Xinmao Yin, Sunmi Shin, Yue Luo, Dongzhi Chi, Ady Suwardi, Hong Kuan Ng, Jing Wu  
    Review of 2D FET mobility identifies channel and contact engineering as complementary levers. [Examples down to 0.9 nm](https://pmc.ncbi.nlm.nih.gov/articles/PMC12561449/) are cited literature.

15. **[Dual-channel phonon transport in two-dimensional materials with low thermal conductivity](https://doi.org/10.1103/42b8-kpld)**  
    Physical Review B · 2025 · [10.1103/42b8-kpld](https://doi.org/10.1103/42b8-kpld) · [Crossref](https://api.crossref.org/works/10.1103/42b8-kpld) · [OpenAlex](https://openalex.org/W4414041827) · Shin corresponding **Yes**  
    Yi-Ming Zhao, Xiwen Zhang, Chun Zhang, Sunmi Shin, Lei Shen  
    Dual-channel calculations find wave-like transport can account for 58% of thermal conductivity at 800 K. Model only.

16. **[(Invited) scalable and Environmentally Friendly Flexible Mxene-Tetrahedrites Thermoelectrics for Next Generation Wearable Devices](https://doi.org/10.1149/ma2025-01371768mtgabs)**  
    ECS Meeting Abstracts · 2025 · [10.1149/ma2025-01371768mtgabs](https://doi.org/10.1149/ma2025-01371768mtgabs) · [Crossref](https://api.crossref.org/works/10.1149/ma2025-01371768mtgabs) · [OpenAlex](https://openalex.org/W4412511907) · Shin corresponding **No†**  
    Deepa Madan, Priyanshu Banerjee, Jiyuan Huang, Jacob Lombardo, Srushti Kulkarni, Swapnil B. Ambade, Rohan B. Ambade, Shreyasi Sengupta, Zeev Rosenzweig, Howard Fairbrother, Sichao Li, Sunmi Shin  
    Invited meeting abstract describes printable tetrahedrite composite films and a flexible thermoelectric generator.

17. **[Quasi-Ballistic Heat Conduction of Long-Range Surface Phonon Polaritons Coupled to Thermal Reservoirs](https://doi.org/10.1021/acsnano.5c04594)**  
    ACS Nano · 2025 · [10.1021/acsnano.5c04594](https://doi.org/10.1021/acsnano.5c04594) · [Crossref](https://api.crossref.org/works/10.1021/acsnano.5c04594) · [OpenAlex](https://openalex.org/W4410874752) · Shin corresponding **Yes**  
    Sichao Li, Rosmin Elsa Mohan, Jingxuan Wang, Hong-Son Chu, Sunmi Shin  
    Length-dependent thermal transport in 1D silica channels gives a polariton contribution of 1.5 W m⁻¹ K⁻¹ independent of channel length in the reported regime.

18. **[Recent advances in polymer-based composites for thermal management and electromagnetic wave absorption](https://doi.org/10.1007/s42114-025-01243-y)**  
    Advanced Composites and Hybrid Materials · 2025 · [10.1007/s42114-025-01243-y](https://doi.org/10.1007/s42114-025-01243-y) · [Crossref](https://api.crossref.org/works/10.1007/s42114-025-01243-y) · [OpenAlex](https://openalex.org/W4408566614) · Shin corresponding **Yes**  
    Zhaoyang Li, Xi Chen, Di Liu, Yanli Zhou, Duo Pan, Sunmi Shin  
    Review of polymer composites links heat removal and electromagnetic absorption to filler and network design. Review, no original detection limit.

19. **[A Solid Polymer Film with Giant Thermoelectric Properties by Polar Level Splitting with an Organic Donor](https://doi.org/10.1002/adfm.202424378)**  
    Advanced Functional Materials · 2025 · [10.1002/adfm.202424378](https://doi.org/10.1002/adfm.202424378) · [OpenAlex](https://openalex.org/W4408537805) · Shin corresponding **Yes**  
    Zhijun Chen, Yue Wen, Yichen Xu, Dingneng Li, Qiujian Le, Sunmi Shin, Jianyong Ouyang  
    Donor-modified PEDOT film transport measurements yield a reported ZT of 0.80 ± 0.04.

20. **[Core-shell structured BN/SiO2 nanofiber membrane featuring with dual-effect thermal management and flame retardancy for extreme space thermal protection](https://doi.org/10.1016/j.scib.2025.01.005)**  
    Science Bulletin · 2025 · [10.1016/j.scib.2025.01.005](https://doi.org/10.1016/j.scib.2025.01.005) · [Crossref](https://api.crossref.org/works/10.1016/j.scib.2025.01.005) · [OpenAlex](https://openalex.org/W4406097350) · Shin corresponding **No**  
    Duo Pan, Ziyuan Han, Junting Lei, Yutao Niu, Hu Liu, Sunmi Shin, Chuntai Liu, Zhanhu Guo  
    Membrane fabrication and thermal/fire testing combine insulation and flame protection in a BN/silica core–shell architecture.

21. **[Scalable and environmentally friendly MXene-tetrahedrites for next-generation flexible thermoelectrics](https://doi.org/10.1039/d4ta05056h)**  
    Journal of Materials Chemistry A · 2025 · [10.1039/d4ta05056h](https://doi.org/10.1039/d4ta05056h) · [OpenAlex](https://openalex.org/W4404871442) · Shin corresponding **No**  
    Priyanshu Banerjee, Jiyuan Huang, Jacob Lombardo, Swapnil B. Ambade, Rohan B. Ambade, Tae Hee Han, Srushti Kulkarni, Shreyasi Sengupta, Zeev Rosenzweig, Howard Fairbrother, Sichao Li, Sunmi Shin, Deepa Madan  
    [Printed device testing](https://pubs.rsc.org/en/content/articlelanding/2025/ta/d4ta05056h) yields 5.3 µW from five legs at ΔT = 25 K.

22. **[A Polymer Film with Very High Seebeck Coefficient and Overall Thermoelectric Properties by Secondary Doping, Dedoping Engineering and Ionic Energy Filtering](https://doi.org/10.1002/adfm.202411815)**  
    Advanced Functional Materials · online 2024, issue [2025](https://api.crossref.org/works/10.1002/adfm.202411815) · [10.1002/adfm.202411815](https://doi.org/10.1002/adfm.202411815) · [OpenAlex](https://openalex.org/W4403776373) · Shin corresponding **No**  
    Minzhi Du, Yue Wen, Zhijun Chen, Yichen Xu, Jie Qin, Hanlin Cheng, Yong Du, Kun Zhang, Sunmi Shin, Jianyong Ouyang  
    Film doping and thermoelectric transport measurements yield a reported zT of 1.05.

23. **[Investigating on thermal insulation in concrete partition wall with insulation-material-infilled Voronoi sections: Feature impact analysis and efficient assessment approach](https://doi.org/10.1016/j.jobe.2024.110437)**  
    Journal of Building Engineering · 2024 · [10.1016/j.jobe.2024.110437](https://doi.org/10.1016/j.jobe.2024.110437) · [OpenAlex](https://openalex.org/W4401503664) · Shin corresponding **No**  
    Hanmo Wang, Shawn Owyong, Anqi Shi, Sunmi Shin, Tam H. Nguyen, Alexander Lin  
    Geometry-based feature screening and graph neural networks narrow the concrete insulation design search and accelerate prediction.

24. **[High Thermal Conductive Liquid Crystal Elastomer Nanofibers](https://doi.org/10.1021/acs.nanolett.4c02752)**  
    Nano Letters · 2024 · [10.1021/acs.nanolett.4c02752](https://doi.org/10.1021/acs.nanolett.4c02752) · [Crossref](https://api.crossref.org/works/10.1021/acs.nanolett.4c02752) · [OpenAlex](https://openalex.org/W4401335868) · Shin corresponding **Yes**  
    Jingxuan Wang, Yue Wen, Duo Pan, Shulang Lin, Amutha Chinnappan, Qiguang He, Chuntai Liu, Zhiwei Huang, Shengqiang Cai, Seeram Ramakrishna, Sunmi Shin  
    Fiber alignment, crosslinking and thermal measurements give 1.44 ± 0.32 W m⁻¹ K⁻¹ at room temperature. Sub-100 nm diameter.

25. **[Long Propagating Polaritonic Heat Transfer: Shaping Radiation to Conduction](https://doi.org/10.1021/acsnano.4c04604)**  
    ACS Nano · 2024 · [10.1021/acsnano.4c04604](https://doi.org/10.1021/acsnano.4c04604) · [OpenAlex](https://openalex.org/W4398778634) · Shin corresponding **Yes**  
    Sichao Li, Jingxuan Wang, Yue Wen, Sunmi Shin  
    Perspective examines how propagating surface modes can transport heat along structures and how geometry tunes the contribution. No original inspection limit.

26. **[Enhancing cold energy harvest with daytime passive radiative cooling and phase change materials integration: A numerical exploration](https://doi.org/10.1016/j.applthermaleng.2024.123449)**  
    Applied Thermal Engineering · 2024 · [10.1016/j.applthermaleng.2024.123449](https://doi.org/10.1016/j.applthermaleng.2024.123449) · [Crossref](https://api.crossref.org/works/10.1016/j.applthermaleng.2024.123449) · [OpenAlex](https://openalex.org/W4397289346) · Shin corresponding **Yes**  
    Wen-Qi Wang, Sichao Li, Xiao-Dong Guo, Ya-Ling He, Sunmi Shin  
    [Numerical heat-transfer study](https://www.sciencedirect.com/science/article/pii/S1359431124011177) predicts aluminum fins keep phase-change material temperature differences below 1 °C. No detector.

27. **[Thermal Interface Hydrogel Composites Mechanically Compliant with Curvy Skins and Rigid Electronic Modules](https://doi.org/10.1002/adfm.202402144)**  
    Advanced Functional Materials · 2024 · [10.1002/adfm.202402144](https://doi.org/10.1002/adfm.202402144) · [Crossref](https://api.crossref.org/works/10.1002/adfm.202402144) · [OpenAlex](https://openalex.org/W4392810903) · Shin corresponding **Yes**  
    Donghwan Ji, Paiting Liu, Pilseon Im, Sunmi Shin, Jaeyun Kim  
    Skin-contact cooling tests demonstrate compliant thermal coupling between skin and a Peltier device.

28. **[Effects of loosely bound electrons and electron–phonon interaction on the thermoelectric properties of electrenes](https://doi.org/10.1039/d4tc01927j)**  
    Journal of Materials Chemistry C · 2024 · [10.1039/d4tc01927j](https://doi.org/10.1039/d4tc01927j) · [OpenAlex](https://openalex.org/W4401377740) · Shin corresponding **Yes**  
    Yi-Ming Zhao, Zishen Wang, Jun Zhou, Chun Zhang, Sunmi Shin, Lei Shen  
    Electronic and phonon calculations associate high interstitial carrier mobility with improved thermoelectric performance in 2D HfI₂.

29. **[Enhanced far-field coherent thermal emission using mid-infrared bilayer metasurfaces](https://doi.org/10.1039/d3nr02079g)**  
    Nanoscale · 2023 · [10.1039/d3nr02079g](https://doi.org/10.1039/d3nr02079g) · [OpenAlex](https://openalex.org/W4384346260) · Shin corresponding **Yes**  
    Sichao Li, Robert E. Simpson, Sunmi Shin  
    Joule-heated Ge₂Sb₂Te₅/SiO₂ nanoribbon calorimetry separates conducted and radiated heat and shows enhanced emission over a 100–400 K experimental range. [Methods and modeling](https://pubs.rsc.org/en/content/articlepdf/2023/nr/d3nr02079g) use 30 nm GST on 100 nm oxide, 4/76 nm Ti/Pt and a simulated GST sweep down to 5 nm.

30. **[Anomalous Nernst Effect Induced Terahertz Emission in a Single Ferromagnetic Film](https://doi.org/10.1021/acs.nanolett.3c02320)**  
    Nano Letters · 2023 · [10.1021/acs.nanolett.3c02320](https://doi.org/10.1021/acs.nanolett.3c02320) · [Crossref](https://api.crossref.org/works/10.1021/acs.nanolett.3c02320) · [OpenAlex](https://openalex.org/W4386209696) · Shin corresponding **No**  
    Zheng Feng, Wei Tan, Zuanming Jin, Yi-Jia Chen, Zhangfeng Zhong, Liang Zhang, Song Sun, Jin Tang, Yexing Jiang, Po-Hsun Wu, Jun Cheng, Bingfeng Miao, Haifeng Ding, Dacheng Wang, Yiming Zhu, Liang Guo, Sunmi Shin, Guo-Hong Ma, Dazhi Hou, Ssu-Yen Huang  
    Thickness-dependent ultrafast THz emission experiments distinguish competing contributions to radiation from a single ferromagnet.

31. **[Coherent acoustic phonon dynamics facilitating acoustic deformation potential characterization of Mg₃Sb₂](https://doi.org/10.1103/physrevb.108.064310)**  
    Physical Review B · 2023 · [10.1103/physrevb.108.064310](https://doi.org/10.1103/physrevb.108.064310) · [Crossref](https://api.crossref.org/works/10.1103/physrevb.108.064310) · [OpenAlex](https://openalex.org/W4386032898) · Shin corresponding **No**  
    Pengbo Ding, Yifan Zhu, Zhijia Han, Long Li, Liang Zhang, Yuhang Cai, David J. Singh, Lenan Zhang, Wenqing Zhang, Sunmi Shin, Jiong Yang, Weishu Liu, Liang Guo  
    Ultrafast coherent acoustic phonon spectroscopy on Mg₃Sb₂ quantifies acoustic deformation potential with reduced dependence on uncertain carrier diffusion.

32. **[Bayesian-based optimization of concrete infill pattern for enhancing thermal insulation performance](https://doi.org/10.1016/j.dibe.2023.100210)**  
    Developments in the Built Environment · 2023 · [10.1016/j.dibe.2023.100210](https://doi.org/10.1016/j.dibe.2023.100210) · [OpenAlex](https://openalex.org/W4385813278) · Shin corresponding **No**  
    Hanmo Wang, Sunmi Shin, Alexander Lin  
    Bayesian search-space reduction improves genetic optimization of insulating infill at a tested mutation rate of 0.1.

33. **[Long-range polaritonic heat conduction in asymmetric surrounding media](https://doi.org/10.1063/5.0154616)**  
    Journal of Applied Physics · 2023 · [10.1063/5.0154616](https://doi.org/10.1063/5.0154616) · [Crossref](https://api.crossref.org/works/10.1063/5.0154616) · [OpenAlex](https://openalex.org/W4385445317) · Shin corresponding **Yes**  
    Sichao Li, Sunmi Shin  
    Dispersion and transport modeling predicts up to 248 W m⁻¹ K⁻¹ in an asymmetric environment. 50 nm simulated SiO₂.

34. **[Violet phosphorus with high-index and low-loss: A promising candidate for nanophotonics applications](https://doi.org/10.1063/5.0152407)**  
    Applied Physics Letters · 2023 · [10.1063/5.0152407](https://doi.org/10.1063/5.0152407) · [Crossref](https://api.crossref.org/works/10.1063/5.0152407) · [OpenAlex](https://openalex.org/W4384070013) · Shin corresponding **Yes**  
    Yuhang Cai, Liang Zhang, Yi He, Wenjing She, Wenfeng Cai, Yanhao Wang, Yichen Gan, Yanjun Liu, Chun Cheng, Jinying Zhang, Sunmi Shin, Liang Guo  
    Polarization-resolved pump–probe spectroscopy and optical modeling identify a low-loss high-index window at 560–1000 nm. Wavelength only.

35. **[A dual-domain 3ω method for measuring the in-plane thermal conductivity of high-conductive thin films](https://doi.org/10.1063/5.0154177)**  
    Applied Physics Letters · 2023 · [10.1063/5.0154177](https://doi.org/10.1063/5.0154177) · [Crossref](https://api.crossref.org/works/10.1063/5.0154177) · [OpenAlex](https://openalex.org/W4381379982) · Shin corresponding **Yes**  
    Paiting Liu, Yue Wen, Chun Fei Siah, Mei Er Pam, Baochang Xu, Aaron Voon-Yew Thean, Yeow Kheng Lim, Sunmi Shin  
    Lateral heater/sensor electrodes and dual-domain 3ω fitting give 346 W m⁻¹ K⁻¹ in 300 nm Cu (5/50 nm Ti/Al electrodes), checked against Wiedemann–Franz.

36. **[Cryopreservation in the Era of Cell Therapy: Revisiting Fundamental Concepts to Enable Future Technologies](https://doi.org/10.1002/adfm.202303373)**  
    Advanced Functional Materials · 2023 · [10.1002/adfm.202303373](https://doi.org/10.1002/adfm.202303373) · [OpenAlex](https://openalex.org/W4379209246) · Shin corresponding **No**  
    Bingyu Bai, Chencheng Xue, Yue Wen, Jet Lim, Zhicheng Le, Yufeng Shou, Sunmi Shin, Andy Tay  
    Review connects freeze–thaw mechanisms with cell preservation technology. No original imaging limit.

37. **[Tuning terahertz emission generated by anomalous Nernst effect in ferromagnetic metal](https://doi.org/10.1063/5.0139197)**  
    Applied Physics Reviews · 2023 · [10.1063/5.0139197](https://doi.org/10.1063/5.0139197) · [Crossref](https://api.crossref.org/works/10.1063/5.0139197) · [OpenAlex](https://openalex.org/W4380323998) · Shin corresponding **No**  
    Hui Zhang, Zheng Feng, Guansong Li, Liang Zhang, Xiaobing Chen, He Bai, Song Sun, Jin Tang, Jine Zhang, Furong Han, Huaiwen Yang, Wei Tan, Yuansha Chen, Fengxia Hu, Jianwang Cai, Liang Guo, Sunmi Shin, Weisheng Zhao, Baogen Shen, Jirong Sun  
    Ultrafast THz emission measurements link tunability to the anomalous Nernst effect.

38. **[Metal transducer-assisted acoustic deformation potential characterization via coherent acoustic phonon dynamics](https://doi.org/10.1016/j.pacs.2023.100489)**  
    Photoacoustics · 2023 · [10.1016/j.pacs.2023.100489](https://doi.org/10.1016/j.pacs.2023.100489) · [Crossref](https://api.crossref.org/works/10.1016/j.pacs.2023.100489) · [OpenAlex](https://openalex.org/W4362696242) · Shin corresponding **Yes**  
    Liang Zhang, Yuhang Cai, Long Li, Wenshuai Feng, Rui-Tao Wen, Sunmi Shin, Liang Guo  
    [Pump–probe comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC10119802/) with and without 30 nm Ti on GaAs recovers literature-consistent deformation potential near the gap.

39. **[Specimen Geometry Effect on Experimental Tensile Mechanical Properties of Tough Hydrogels](https://doi.org/10.3390/ma16020785)**  
    Materials · 2023 · [10.3390/ma16020785](https://doi.org/10.3390/ma16020785) · [Crossref](https://api.crossref.org/works/10.3390/ma16020785) · [OpenAlex](https://openalex.org/W4315853660) · Shin corresponding **No**  
    Donghwan Ji, Pilseon Im, Sunmi Shin, Jaeyun Kim  
    [Tensile testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC9866837/) shows specimen shape changes apparent stress–strain behavior. 3 mm mold thickness.

40. **[Thermal conductivity of sliding bilayer h-BN and its manipulation with strain and layer confinement](https://doi.org/10.1039/d3tc01531a)**  
    Journal of Materials Chemistry C · 2023 · [10.1039/d3tc01531a](https://doi.org/10.1039/d3tc01531a) · [Crossref](https://api.crossref.org/works/10.1039/d3tc01531a) · [OpenAlex](https://openalex.org/W4384521527) · Shin corresponding **Yes**  
    Yi-Ming Zhao, Chun Zhang, Sunmi Shin, Lei Shen  
    Bilayer lattice calculations link lower conductivity to stacking and phonon softening, with further reduction under strain. Two layers.

END OF FINDINGS
