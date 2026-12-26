# Cowardin Water Regime Assignment Rules

National Wetlands Inventory (NWI) mapping across Alaska spans multiple regional conventions when applying water regime Cowardin definitions. Systematic inconsistencies occur across project boundaries, most notably the conflation of mineral-soil seasonal flooding (`A`, `C`) with organic-soil peatland saturation/flooding (`B`, `D`, `E`), assignment of deep peatlands to seasonally saturated (`B`) regimes, polygon-level inclusions of mesic uplands, and differing interpretations of non-wetland.

To improve consistency of water regime assignment and interpretation in Alaska, several assignment rules can be built on top of the Cowardin classification.

## Core Principles

1. **Substrate controls saturation persistence:** Mineral soils and shallow organic soils (<= 20 cm) respond rapidly to seasonal snowmelt, floodplain inundation, and late-summer evapotranspiration (`A`, `C`, `B`). Deep peat soils (>= 40 cm organic thickness) retain water through high capillary storage and low hydraulic conductivity, keeping the rooting zone saturated throughout the growing season (`D`, `E`). Deep peatlands in Alaska should not be assigned to Seasonally Saturated (`B`) because only the uppermost surface layer dries late in the growing season, if at all. Semi-permanently flooded (`F`) is dependent on surface water presence and can occur in both mineral and organic soils.
2. **Surface water gradients separate saturated from flooded regimes:** Increasing peak growing-season surface water reflects the transition from subsurface saturation (`< 5%`), to mosaic hummock–hollow ponding indicative of seasonal flooding (`5–49%`), to dominant standing water indicative of semi-permanent flooding (`50–99%`), to persistent open water (`100%`).
3. **Zonal separation of tidal systems:** Tidal regimes (`L`–`V`) are restricted to a tidal zone that marks the typical highest extent of tidal inundation (omitting extreme storm surge anomalies), corresponding to marine, estuarine, and freshwater-tidal regimes. Tidal vs freshwater tidal can be generalized on the basis of height above high tide using a moving average of the high tide elevation.
4. **Related standards:** Some water regimes benefit from interpretation of ecological indicators related to vegetation. Needleleaf trees (e.g., *Picea mariana* or *Pinus contorta* ssp. *contorta*) or tussock cottongrass (*Eriophorum vaginatum*) on shallow peat soils indicate `B` seasonally saturated substrate, corresponding to some plant communities considered mesic in the rooting zone according to the U.S. National Vegetation Classification.
5. **Soil relationships:** Peat soils are primary indicators of typical water regime across multiple years because they have formed in relation to regular multi-year patterns. Peat soils encompass histosols, histels, and histic epipedons of at least 20 cm depth (to accommodate near surface permafrost, especially in the Arctic). Shallow peat is >= 20 cm while deep peat is >= 40 cm.
6. **Peak growing season:** Surface water status at peak growing season (July 15 - August 15) is indicative of growing season flooding patterns because it excludes temporary flooding and non-flooded regimes.



## Assignment Rules & Ecological Rationale

The assignment rules add to the criteria outlined in the Cowardin classification to increase consistency of water regimes mapped in Alaska. Ecological rationale describe the typical conditions under which each water regime occurs.

| Water Regime                               | Ecological Rationale                                         |
| ------------------------------------------ | ------------------------------------------------------------ |
| **`A` Freshwater Temporarily Flooded**     | Occurs on mineral-soil active floodplains where spring melt and breakup and storm-driven overbank flows occur without prolonged standing water or peat accumulation. In boreal and Arctic  Alaska, overwinter flooding occurs as ice buildup across the active floodplain, which creates temporary melt flooding that overlaps the beginning of the growing season. The mineral substrate drains and dries quickly after the removal of a water source (e.g., ice). The short period of inundation means that the flooding is typically not measurable from a remote sensing perspective. |
| **`C` Freshwater Seasonally Flooded**      | Occurs on mineral-soil wetlands, active floodplains, and shallow organic layers (< 20 cm) that exhibit seasonal surface flooding during the growing season that exceeds two weeks. Other parts of mineral-soil wetlands drain into these areas, but the soil dries quickly after the removal of a water source (e.g., ice). The > two week period of inundation means that the flooding is measurable from a remote sensing perspective. |
| **`B` Freshwater Seasonally Saturated**    | Occurs on shallow peat soils where the water table drops below the depth of the peat during the late growing season. Needleleaf trees and tussock cottongrass are strong ecological indicators, except when some some surface water is present in hummock pools or polygonal troughs or in deep peatlands. No surface water is present at mid-growing season. |
| **`D` Freshwater Continuously Saturated**  | Occurs in deep peat soils, where the peat surface may dry in late growing season but the deeper sections of the peat retain saturation throughout the year. Also occurs in shallow peat soils that show small amounts (`1-5%`) of surface water at peak growing season. These substrates typically do not dry throughout the column and the rooting zone often remains saturated in typical years because of high capillary storage and low hydraulic conductivity. |
| **`5` (`E`) Seasonally Flooded/Saturated** | Occurs in shallow and deep peat soils that typically have surface water (`5-50%`) present at peak growing season, though surface water may disappear by the end of the growing season. |
| **`6` (`F`) Semipermanently Flooded**      | Semi-permanently flooded                                     |
| **`8` (`H`) Permanently Flooded**          | Requires complete open-water cover (`surwater == 100%`) confirmed by NWI `H`, with an Arctic exception (`bioclim == 1`) allowing modern 100% open-water pixels to be labeled `H` even where older 2002 Arctic NWI missed thermokarst lakes or shoreline shifts. |

### Coastal & Freshwater-Tidal Regimes (`tidal == 1`)

| Target Regime                                | Rule Criteria                                                | Ecological Rationale                                         |
| -------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **`11` (`L`) Subtidal**                      | (`NWI == L` [incl. merged `M`, `V`] OR `bioclim == 1`); `surwater == 100`; `dwwater == 100` | Enforces continuous open water in both AKVEG (`surwater == 100`) and Dynamic World (`dwwater == 100`) to isolate permanently submerged estuarine/subtidal waters and exclude intertidal flats. |
| **`13` (`N`) Regularly Flooded (Tidal)**     | `NWI == N`; (`5 <= dwwater < 100`) OR (`70 <= surwater < 100`) | Verifies frequent tidal inundation on tidal flats and low salt marshes via recurring Dynamic World water presence or high surface water cover while excluding permanently submerged (`100%`) subtidal pixels. |
| **`14` (`P`) Irregularly Flooded (Tidal)**   | `NWI == P`; `dwwater < 5`                                    | Constrains high salt marshes and supratidal meadows—inundated primarily during spring tides and storm surges—to areas with minimal persistent growing-season open water (`dwwater < 5%`). |
| **`16` (`R`) Seasonally Flooded-Tidal**      | `NWI == R` (incl. merged `S`); `0 < surwater < 50`           | Retains freshwater-tidal wetlands with seasonal/tidal partial surface inundation below the semipermanently flooded threshold. |
| **`18` (`T`) Semipermanently Flooded-Tidal** | `NWI == T`; `50 <= surwater < 100`                           | Retains freshwater-tidal marshes and slough margins dominated by standing water (`50–99%`) with emergent vegetation. |

### Non-Wetland (`0` / `X`)

* **Rule Criteria:** Unassigned after all wetland rules; `NWI == 0`; `peat40 < 70`; `peat20 < 100`.
* **Ecological Rationale:** Assigned last so ecologically verified wetland overrides take precedence over NWI upland polygons. Requires low probability of deep peat (`< 35%` at 40 cm) and below-majority probability of shallow peat (`< 50%` at 20 cm) to prevent unmapped peatlands inside NWI upland polygons from contaminating non-wetland training samples.

---

## Post-Assignment Quality Assurance Filters

1. **Temporal Currency Filter:** Retains only pixels with NWI imagery year `>= 2013`, except in the Northern Arctic (`bioclim == 1`) where `2002` NWI mapping is retained to preserve Arctic coastal plain training coverage (mitigated by modern open-water overrides for `H` and `L`).
2. **Upland Vegetation Exclusion from Wetlands:** Masks any wetland assignment (`raster_block != 0`) occurring on AKVEG `mesic_types` or `omit_types` (e.g., snow/ice, glaciers, urban/barren exclusions) to `nodata`, removing dry upland inclusions inside coarse NWI wetland polygons.
3. **Wetland & Hydrologic Exclusion from Non-Wetlands:** Masks any Non-wetland (`0`) pixel with `surwater > 0` or mapped as AKVEG `wet_types`, `flood_types`, tussock types (`[272, 274]`), or `omit_types` to `nodata`, removing unmapped wetlands, floodplain terraces, and tussock tundra from upland training labels.
4. **Domain Masking:** Clips all output pixels to the Alaska modeling domain (`alaska_domain == 1`).

* **Alaska Soils Data Bank (AKSDB v1.7):** Modeled probability of organic soil (peat) presence at 20 cm (`peat_20cm`) and 40 cm (`peat_40cm`) depths, scaled `0–200` (where `70` = 35% probability and `100` = 50% probability; masked water pixels set to `0`).
* **AKVEG Land Cover & Foliar Cover (v2.1):** Classified vegetation types (`types`), continuous sub-canopy/open surface water cover (`surwater`, 0–100%), and needleleaf tree foliar cover (`neetre`, 0–100%).
* **Dynamic World Surface Water (`dwwater`):** Growing-season surface water frequency/percentage (0–100%) capturing seasonal inundation and tidal exposure.
* **Coastal & Bioclimatic Zones:** Coastal tidal zone mask (`tidal`, `range_coast`) and Alaska–Yukon vegetation regions (`bioclim`, where `1` = Northern Arctic).
* **NWI Mapping Vintage (`nwi_year`):** Imagery/interpretation year per NWI project area.