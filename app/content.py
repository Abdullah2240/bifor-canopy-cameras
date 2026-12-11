"""Text shared by the dashboard and the HTML report. Numbers come from summary.json."""
from __future__ import annotations

import pandas as pd


def dt(x) -> str:
    if not x or (not isinstance(x, str) and pd.isna(x)):
        return "n/a"
    t = pd.Timestamp(x)
    return f"{t.day} {t:%b}"


REFERENCES = [
    ("Gao, Y., Ma, L., Zhao, G., et al. (2026). Elevated CO2 advances vegetation phenology. <i>Functional Ecology</i>, "
     "40(9), 2946–2958.", "https://doi.org/10.1111/1365-2435.70402"),
    ("Jones, A. L., Gardner, A., Hayes, F., Pfrang, C., & Jeffers, E. S. (2025). The effect of elevated CO2 on "
     "hyperspectral leaf reflectance in mature trees. <i>Trees</i>, 39(4).", "https://doi.org/10.1007/s00468-025-02650-w"),
    ("Hagan Brown, W., Gloor, E., Fyfe, R., MacKenzie, A. R., Harper, N. J., Ganderton, P., et al. (2025). Elevated CO2 "
     "increases the canopy temperature of mature <i>Quercus robur</i>. <i>Global Change Biology</i>, 31, e70565.",
     "https://doi.org/10.1111/gcb.70565"),
    ("Jacquemoud, S., Verhoef, W., Baret, F., et al. (2009). PROSPECT + SAIL models: a review of use for vegetation "
     "characterization. <i>Remote Sensing of Environment</i>, 113, S56–S66.", "https://doi.org/10.1016/j.rse.2008.01.026"),
]


def tenets(S) -> list[tuple[str, str, str, str]]:
    W = S["window"]
    return [
        ("T1", "Treatment: A6 = elevated CO2, A5 = ambient", "fact (site records)",
         "The camera labels are BIFoR array numbers. Every site dataset codes arrays A1, A4 and A6 as elevated CO2 "
         "(air enriched by about 150 ppm), A2, A3 and A5 as ambient (the same towers and pipes, releasing ordinary air), "
         "and A7, A8 and A9 as undisturbed forest with no infrastructure."
         "<div class='note'><b>Limit.</b> Each camera sees one array, so a difference between them is an array "
         "contrast: treatment, the trees and soil of that array, and the viewing angle together (A5 obliquely, A6 from "
         "above). The site's own records of how much arrays differ without CO2 are used to judge it (see "
         "'eCO2 vs ambient').</div>"),
        ("T2", f"Valid record: {dt(W['first_day'])} – {dt(W['last_day'])} 2026", "site guidance",
         "Data before March 2026 is excluded on site guidance. The record starts with the first 16-bit cube files on "
         "10 March at 10:31 UTC and ends with the last frame on 3 June. No later imagery exists."),
        ("T3", "The two views are comparable stands", "site guidance",
         "Both cameras view the same species (<i>Quercus robur</i> canopy) in the same forest."),
        ("T4", "No camera changes during the record", "assumption",
         "No maintenance or settings changes are known for March–June. Slow pointing drift of 1–2 pixels is "
         "measured and corrected every day."),
        ("T5", "Relative reflectance only", "fact",
         "The cameras auto-expose and no reference panel was in view, so only band ratios and normalised indices are "
         "used. Day-to-day changes in sunlight still bias these indices; they are corrected with the site's measured "
         "light (see Data quality). Absolute reflectance and comparison with satellite products are not possible for "
         "this record."),
        ("T6", "Site ground truth: partial", "fact",
         "The site supplied weather, soil moisture and temperature, leaf-litter leaf area, leaf mass per area and "
         "green-leaf traits (see 'Site ground truth'). There are no ground budburst dates, chlorophyll, gas exchange "
         "or canopy temperature, so spring timing is still checked internally: both cameras, several indices and a "
         "model-free spectral clustering."),
        ("T7", "Timestamps are UTC", "fact",
         "Frames continue through 01:00–02:00 on 29 March 2026, an hour that does not exist in UK local time."),
    ]


def methods(S) -> list[tuple[str, str]]:
    W = S["window"]
    return [
        ("Cameras and data",
         "Two snapshot hyperspectral cameras on BIFoR-FACE towers (A5, sensor …245; A6, sensor …246), 25 filter bands "
         "of which 24 are usable, 674–952 nm. A5 views a ring obliquely with sky in view; A6 looks down onto the "
         f"canopy. Frames every ~11 minutes, day and night. Valid record {dt(W['first_day'])} – {dt(W['last_day'])} 2026."),
        ("1. Decoding and dark correction",
         "Each frame is read as a 25-band cube. One master dark per camera (per-pixel median of the darkest nights) is "
         "subtracted; per-night darks were rejected because twilight contaminates them. Saturated pixels are masked."),
        ("2. Pointing drift",
         "The cameras move by 1–2 pixels over the record. Each day's offset is measured by masked correlation on the "
         "tower structure within ±5 pixels, and the region masks follow it. Frames more than 4 pixels from their "
         "day's offset are flagged."),
        ("3. Quality control",
         "Frames are kept when the sun is above 10°, saturation is below 25% of the canopy, there is no abrupt light "
         "change against neighbouring frames, no rain in the hour, the image is sharp (fog and haze filter), and "
         "there is no frost or snow saturation. Thresholds were set from simulations and 200 visually labelled frames."),
        ("4. Regions and indices",
         "Fixed canopy regions (whole canopy, upper, lower, understorey). Indices are resolved by filter slot so both "
         "cameras use the same physical bands. Only ratio and normalised indices are used, because they cancel the "
         "automatic exposure."),
        ("5. Daily series",
         "Each day's value is the median of quality-passed frames within 2 hours of solar noon (median "
         f"{W.get('frames_per_day_median', 0):.0f} frames per camera-day). Outlier days are flagged with a Hampel filter."),
        ("6. Green-up dates",
         "(a) A spring logistic curve fitted to each daily series, with 95% intervals from a 7-day moving-block "
         "bootstrap. (b) A model-free half-rise date: the first day after which the 7-day running median stays at or above half of the rise "
         f"from the leafless baseline ({dt(W['first_day'])} – {dt(W['leafless_end'])}) to the last week of the record. "
         "Both are reported; where they disagree, the direct measure is preferred because the record ends before the "
         "canopy plateaus."),
        ("7. Camera comparison",
         "Half-way dates of A5 and A6 are differenced on the days both cameras share, with a joint block bootstrap that "
         "resamples the same days for both cameras, so their shared weather noise is kept."),
        ("8. Spectral clustering",
         "Daily canopy spectra (24 bands, each camera's mean removed) are reduced by principal components and grouped "
         "by k-means, without any index or model."),
        ("9. Simulations",
         "PROSAIL canopy simulations (Jacquemoud et al., 2009) on the cameras' calibrated bands test what each index "
         "responds to (S1), camera agreement (S2), exposure and dark errors (S3), the power to detect a timing shift "
         "(S4), mildew (S5), leaf water (S6) and the QA checks (S7)."),
    ]


SIMS = [
    ("s1_driver_shares", "S1 · What drives each index",
     "3,000 simulated oak canopies (PROSAIL) on A5's bands. Red-edge indices are mostly driven by chlorophyll; NDVI by "
     "leaf area and viewing geometry. Use red-edge indices for chlorophyll and NDVI-family indices for leaf amount."),
    ("s2_band_bias", "S2 · Do the two cameras agree?",
     "Identical canopies seen through each camera's filters, which differ by 0.4–1.5 nm. NDVI-family indices agree "
     "closely; red-edge indices differ by a few per cent. Cross-camera timing should lean on NDVI-family indices."),
    ("s3_exposure_dark_quant", "S3 · Exposure, dark offset, bit depth",
     "Ratio indices cancel automatic exposure. A residual dark offset is the largest error source, hence the master "
     "dark per camera."),
    ("s4_power_curves", "S4 · Power to detect a timing shift",
     "Paired simulated seasons with this record's curve and noise, truncated on 3 June."),
    ("s5_mildew", "S5 · Oak powdery mildew",
     "Infected foliage mixed into healthy canopy. Red-band ratios respond first, at roughly 5–15% infection; NDVI and "
     "NDRE respond weakly."),
    ("s6_water_reach", "S6 · Leaf water",
     "Atmospheric water vapour changes the 930–952 nm bands far more than leaf water, and the 970 nm water feature is "
     "beyond the sensor. Canopy water is out of reach for this camera."),
    ("s7_qa_detection", "S7 · Do the quality checks work?",
     "Real frames with injected shifts and simulated passing cloud. Shifts are recovered; strong passing cloud is "
     "flagged without false alarms."),
]

QA_FIXES = [
    ("Nightly dark frames unreliable (twilight)", "Index bias", "One master dark per camera from the darkest nights"),
    ("Pointing drift of 1–2 pixels", "Tower steel leaks into canopy regions", "Daily offset measured on the tower; masks follow it"),
    ("Tower lattice repeats every ~8 pixels", "Registration can lock onto the wrong repeat", "Search limited to ±5 px; edge matches rejected"),
    ("Filters differ slightly between cameras", "Some indices picked different bands per camera", "Bands resolved by filter slot"),
    ("Fog, haze and frost pass simple checks", "Bad days in the baseline", "Sharpness and leafless-saturation rules"),
    ("Model cloud cover near 100% most hours", "Would reject most good frames", "Measured light change used instead"),
    ("File timestamps are UTC", "One-hour error after the clock change", "All times handled in UTC"),
]

QUESTIONS = [
    ("Is the camera difference a CO2 effect? (steps 3–4)",
     "Answered for spring: no CO2 advance is visible in chlorophyll timing, and the small greenness lead is within "
     "how much arrays differ without CO2 (see 'eCO2 vs ambient'). That spring difference now becomes the baseline: "
     "the open question is whether the arrays move away from it during the 2026 drought (step 4)."),
    ("Why does the red-edge rise pause in mid-May? (step 2)",
     "On both cameras the red-edge indices rise in two steps: up in late April and early May, a pause around "
     "12 May, then a second rise from about 19 May. NDVI shows only a small pause. Whether this reflects weather, "
     "leaf development stages or canopy structure is open; air temperature and leaf sampling would separate them."),
    ("How long is the chlorophyll lag? (step 2)",
     "After the light correction: about two weeks in A6 and at least one week in A5. The red-edge indices are still "
     "rising when the record ends, so imagery from June would close the curve."),
    ("Does elevated CO2 change autumn senescence? (step 6)",
     "Needs the June–December imagery. The spring-and-autumn curve is implemented, and simulation shows a "
     "difference of about 3 days between the cameras would be detectable if they keep sharing their daily noise."),
    ("Does red-edge chlorophyll track photosynthetic capacity? (step 7)",
     "Would need leaf gas exchange, leaf nitrogen or chlorophyll from the site for 2026."),
    ("Do canopy layers green up in sequence? (side branch, feeds step 3)",
     "After the light correction, A6's lower canopy leads its upper canopy by 1–4 days, which fits its sycamore "
     "understorey; in A5 the layers move together. Small, and best treated as a supporting detail."),
    ("Can powdery mildew be detected? (side branch, feeds step 4)",
     "Simulation suggests red-band ratios respond at roughly 5–15% infection. Site weather makes 2026 a low "
     "mildew-risk year, concentrated in September; field surveys would be needed to test it."),
    ("Can results be put in absolute terms? (step 7)",
     "A reference panel is now in view. Future imagery could be converted to absolute reflectance and compared with "
     "satellite data."),
]


def camera_glance(S) -> str:
    L = S.get("lane_a_prime", {})
    return (f"<b>Elevated CO2 vs ambient.</b> Chlorophyll timing (NDRE, CIre) is the same in both arrays to within "
            f"about a day. On greenness (NDVI) the elevated-CO2 array finishes {abs(L.get('direct80_shift') or 0)} days "
            f"sooner, which is within how much arrays differ without CO2. No CO2 advance of spring is detected.")


def camera_text(S) -> str:
    L, N = S.get("lane_a_prime", {}), S.get("noise", {})
    rel = "" if L.get("fit_A5_reliable") else (
        " The A5 fit does not meet the reliability criteria, because A5 keeps rising to the end of the record, so "
        "the fitted difference is driven by the shape of the late-May curve rather than by the timing of green-up.")
    return (f"On canopy NDVI, over {L.get('n_shared_days', 0):.0f} shared days, the two direct measures give "
            f"<b>{L.get('direct_shift', 0):+.0f} days at half-way</b> (both {dt(L.get('half_A5'))}) and "
            f"<b>{L.get('direct80_shift', 0):+d} days at 80%</b> (A5 − A6; positive means A6 is earlier). The fitted "
            f"half-way dates differ by {L.get('shift', float('nan')):+.1f} days (95% CI {L.get('lo', float('nan')):+.1f} "
            f"to {L.get('hi', float('nan')):+.1f}, joint bootstrap).{rel} Taken together, the cameras start greening "
            f"together and A6 completes green-up a few days sooner. The size of that difference at 80% is similar to "
            f"the published leaf-out effect, and to how much arrays at this site differ without CO2. The two "
            f"cameras' daily NDVI correlates at {N.get('rho_all', float('nan')):.2f}, so weather and light largely "
            f"cancel in the difference.")


CASCADE_STORY = (
    "One chain of cause and effect, not separate projects. Each finding is the cause of the next question: a trustworthy daily "
    "record gives dates; the dates give each array's normal spring curve; the difference between those curves is "
    "each array's own signature, measured before any stress; that signature is the baseline against which the "
    "drought summer is read; the drought response sets what to expect at the heat peak and in autumn; and the panel "
    "turns the whole chain into physical units. Each step is publishable on its own, and each makes the next one "
    "stronger.")

# (step, title, status, question, takes, does, gives, needs, output)
CASCADE = [
    ("1", "Trustworthy daily record", "Done",
     "What does it take to get a daily canopy value we can believe?",
     "Raw frames, site sunlight sensors.",
     "Seven corrected error sources, plus a correction for daily sunlight that removes the dull-day bias "
     "(green-up dates would otherwise move by up to a week).",
     "Light-corrected daily series for every index, region and camera, with honest error bars.",
     "Nothing.",
     "Methods paper; reusable at any camera site with a light sensor."),
    ("2", "Each array's normal spring", "Done",
     "When does each canopy expand its leaves, and when does it build chlorophyll?",
     "The light-corrected series from step 1.",
     "Dates at 20/50/80% for greenness and for chlorophyll, per array, with confidence intervals.",
     "The spring sequence: leaves first, chlorophyll about two weeks later. And each array's own spring curve.",
     "Nothing.",
     "Baseline phenology of a mature FACE oak canopy."),
    ("3", "Each array's signature, before any stress", "Done",
     "How different are the elevated-CO2 and ambient arrays in spring, and why?",
     "The spring curves from step 2; site soil, leaf area and leaf records.",
     "Compares the arrays and accounts for viewing angle, understorey, soil warmth and the site's own "
     "between-array spread.",
     "A measured null for CO2 in spring (chlorophyll timing equal within a day), and a quantified offset "
     "between the two views. That offset is the reference the summer is judged against.",
     "Fumigation dates for 2026, to confirm the treatment was running.",
     "Canopy-scale spring null for mature oak; the baseline for step 4."),
    ("4", "The drought summer, read against the signature", "Needs Jun–Dec imagery",
     "When the second drought summer bites, does the elevated-CO2 canopy depart from its spring signature "
     "differently from the ambient one?",
     "The spring offset from step 3; site water balance and soil moisture.",
     "Tracks the change in the A6 − A5 difference from its spring value as the deficit deepens, so array and "
     "viewing-angle effects cancel out. Simulation shows a relative decline of 2–3% in the red-edge index is "
     "detectable.",
     "Whether elevated CO2 buffers or worsens drought stress in mature oak, and the date stress first shows.",
     "Jun–Dec imagery; soil data after 12 June.",
     "The core result of the main paper."),
    ("5", "The heat peak, minute by minute", "Needs August frames",
     "On the hottest day of the drought summer, how does each canopy behave through the day?",
     "The drought state from step 4; site temperature and humidity at each frame time.",
     "Compares the hottest hours with nearby normal days at the same clock times, per array.",
     "Whether the stress seen in step 4 is a slow decline or sharp responses to heat peaks.",
     "Frame-level August imagery.",
     "A section of the main paper."),
    ("6", "Autumn: does the drought bring senescence forward?", "Needs Oct–Dec imagery",
     "Does a canopy that was stressed in summer turn earlier, and is that different under elevated CO2?",
     "Drought timing and severity from steps 4–5; the spring-and-autumn curve model; site leaf N records, "
     "which show resorption from late September.",
     "Autumn senescence dates per array, set against each array's own drought history.",
     "The full chain: spring signature → drought response → autumn outcome. A 3-day difference in senescence "
     "is detectable.",
     "Weather for Nov–Dec; leaf-litter collection dates as a ground check.",
     "The closing result of the main paper."),
    ("7", "Into physical units", "Needs the panel date",
     "Can the chain be expressed as chlorophyll content instead of index values?",
     "Every curve from steps 2–6; site leaf area and leaf mass as model inputs.",
     "Converts the red-edge indices to chlorophyll content, about 4 µg/cm² resolution on a single day.",
     "Absolute numbers, comparable with satellite data and with leaf samples.",
     "Date the reference panel came into view; 2026 leaf chlorophyll or nitrogen samples.",
     "A joint paper with the site."),
]

SIDE_BRANCHES = [
    ("Understorey species", "feeds step 3",
     "A6's lower canopy leads its upper canopy by 1–4 days, fitting its sycamore understorey. This is used in step 3 "
     "to explain part of the difference between the arrays, not as a study of its own."),
    ("Powdery mildew", "feeds step 4",
     "Site weather makes 2026 a low mildew-risk year, with risk concentrated in September. This rules mildew out as "
     "the main cause of any summer decline in step 4. Field surveys would be needed for a disease result."),
]
