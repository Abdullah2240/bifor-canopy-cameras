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
    ("Is the camera difference a CO2 effect?",
     "Answered for spring: no CO2 advance is visible in chlorophyll timing, and the small greenness lead is within "
     "how much arrays differ without CO2 (see 'eCO2 vs ambient'). Whether elevated CO2 changes the canopy's response "
     "to the 2026 drought, or autumn senescence, needs the June–December imagery."),
    ("Why does the red-edge rise pause in mid-May?",
     "On both cameras the red-edge indices rise in two steps: up in late April and early May, a pause around "
     "12 May, then a second rise from about 19 May. NDVI shows only a small pause. Whether this reflects weather, "
     "leaf development stages or canopy structure is open; air temperature and leaf sampling would separate them."),
    ("How long is the chlorophyll lag?",
     "After the light correction: about two weeks in A6 and at least one week in A5. The red-edge indices are still "
     "rising when the record ends, so imagery from June would close the curve."),
    ("Does elevated CO2 change autumn senescence?",
     "Needs the June–December imagery. The spring-and-autumn curve is implemented, and simulation shows a "
     "difference of about 3 days between the cameras would be detectable if they keep sharing their daily noise."),
    ("Does red-edge chlorophyll track photosynthetic capacity?",
     "Would need leaf gas exchange, leaf nitrogen or chlorophyll from the site for 2026."),
    ("Do canopy layers green up in sequence?",
     "After the light correction, A6's lower canopy leads its upper canopy by 1–4 days, which fits its sycamore "
     "understorey; in A5 the layers move together. Small, and best treated as a supporting detail."),
    ("Can powdery mildew be detected?",
     "Simulation suggests red-band ratios respond at roughly 5–15% infection. Site weather makes 2026 a low "
     "mildew-risk year, concentrated in September; field surveys would be needed to test it."),
    ("Can results be put in absolute terms?",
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


ROADMAP_INTRO = (
    "With the camera record, the site's weather, soil and leaf data, and the simulations, the work can go in several "
    "directions. Each card is a separate research direction with its own question: what it would show, what we "
    "already hold for it, and what it still needs. Several can run in parallel, and any of them can become a paper "
    "or a section of one.")

# theme, title, status, question, why it matters, what we hold, still needs, output
DIRECTIONS = [
    ("Remote-sensing methods", "Correcting tower hyperspectral cameras for daily light", "Ready now",
     "How much does changing sunlight bias canopy indices from tower cameras, and can a site light sensor remove it?",
     "Dull days push every index up; without a correction, green-up dates move by up to a week. Most phenology "
     "camera studies apply no correction of this kind.",
     "Spring imagery; the site's 30-minute light sensors; a working correction that removes the leafless-day "
     "light signal.",
     "Nothing.",
     "Methods paper, reusable at any camera site with a light sensor."),
    ("Remote-sensing methods", "Viewing angle and canopy structure in camera phenology", "Ready now",
     "Do two cameras viewing the same kind of canopy from different angles report different green-up dates?",
     "Camera networks compare sites viewed at different angles. Simulation shows an oblique view can shift "
     "greenness dates by several days on its own, while red-edge dates barely move.",
     "Two views of one forest; simulations on the cameras' bands; site leaf area per array.",
     "Nothing. A reference panel or a third view would strengthen it.",
     "Methods paper or section on which indices compare fairly across views."),
    ("Remote-sensing methods", "What a red-edge snapshot camera can and cannot measure", "Ready now",
     "Which canopy properties does a 665–975 nm snapshot camera actually resolve?",
     "Simulations show that red-edge indices track chlorophyll, while NDVI tracks leaf amount and view angle. Leaf "
     "water is out of reach. A chlorophyll difference of a few µg/cm² between arrays is resolvable.",
     "Simulations S1–S8 on the cameras' measured bands; observed camera noise.",
     "Nothing.",
     "Sensor-guidance paper for users of this camera type."),
    ("Phenology", "Leaves first, chlorophyll later: the spring sequence of mature oak", "Ready now",
     "How far apart in time are leaf expansion and chlorophyll build-up in a mature oak canopy?",
     "The two stages are about two weeks apart, and a single greenness index misses the second. The site's leaf "
     "measurements from earlier years show the same order.",
     "Light-corrected dates for every index and canopy layer; site leaf expansion and leaf-mass records.",
     "Nothing.",
     "Short paper on canopy development stages."),
    ("Phenology", "What drives green-up: air warmth or soil warmth?", "Ready now",
     "Does canopy green-up follow air thermal time, or each array's own soil thermal time?",
     "Site weather gives air degree-days and the soil probes give soil degree-days per array. Arrays warm at "
     "different rates every year, so this separates weather from microsite.",
     "Air temperature 2021–26; soil temperature per array 2023–26; green-up dates per camera.",
     "One year gives a case study; more years of imagery would make it a model.",
     "Analysis of what drives green-up, useful for forecasting oak leaf-out."),
    ("Phenology", "Autumn senescence after a drought summer", "Needs Jun–Dec imagery",
     "Does a drought summer bring autumn colour change and leaf fall forward, and is it different under elevated CO2?",
     "The site's leaf chemistry shows nitrogen leaving the leaves from late September, which sets the window to watch. "
     "Simulation shows a 3-day difference between the cameras would be detectable.",
     "The spring-and-autumn curve model; site weather to October; leaf nitrogen records.",
     "October–December imagery; weather for November–December; litter collection dates as a ground check.",
     "Section of a full-season paper, or a paper in its own right."),
    ("Elevated CO2", "Does elevated CO2 change spring timing in mature oak?", "Ready now",
     "Does the elevated-CO2 canopy develop earlier than the ambient one?",
     "Chlorophyll timing is the same in both arrays. The small greenness lead is within how much arrays differ without "
     "CO2, and the site's own leaf records show no advance either. This is a measured null for mature trees at "
     "canopy scale.",
     "Light-corrected dates; site records of how arrays differ (soil, understorey, leaf expansion); simulations.",
     "Fumigation dates for 2026, to confirm the treatment was running.",
     "Short paper, set against a meta-analysis estimate drawn mostly from young plants and chambers."),
    ("Elevated CO2", "Elevated CO2 and drought: buffer or burden?", "Needs Jun–Dec imagery",
     "Does the elevated-CO2 canopy hold up better or worse through a drought summer?",
     "Theory says elevated CO2 saves water, yet the site's soil probes show the elevated-CO2 arrays drying faster in "
     "every spring on record. The cameras would show what the canopy actually does, and either answer is a finding.",
     "Site water balance; soil moisture to June; the spring difference between the arrays as a reference; power "
     "analysis showing a drought decline of a few per cent is detectable.",
     "June–December imagery; soil data after 12 June.",
     "Main paper candidate."),
    ("Elevated CO2", "Leaf structure under elevated CO2", "Ready now",
     "Is the heavier leaf mass per area in the elevated-CO2 arrays a CO2 effect, and could the cameras see it?",
     "The site data show a consistent difference. It comes largely from one array, though, and is small against the "
     "undisturbed arrays. Simulation shows it is below what the cameras can detect.",
     "Site leaf mass per area 2015–2026; simulations.",
     "Nothing.",
     "Section or short note, with a clear negative result for spectral detection."),
    ("Climate stress", "Two drought summers in a row", "Needs Jun–Dec imagery",
     "How does a mature oak canopy respond spectrally to a second consecutive drought, and when does stress first show?",
     "Site weather puts 2026 at the deepest summer water deficit of 2021–26, straight after the 2025 drought. "
     "Repeated droughts are a central concern for European oak.",
     "A water balance checked against soil moisture; soil data to June; the spring baseline.",
     "June–December imagery; soil data after 12 June.",
     "Main paper candidate, with or without the CO2 angle."),
    ("Climate stress", "A heatwave seen every 12 minutes", "Needs Aug frames",
     "How does the canopy behave through the hottest hours of the summer compared with normal days?",
     "Hyperspectral views of a heat extreme at sub-daily resolution are rare. Site temperature and humidity give "
     "the stress level at each frame.",
     "Site weather every 30 minutes; the cameras' 12-minute cadence.",
     "August imagery at frame level.",
     "Short paper or section."),
    ("Climate stress", "Estimating soil drought from weather alone", "Ready now",
     "Can site weather stand in for soil moisture when the probes stop?",
     "A water balance from site weather tracks probe soil moisture closely over three years. It fills in the 2026 "
     "summer where the probes end.",
     "Weather 2021–26; soil probes 2023–26.",
     "Nothing. Soil data after June would validate it.",
     "Methods note or supplement."),
    ("Species and canopy layers", "Understorey versus oak", "Partial",
     "Can the cameras separate early-flushing understorey (sycamore, hazel) from the oak canopy?",
     "The understorey differs strongly between arrays. A6's lower canopy greens slightly ahead of its upper canopy, "
     "which fits its sycamore. Species-level phenology from a tower camera would be new.",
     "Canopy-layer regions; site leaf area by species and array; mixing simulations.",
     "Summer and autumn imagery, when species differ more; a map of which crowns are in view.",
     "Section, or a paper on species signals in mixed canopies."),
    ("Species and canopy layers", "Oak powdery mildew", "Needs surveys",
     "Can red-band ratios detect mildew on oak, and was 2026 a high-risk year?",
     "Simulation shows red-band ratios respond at 5–15% infection. Site weather gives a daily infection-risk score: "
     "2026 scores low to average, peaking in September.",
     "Risk model from site weather; simulations.",
     "Summer imagery; field infection surveys on the camera trees.",
     "Applied paper, if surveys exist."),
    ("Leaf physiology", "From indices to leaf chlorophyll", "Needs panel date",
     "Can the red-edge indices be turned into chlorophyll content, comparable with leaf samples and satellites?",
     "Site leaf area and leaf mass fix two of the model's unknowns, and the panel gives true reflectance.",
     "Simulations; site leaf area and leaf mass.",
     "The date the panel came into view; 2026 leaf chlorophyll or nitrogen samples.",
     "Joint paper with the site."),
    ("Experimental design", "Can one camera per treatment test a CO2 effect?", "Ready now",
     "How large must a treatment effect be before a comparison of single arrays can attribute it?",
     "Site records show arrays differ by several days without any CO2 contrast, which is as large as published CO2 "
     "effects. This sets the design rules for camera studies at FACE sites.",
     "Site records of array differences; power simulations; observed camera noise.",
     "Nothing.",
     "Design note, useful to every FACE camera study."),
]
