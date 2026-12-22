"""Curated diverse 2x2 (1024x1024) seed tiles across 216 km² Metro Munich.

Each SeedTile defines the top-left quadrant `(qx, qy)` of a `2x2` block on the
North-up (`azimuth_deg = 0.0`) grid, a category archetype, tier (`hero`, `core`,
`extra`), and a subtle Munich contextual hint for frontier seed generation.

Tiers:
- `hero`  (4 tiles): Initial style calibration & A/B review (~$0.14 on Nano Banana 3).
- `core` (46 tiles): Diverse 50-tile golden training set (with hero) covering every
  Munich urban, river, park/forest, rail, and landmark archetype (~$1.70 total).
- `extra` (10 tiles): Additional edge-case & outer-district tiles if desired.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeedTile:
    id: str
    qx: int
    qy: int
    category: str
    tier: str  # "hero" | "core" | "extra"
    hint: str


SEED_TILES: tuple[SeedTile, ...] = (
    # =========================================================================
    # HERO CALIBRATION SET (4 diverse tiles — run first to lock style!)
    # =========================================================================
    SeedTile(
        id="altstadt_marienplatz",
        qx=-1,
        qy=-1,
        category="altstadt",
        tier="hero",
        hint="Historic Munich Altstadt core with Frauenkirche twin verdigris onion-domed brick towers on the left, Marienplatz cobblestone square and neo-Gothic Neues Rathaus clock tower in the center, and terracotta gabled roofs.",
    ),
    SeedTile(
        id="isar_maximiliansbruecke",
        qx=7,
        qy=-1,
        category="isar_bridge",
        tier="hero",
        hint="Turquoise alpine Isar river flowing past leafy Praterinsel island, crossed by stone Maximiliansbrücke carrying asphalt road lanes and Munich tram tracks up to the stately Maximilianeum terrace on the east bluff, flanked by historic Lehel and Haidhausen residential apartment blocks with varied stucco facades, shutters, and clean architectural balconies.",
    ),
    SeedTile(
        id="schwabing_englischer_garten",
        qx=6,
        qy=-6,
        category="park_edge",
        tier="hero",
        hint="Dense green tree canopies, sunlit meadows, and winding gravel paths of the Englischer Garten around Chinesischer Turm beer garden meeting warm pastel Schwabing perimeter blocks.",
    ),
    SeedTile(
        id="olympiapark_bmw",
        qx=-12,
        qy=-14,
        category="modern_landmark",
        tier="hero",
        hint="Olympiapark landscaped hills, gleaming modern Olympiaturm needle tower, sweeping wide avenues, and iconic silver cylindrical BMW Vierzylinder headquarters & BMW Welt.",
    ),

    # =========================================================================
    # CORE GOLDEN SET (46 additional tiles => 50 total with hero)
    # =========================================================================
    # --- Altstadt & Historic Center ---
    SeedTile(
        id="residenz_hofgarten",
        qx=1,
        qy=-2,
        category="altstadt",
        tier="core",
        hint="Munich Residenz palace courtyards with terracotta roofs, Odeonsplatz, and the geometric manicured tree avenues and central Dianatempel pavilion of the Hofgarten.",
    ),
    SeedTile(
        id="viktualienmarkt_alter_peter",
        qx=0,
        qy=0,
        category="altstadt",
        tier="core",
        hint="Marienplatz south edge, St. Peter church spire, bustling Viktualienmarkt open-air market stalls and chestnut beer garden surrounded by warm Altstadt facades.",
    ),
    SeedTile(
        id="stachus_kaufinger",
        qx=-5,
        qy=-1,
        category="altstadt",
        tier="core",
        hint="Karlsplatz (Stachus) grand semicircular baroque facades, fountain plaza, tram interchange, and wide Altstadt shopping streets.",
    ),
    SeedTile(
        id="sendlinger_tor",
        qx=-4,
        qy=1,
        category="altstadt",
        tier="core",
        hint="Historic brick Sendlinger Tor city gate, curved Altstadtring avenue with tram tracks, and dense terracotta residential blocks.",
    ),
    SeedTile(
        id="isar_tor_tal",
        qx=2,
        qy=0,
        category="altstadt",
        tier="core",
        hint="Isartor medieval gate and dense Altstadt commercial perimeter blocks along Tal street with terracotta roofs and small inner courtyards.",
    ),

    # --- Gründerzeit Perimeter Blocks & Urban Neighborhoods ---
    SeedTile(
        id="maxvorstadt_pinakothek",
        qx=-4,
        qy=-4,
        category="gruenderzeit",
        tier="core",
        hint="Maxvorstadt museum quarter around Alte Pinakothek with grand classical museum buildings set in green lawns and ordered Gründerzeit block streets.",
    ),
    SeedTile(
        id="maxvorstadt_koenigsplatz",
        qx=-6,
        qy=-3,
        category="gruenderzeit",
        tier="core",
        hint="Neoclassical Königsplatz limestone temples and open lawn framed by leafy boulevards and Maxvorstadt residential blocks.",
    ),
    SeedTile(
        id="ludwigstrasse_siegestor",
        qx=2,
        qy=-5,
        category="gruenderzeit",
        tier="core",
        hint="Grand monumental Ludwigstraße boulevard lined with warm sandstone university (LMU) facades leading to the triumphal Siegestor arch.",
    ),
    SeedTile(
        id="schwabing_muenchner_freiheit",
        qx=3,
        qy=-9,
        category="gruenderzeit",
        tier="core",
        hint="Lively Schwabing neighborhood around Münchner Freiheit square with tree-lined Leopoldstraße, pastel Art Nouveau facades, and terracotta roofs.",
    ),
    SeedTile(
        id="schwabing_kurfuerstenplatz",
        qx=-1,
        qy=-8,
        category="gruenderzeit",
        tier="core",
        hint="Classic Munich Gründerzeit residential grid in Schwabing with colorful pastel facades, tram avenues, and leafy inner courtyards.",
    ),
    SeedTile(
        id="lehel_st_anna",
        qx=5,
        qy=-2,
        category="gruenderzeit",
        tier="core",
        hint="Charming Lehel residential district with St. Anna church plaza, narrow tree-shaded streets, and warm ochre and terracotta courtyard blocks.",
    ),
    SeedTile(
        id="haidhausen_wiener_platz",
        qx=9,
        qy=1,
        category="gruenderzeit",
        tier="core",
        hint="Historic Haidhausen French Quarter with star-shaped plazas, quaint pastel townhouses, and tree-shaded neighborhood squares.",
    ),
    SeedTile(
        id="gaertnerplatz_glockenbach",
        qx=0,
        qy=2,
        category="gruenderzeit",
        tier="core",
        hint="Circular landscaped Gärtnerplatz theater square surrounded by vibrant Glockenbachviertel perimeter blocks and café-lined streets.",
    ),
    SeedTile(
        id="schwanthalerhoehe_westend",
        qx=-16,
        qy=0,
        category="gruenderzeit",
        tier="core",
        hint="Dense Westend / Schwanthalerhöhe residential blocks with pitched terracotta roofs, inner courtyards, and neighborhood street trees.",
    ),
    SeedTile(
        id="neuhausen_rotkreuzplatz",
        qx=-18,
        qy=-6,
        category="gruenderzeit",
        tier="core",
        hint="Neuhausen residential streets and leafy avenues near Rotkreuzplatz with classic Bavarian gabled apartment blocks.",
    ),
    SeedTile(
        id="untergiesing_gruenwalder",
        qx=-1,
        qy=8,
        category="gruenderzeit",
        tier="core",
        hint="Untergiesing neighborhood featuring the green pitch and compact stands of Grünwalder Stadion surrounded by terraced residential streets.",
    ),
    SeedTile(
        id="obergiesing_blocks",
        qx=5,
        qy=7,
        category="gruenderzeit",
        tier="core",
        hint="Obergiesing mixed terracotta apartment blocks, neighborhood avenues, and pocket green courtyards.",
    ),
    SeedTile(
        id="bogenhausen_prinzregenten",
        qx=11,
        qy=-3,
        category="gruenderzeit",
        tier="core",
        hint="Stately Bogenhausen villas, tree-lined Prinzregentenstraße boulevard, and Friedensengel terraced park overlooking the Isar.",
    ),

    # --- Isar River, Bridges, Islands & Gravel Banks (crucial for water consistency!) ---
    SeedTile(
        id="isar_deutsches_museum",
        qx=3,
        qy=1,
        category="isar_bridge",
        tier="core",
        hint="Deutsches Museum stone complex sitting on Museumsinsel island split by twin turquoise Isar channels and historic stone arch bridges.",
    ),
    SeedTile(
        id="isar_reichenbachbruecke",
        qx=1,
        qy=4,
        category="isar_bridge",
        tier="core",
        hint="Wide turquoise Isar river with pale pebble gravel banks (Kiesbänke), leafy riverside Isarauen trees, and Reichenbachbrücke crossing.",
    ),
    SeedTile(
        id="isar_wittelsbacherbruecke",
        qx=-3,
        qy=6,
        category="isar_bridge",
        tier="core",
        hint="Turquoise Isar channel with riverside meadows, gravel bars, bike paths, and stone Wittelsbacherbrücke linking Isarvorstadt and Untergiesing.",
    ),
    SeedTile(
        id="isar_flaucher",
        qx=-8,
        qy=8,
        category="isar_bridge",
        tier="core",
        hint="Braided turquoise alpine Isar channels, wide pale limestone gravel banks, wooden footbridges, and lush Flaucher riparian woodland.",
    ),
    SeedTile(
        id="isar_thalkirchen_bridge",
        qx=-10,
        qy=12,
        category="isar_bridge",
        tier="core",
        hint="Isar river and parallel Werkkanal flowing past leafy Thalkirchen and Tierpark Hellabrunn park edges.",
    ),
    SeedTile(
        id="isar_tivolibruecke",
        qx=9,
        qy=-5,
        category="isar_bridge",
        tier="core",
        hint="Turquoise Isar river curving between the lush green Englischer Garten bank and Bogenhausen villas, crossed by wide road bridges.",
    ),
    SeedTile(
        id="isar_stauwehr_oberfoehring",
        qx=17,
        qy=-14,
        category="isar_bridge",
        tier="core",
        hint="Isar river weir and wide Mittlere-Isar-Kanal split framed by dense riverside forest trees and gravel shoals.",
    ),

    # --- Parks, Woodlands & Canals (over-represented for lush consistent foliage!) ---
    SeedTile(
        id="englischer_garten_monopteros",
        qx=5,
        qy=-4,
        category="park_forest",
        tier="core",
        hint="Southern Englischer Garten open sunlit green meadows, winding Eisbach stream, and dense layered oak and maple tree canopies.",
    ),
    SeedTile(
        id="englischer_garten_kleinhesseloher",
        qx=9,
        qy=-8,
        category="park_forest",
        tier="core",
        hint="Calm blue-teal Kleinhesseloher See lake with wooded islands, lakeside Seehaus beer garden, and sprawling Englischer Garten trees.",
    ),
    SeedTile(
        id="englischer_garten_nord_hirschau",
        qx=13,
        qy=-12,
        category="park_forest",
        tier="core",
        hint="Northern Englischer Garten meadows, winding forest streams, and rich clusters of sunlit deciduous trees.",
    ),
    SeedTile(
        id="englischer_garten_aumeister",
        qx=18,
        qy=-17,
        category="park_forest",
        tier="core",
        hint="Dense northern Englischer Garten woodland canopy surrounding the Aumeister beer garden clearing and dirt walking trails.",
    ),
    SeedTile(
        id="nymphenburg_schloss",
        qx=-35,
        qy=-8,
        category="park_palace",
        tier="core",
        hint="Grand Baroque Schloss Nymphenburg palace wings in cream and terracotta, formal parterre gardens, and symmetrical reflecting canal basin.",
    ),
    SeedTile(
        id="nymphenburg_park_west",
        qx=-41,
        qy=-8,
        category="park_forest",
        tier="core",
        hint="Expansive Nymphenburg palace park with straight blue-teal canal vista, wooded groves, and meandering parkland lakes.",
    ),
    SeedTile(
        id="nymphenburg_kanal_east",
        qx=-29,
        qy=-7,
        category="park_palace",
        tier="core",
        hint="Straight tree-lined Nymphenburger Schlosskanal waterway bordered by stately villas and leafy avenues.",
    ),
    SeedTile(
        id="botanischer_garten",
        qx=-36,
        qy=-10,
        category="park_forest",
        tier="core",
        hint="Botanischer Garten München glasshouse pavilions, geometric flower beds, ponds, and lush mature specimen trees.",
    ),
    SeedTile(
        id="tierpark_hellabrunn",
        qx=-9,
        qy=13,
        category="park_forest",
        tier="core",
        hint="Tierpark Hellabrunn parklands laced with clear Isar streams, woodland enclosures, and leafy footpaths.",
    ),
    SeedTile(
        id="perlacher_forst_edge",
        qx=9,
        qy=17,
        category="park_forest",
        tier="core",
        hint="Dense dark-and-olive green forest canopy of northern Perlacher Forst with straight gravel forestry tracks meeting suburban garden homes.",
    ),
    SeedTile(
        id="perlacher_forst_deep",
        qx=12,
        qy=19,
        category="park_forest",
        tier="core",
        hint="Continuous rich pixel-art mixed conifer and deciduous woodland canopy of Perlacher Forst crisscrossed by pale gravel trails.",
    ),
    SeedTile(
        id="westpark_east",
        qx=-23,
        qy=5,
        category="park_forest",
        tier="core",
        hint="Landscaped Munich Westpark rolling green lawns, lake, and lush clustered tree groves beside Sendling-Westpark homes.",
    ),

    # --- Suburban Villas, Garden Districts & Harlaching ---
    SeedTile(
        id="harlaching_villas",
        qx=-5,
        qy=16,
        category="suburban",
        tier="core",
        hint="Leafy Harlaching residential villa neighborhood with red-roofed detached homes nestled in lush green gardens and tree-lined streets.",
    ),
    SeedTile(
        id="solln_thalkirchen_houses",
        qx=-13,
        qy=15,
        category="suburban",
        tier="core",
        hint="Quiet southern Munich suburban houses with pitched terracotta roofs, green backyards, and neighborhood trees.",
    ),

    # --- Rail Corridors, Wide Plazas, Industrial & Modern Landmarks ---
    SeedTile(
        id="hauptbahnhof_station",
        qx=-8,
        qy=-1,
        category="rail_transit",
        tier="core",
        hint="München Hauptbahnhof wide train shed and parallel steel railway tracks fanning out west between commercial city blocks.",
    ),
    SeedTile(
        id="rail_hackerbruecke",
        qx=-13,
        qy=-1,
        category="rail_transit",
        tier="core",
        hint="Wide Munich main railway track corridor crossed by arched road bridges, rail platforms, and modern office buildings.",
    ),
    SeedTile(
        id="theresienwiese_bavaria",
        qx=-15,
        qy=1,
        category="plaza_landmark",
        tier="core",
        hint="Expansive pale-gravel open grounds of Theresienwiese bordered by the wooded Ruhmeshalle slope on the west and Ludwigsvorstadt blocks.",
    ),
    SeedTile(
        id="ostbahnhof_werksviertel",
        qx=13,
        qy=2,
        category="rail_transit",
        tier="core",
        hint="München Ostbahnhof rail tracks alongside colorful modern creative-district buildings in Werksviertel and Haidhausen residential blocks.",
    ),
    SeedTile(
        id="olympiastadion_lake",
        qx=-15,
        qy=-13,
        category="modern_landmark",
        tier="core",
        hint="Iconic sculptural Olympiastadion arena, Olympic swimming hall, landscaped Olympiasee lake, and winding green park hills.",
    ),
    SeedTile(
        id="highlight_towers_nord",
        qx=6,
        qy=-15,
        category="modern_landmark",
        tier="core",
        hint="Modern glass-and-steel Highlight Towers high-rises along the Mittlerer Ring urban highway surrounded by Parkstadt Schwabing offices and green pockets.",
    ),
    SeedTile(
        id="allianz_arena",
        qx=20,
        qy=-30,
        category="modern_landmark",
        tier="core",
        hint="Iconic cushion-clad oval white-and-silver Allianz Arena football stadium set amidst landscaped parkland, wide esplanade walkways, and Autobahn ramps.",
    ),

    # =========================================================================
    # EXTRA TILES (10 optional tiles for 60 total if desired)
    # =========================================================================
    SeedTile(
        id="arabellapark_hypohaus",
        qx=18,
        qy=-6,
        category="modern_landmark",
        tier="extra",
        hint="Sculptural metallic Hypo-Haus tower and Arabellapark modern residential towers set among green lawns and trees.",
    ),
    SeedTile(
        id="hirschgarten_park",
        qx=-26,
        qy=-2,
        category="park_forest",
        tier="extra",
        hint="Green meadows and tall chestnut tree canopies of Hirschgarten park and beer garden bordering Neuhausen streets.",
    ),
    SeedTile(
        id="nordfriedhof_cemetery",
        qx=6,
        qy=-11,
        category="park_forest",
        tier="extra",
        hint="Orderly tree-lined paths and green lawn avenues of Nordfriedhof cemetery bordering Schwabing and the Autobahn.",
    ),
    SeedTile(
        id="suedfriedhof_sendling",
        qx=-5,
        qy=4,
        category="park_forest",
        tier="extra",
        hint="Historic Alter Südfriedhof walled tree-shaded park surrounded by Ludwigsvorstadt and Glockenbach perimeter blocks.",
    ),
    SeedTile(
        id="uptown_muenchen",
        qx=-22,
        qy=-14,
        category="modern_landmark",
        tier="extra",
        hint="Tall modern glass Uptown München skyscraper and Georg-Brauchle-Ring avenues surrounded by Moosach urban blocks.",
    ),
    SeedTile(
        id="sendling_harras",
        qx=-15,
        qy=7,
        category="gruenderzeit",
        tier="extra",
        hint="Sendling residential blocks and leafy squares around Harras with terracotta roofs and transit avenues.",
    ),
    SeedTile(
        id="ramersdorf_suburbs",
        qx=17,
        qy=8,
        category="suburban",
        tier="extra",
        hint="Ramersdorf mix of suburban terracotta houses, highway junction ramps, and green residential gardens.",
    ),
    SeedTile(
        id="laim_residential",
        qx=-32,
        qy=1,
        category="suburban",
        tier="extra",
        hint="Laim residential avenues with red-tiled apartment blocks, garden plots, and tree-lined streets.",
    ),
    SeedTile(
        id="freimann_froettmaning",
        qx=18,
        qy=-26,
        category="suburban",
        tier="extra",
        hint="Fröttmaning U-Bahn depot tracks, green meadows, and northern Munich edge leading toward the Allianz Arena.",
    ),
    SeedTile(
        id="isar_grosshesselohe_north",
        qx=-11,
        qy=18,
        category="isar_bridge",
        tier="extra",
        hint="Wooded steep Isar valley slopes in southern Harlaching / Thalkirchen with turquoise river water and riverside paths.",
    ),
)


def select_seeds(
    tier: str = "hero",
    ids: list[str] | None = None,
) -> list[SeedTile]:
    """Filter SEED_TILES by explicit IDs or tier (`hero`, `core` [=hero+core], `all`)."""
    if ids:
        by_id = {s.id: s for s in SEED_TILES}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"Unknown seed ID(s): {', '.join(missing)}")
        return [by_id[i] for i in ids]

    if tier == "hero":
        return [s for s in SEED_TILES if s.tier == "hero"]
    if tier == "core":
        return [s for s in SEED_TILES if s.tier in ("hero", "core")]
    if tier == "all":
        return list(SEED_TILES)
    raise ValueError(f"Unknown tier '{tier}' (expected: hero, core, all)")
