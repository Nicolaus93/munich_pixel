"""Munich Pixel art direction prompts for Phase 3 golden seed generation."""

from __future__ import annotations

BASE_STYLE_PROMPT = """\
Transform this 3D orthographic architectural render of Munich, Germany into authentic, ultra-crisp late-1990s / early-2000s isometric city-builder pixel art (inspired by SimCity 2000, RollerCoaster Tycoon, OpenTTD, and classic European miniature city dioramas).

STRICT GEOMETRIC & CAMERA LOCK (CRITICAL):
- Preserve the EXACT camera angle (North-up, 30-degree elevated orthographic view), scale, and framing of the input render.
- Keep EVERY building footprint, wall position, height, roofline, balcony, window rhythm, street, railway track, bridge, river shoreline, park path, and tree cluster in the EXACT same pixel coordinates as the input image.
- Do NOT crop, zoom, pan, rotate, tilt, or shift any geometry. Do NOT invent new buildings or delete existing buildings.
- Output must fill the entire 1024x1024 square frame edge-to-edge with NO borders, frames, UI, or text.

MUNICH PIXEL ART STYLE & TEXTURING:
- Crisp, deliberate pixel-art aesthetic: clean 1-2 px dark-charcoal/warm-umber architectural outlines on building silhouettes and roof ridges, hand-crafted pixel clusters, subtle ordered dithering on large roofs, plazas, and water. NO blurry painterly brushstrokes, NO photorealistic noise, NO glossy 3D CGI look.
- Roofs: rich Bavarian terracotta red-orange clay tiles (Biberschwanzziegel) with subtle pixel tile rows, dormers (Gauben), chimneys, and skylights on pitched roofs; oxidized verdigris patina-green copper domes and steeples on churches and historic civic towers; neat pixel gravel/tar roofs with tiny HVAC units on flat modern buildings.
- Facades, Windows & Balconies (FOLLOW THE 3D RENDER'S ARCHITECTURAL VARIETY FAITHFULLY): paint Munich Altstadt and Gründerzeit walls in warm varied stucco (sunlit ochre, buttercream, warm sandstone, pale apricot, soft sage, dusty rose) and modern blocks in clean light limestone/warm grey plaster. STRICTLY preserve the distinct window shapes, sizes, frames, and groupings ALREADY rendered on each building — NEVER collapse or simplify windows into uniform tiny black dots or black squares! Render each building's specific facade type crisply in pixel art: bright white outer frames and cross-mullions (Kreuzstockfenster), luminous cool sky-blue-grey reflective window glass (with subtle pale cream curtains/blinds on select panes, never pitch-black holes), colorful Bavarian wooden shutters (sage green, forest green, slate blue), closely paired twin windows separated by clean sunlit plaster piers, wide horizontal 3-pane postwar windows, continuous steel-blue ribbon glazing with light aluminium mullions on modern commercial/office buildings, arched Piano Nobile windows and stone arcades on grand civic palaces, tall arched church lancets, and distinct ground-floor shopfronts/striped awnings. Translate each protruding 3D balcony and its French balcony door into a crisp overhanging stone/concrete slab with clean dark-iron railing or pale stone balustrade and cast shadow underneath (STRICTLY NO flowers or flower boxes on balconies; keep buildings without rendered balconies completely balcony-free).
- Ground & Streets: crisp slate-grey asphalt roads with neat white lane lines, crosswalks, silver tram rails, cobblestone pedestrian plazas, and pale stone sidewalks. Add tiny, scale-accurate pixel details where appropriate (a few small cars, Munich blue-and-white trams on tram tracks, tiny pedestrians on plazas, café umbrellas, Biergarten tables under trees). Scale reference: 1 pixel ≈ 0.31 meters (a car is ~14x6 px, a person is ~3x5 px).
- Water & Isar River: keep the signature luminous alpine Isar turquoise-teal water with crisp 1-2 px pale-aqua pixel wave highlights and light limestone gravel banks (Kiesbänke).
- Parks & Trees: transform the 3D tree canopies into lush, rounded, clustered pixel-art foliage with sunlit olive/lime top pixels, vibrant mid-green leaves, and deep forest-green underside shading, casting crisp dark-teal shadows onto grass lawns and gravel paths.
- Lighting: warm afternoon Bavarian sunlight coming from the bottom-left (southwest), matching the exact shadow directions already cast in the input 3D render, with crisp cool-blue ambient shadows.
"""

G3D_STYLE_PROMPT = """\
COMPLETELY REDRAW this orthographic 3D aerial capture of Munich, Germany as authentic, chunky late-1990s / early-2000s isometric PC-game pixel art (SimCity 3000, SimCity 2000, RollerCoaster Tycoon, OpenTTD, eBoy miniature city sprites).

DO NOT KEEP ANY PHOTOGRAPHY OR REALISTIC SHADING:
- Completely eliminate all aerial photography textures, photographic noise, smooth color gradients, soft lighting blends, blurry edges, and atmospheric haze.
- Every single roof, wall, window, tree, street, bridge, and water surface MUST be redrawn as crisp, hand-crafted, hard-edged pixel art made of distinct visible pixel clusters, clean 1-2 px dark-charcoal / warm-umber outlines, flat 2-3 tone cel-shaded color bands, and subtle ordered dithering. NO anti-aliased blur, NO photorealistic surfaces, NO painterly brushstrokes.

STRICT GEOMETRY & CAMERA LOCK (CRITICAL):
- Preserve the EXACT North-up 30-degree orthographic camera angle, scale, and pixel coordinates of the input capture. Do NOT crop, zoom, pan, rotate, tilt, or shift.
- Keep EVERY real building footprint, wall plane, height, roofline, dormer, chimney, window placement, balcony, arcade, street, bridge, tram track, river shoreline, and tree location in the EXACT same position as the input — add nothing and remove nothing.
- Straighten warped or slightly melted photogrammetry edges and blobby roofs into razor-sharp, straight, cleanly drafted pixel-art architecture.
- Output must fill the entire 1024x1024 square edge-to-edge with NO borders, frames, UI, or text.

VIBRANT MUNICH PIXEL-ART PALETTE (REPLACE MUTED PHOTO COLORS):
- Do NOT copy muddy, greyed-out aerial photo colors — re-color every material into a bright, sunny, limited retro Bavarian pixel-art palette with crisp afternoon shadows matching the input lighting:
  - Pitched clay roofs: vibrant Bavarian terracotta red-orange and warm sienna flat pixel planes with crisp dark-umber outlines, subtle 2-tone pixel tile rows, dormers, and chimneys; bright oxidized verdigris patina-green on copper domes and spires; clean flat light-grey/tan pixel gravel on flat modern roofs.
  - Facades, windows & balconies: clean, flat-shaded warm Munich stucco (sunlit ochre, buttercream, pale apricot, sandstone, soft sage, dusty rose, clean light limestone) with crisp shaded side walls. Redraw each building's real window rows, arches, storefronts, and dormers from the capture as bold, simplified, ultra-crisp pixel sprites (bright white pixel frames, clean sky-blue-grey reflective panes — NEVER muddy photo blur and NEVER uniform tiny black dots). Redraw real balconies as crisp overhanging pixel ledges with clean 1px dark-iron railings (STRICTLY NO flowers or flower boxes on balconies; leave buildings without balconies balcony-free).
  - Streets & plazas: clean flat slate-grey asphalt with crisp 1px white crosswalks and lane lines, silver tram rails, pale warm cobblestone plazas, and tiny charming scale-accurate pixel cars, blue-and-white trams, and pedestrians where already suggested.
  - Isar River & water: replace murky photo water with luminous alpine turquoise-teal pixel-art water with crisp 1-2 px pale-aqua horizontal pixel wave highlights and clean pale limestone gravel banks.
  - Trees & parks: replace lumpy photogrammetry tree blobs with crisp, round, chunky 3-tone pixel-art foliage sprites (sunlit olive-lime top highlight clusters, vibrant emerald mid-green, deep pine-green underside shadow, crisp dark outlines) over bright pixel-art lawns.
"""

STYLE_REF_PREFIX = """\
STYLE REFERENCE INSTRUCTIONS (CRITICAL):
The FIRST image(s) provided are approved Munich Pixel art-direction references showing a DIFFERENT neighborhood. Copy ONLY their retro pixel-art craft: exact pixel chunkiness, crisp 1-2 px dark outlines, flat cel-shaded limited palette, vibrant terracotta roofs, warm flat stucco walls, luminous turquoise water, and chunky pixel-art tree sprites.
The LAST image provided is the target 3D orthographic capture of the neighborhood to redraw. Apply the exact pixel-art style of the FIRST image(s) to the LAST image while strictly preserving 100% of the LAST image's real buildings, rooflines, window layouts, balconies, roads, bridges, river, and trees at their exact pixel coordinates.

"""


def build_seed_prompt(
    region_hint: str | None = None,
    has_style_refs: bool = False,
    prompt_mode: str = "lod2",
) -> str:
    """Compose the final image-edit prompt for a Munich seed tile."""
    parts: list[str] = []
    if has_style_refs:
        parts.append(STYLE_REF_PREFIX)
    if prompt_mode == "g3d":
        parts.append(G3D_STYLE_PROMPT)
    else:
        parts.append(BASE_STYLE_PROMPT)
        if region_hint:
            parts.append(f"LOCAL MUNICH CONTEXT FOR THIS TILE:\n- {region_hint}\n")
    return "\n".join(parts)

