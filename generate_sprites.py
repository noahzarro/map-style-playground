#!/usr/bin/env python3
"""
Generate MapLibre-compatible sprite files (sprite.png/json and sprite@2x.png/json)
from the Font Awesome icons currently drawn at runtime in index.html.

This replaces the need to draw icons on a <canvas> at map load time: instead,
run this script once (or whenever the icon set changes) to produce sprite
files, then reference them from style.json via:

    "sprite": "sprite"

(MapLibre automatically appends "@2x" and ".png"/".json" as needed.)

Usage:
    python3 generate_sprites.py [output_dir]

Requires:
    pip install pillow requests numpy
"""

import io
import json
import os
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Font Awesome 6 Free Solid webfont (same version used in index.html).
FONT_URL = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/webfonts/fa-solid-900.ttf"
FONT_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fa-solid-900.ttf")

# Base (1x) icon size in pixels. Matches the on-screen design size (`size` in
# the old index.html canvas rendering / the `icon-size` values in style.json).
#
# IMPORTANT: don't push this much higher than the actual on-screen icon size.
# MapLibre GL does not generate mipmaps for sprite textures - it only uses
# plain bilinear filtering. If the sprite texture is much higher-resolution
# than its rendered size, the GPU's non-mipmapped minification causes visible
# aliasing/pixelation, even though the source PNG itself is perfectly
# anti-aliased. Sharpness should instead come from anti-aliased rendering at
# this size (see SUPERSAMPLE below) and from the existing 1x/2x sprite tiers,
# not from an oversized base texture.
BASE_SIZE = 32

# The original design size that the circle/border proportions (e.g. border
# width of 2px) were tuned for. Border width etc. are scaled relative to this,
# not to BASE_SIZE/SUPERSAMPLE, so bumping resolution doesn't change the
# border-to-icon-size ratio.
ORIGINAL_DESIGN_SIZE = 32

# (name, glyph unicode codepoint, color) -- mirrors addFontAwesomeIcon() calls
# in index.html.
ICONS = [
    ("drinking-water", "\uf043", "#2f7bd1"),      # fa-droplet, blue
    ("transit-bus", "\uf207", "#e0641f"),         # fa-bus, orange
    ("transit-tram", "\ue5b4", "#c0507a"),        # fa-train-tram, pink
    ("transit-subway", "\uf239", "#8b5fbf"),      # fa-train-subway, purple
    ("transit-rail", "\uf238", "#4a4a4a"),        # fa-train, dark grey
    ("transit-ferry", "\uf21a", "#1a7a8a"),       # fa-ship, teal
    ("transit-funicular", "\uf7da", "#a06a2c"),   # fa-cable-car, brown
    ("transit-monorail", "\uf238", "#1a8a8a"),    # fa-train, teal-green
]


def ensure_font():
    """Download the Font Awesome solid webfont if not already cached."""
    if not os.path.exists(FONT_CACHE_PATH):
        print(f"Downloading Font Awesome font from {FONT_URL} ...")
        with urllib.request.urlopen(FONT_URL) as resp:
            data = resp.read()
        with open(FONT_CACHE_PATH, "wb") as f:
            f.write(data)
    return FONT_CACHE_PATH


# How much larger than the target size to render before downsampling.
# PIL's ImageDraw.ellipse() (unlike a browser <canvas>) does NOT anti-alias,
# so without supersampling, circle/border edges come out jagged no matter how
# high the target resolution is. Rendering at this multiple and downscaling
# with a high-quality filter gives smooth, anti-aliased edges comparable to
# Canvas2D's built-in anti-aliasing.
SUPERSAMPLE = 16


def draw_icon(glyph, color, size, font_path):
    """Render a single Font Awesome glyph on a white circle with a colored
    border, matching the look produced by addFontAwesomeIcon() in
    index.html."""
    render_size = size * SUPERSAMPLE
    # Scale relative to the original 32px design size (not BASE_SIZE), so the
    # border-to-icon-size ratio stays constant regardless of BASE_SIZE or
    # SUPERSAMPLE.
    scale = render_size / ORIGINAL_DESIGN_SIZE

    img = Image.new("RGBA", (render_size, render_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    center = render_size / 2
    radius = render_size / 2 - 1.5 * scale
    border_width = max(1, round(2 * scale))

    # White circle fill.
    draw.ellipse(
        [center - radius, center - radius, center + radius, center + radius],
        fill="#ffffff",
    )
    # Colored border (draw as an outline ellipse; PIL's ellipse outline is
    # centered on the path, close enough to canvas' stroke behavior).
    draw.ellipse(
        [center - radius, center - radius, center + radius, center + radius],
        outline=color,
        width=border_width,
    )

    # Font Awesome glyph, vertically/horizontally centered.
    font_size = round(render_size * 0.55)
    font = ImageFont.truetype(font_path, font_size)
    bbox = draw.textbbox((0, 0), glyph, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    text_x = center - text_w / 2 - bbox[0]
    text_y = center - text_h / 2 - bbox[1]
    draw.text((text_x, text_y), glyph, font=font, fill=color)

    # Downsample with premultiplied alpha + a high-quality filter. A plain
    # img.resize() on straight (non-premultiplied) RGBA blends each edge
    # pixel's RGB with the RGB of fully-transparent neighbors (which is
    # (0, 0, 0) here), bleeding black into edges and making them look rough/
    # fringed rather than cleanly anti-aliased. Premultiplying first avoids
    # that.
    img = resize_premultiplied(img, (size, size))

    return img


def resize_premultiplied(img, target_size):
    """Resize an RGBA image using premultiplied alpha to avoid dark-edge
    fringing from transparent pixels bleeding into opaque colors."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    premultiplied = rgb * alpha[..., None]
    premult_img = Image.fromarray((premultiplied * 255).round().astype(np.uint8), mode="RGB")
    alpha_img = Image.fromarray((alpha * 255).round().astype(np.uint8), mode="L")

    premult_resized = premult_img.resize(target_size, Image.LANCZOS)
    alpha_resized = alpha_img.resize(target_size, Image.LANCZOS)

    premult_arr = np.asarray(premult_resized, dtype=np.float32) / 255.0
    alpha_arr = np.asarray(alpha_resized, dtype=np.float32) / 255.0
    safe_alpha = np.clip(alpha_arr, 1e-6, None)
    rgb_out = np.clip(premult_arr / safe_alpha[..., None], 0.0, 1.0)
    rgb_out[alpha_arr <= 1e-6] = 0.0

    out = np.concatenate([rgb_out, alpha_arr[..., None]], axis=-1)
    return Image.fromarray((out * 255).round().astype(np.uint8), mode="RGBA")


def build_sprite(pixel_ratio, font_path):
    """Build a sprite sheet + layout JSON for a given pixel ratio (1 or 2)."""
    size = BASE_SIZE * pixel_ratio
    rendered = [(name, draw_icon(glyph, color, size, font_path)) for name, glyph, color in ICONS]

    sheet_width = size * len(rendered)
    sheet_height = size
    sheet = Image.new("RGBA", (sheet_width, sheet_height), (0, 0, 0, 0))

    layout = {}
    for i, (name, icon_img) in enumerate(rendered):
        x = i * size
        sheet.paste(icon_img, (x, 0), icon_img)
        layout[name] = {
            "width": size,
            "height": size,
            "x": x,
            "y": 0,
            "pixelRatio": pixel_ratio,
        }

    return sheet, layout


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    font_path = ensure_font()

    for pixel_ratio, suffix in ((1, ""), (2, "@2x")):
        sheet, layout = build_sprite(pixel_ratio, font_path)
        png_path = os.path.join(out_dir, f"sprite{suffix}.png")
        json_path = os.path.join(out_dir, f"sprite{suffix}.json")

        sheet.save(png_path)
        with open(json_path, "w") as f:
            json.dump(layout, f, indent=2)

        print(f"Wrote {png_path} and {json_path} ({len(layout)} icons)")

    print(
        "\nAdd this to style.json to use the sprite:\n"
        '  "sprite": "sprite"\n'
        "(relative to style.json's location, or an absolute/CDN URL)."
    )


if __name__ == "__main__":
    main()
