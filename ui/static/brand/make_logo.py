"""Writes the logo files (run from this folder: python make_logo.py). The logo: B and T in IBM Plex Sans Medium,
the font of the app (outlines taken from the font, SIL Open Font License); from the middle of the T's stem a branch
in the same colour grows out through a rounded joint and forks into three dots in muted text, table and figure
colours (Oct 28 2026). Units: the font's (cap height 698); light files for light backgrounds, dark for dark ones."""

# glyph outlines of IBM Plex Sans Medium, font units, y up
B = ("M86 698H395Q482 698 531.5 649.0Q581 600 581 518Q581 479 570.0 451.5Q559 424 542.0 406.5Q525 389 503.0 380.5"
     "Q481 372 460 370V364Q481 363 506.5 354.0Q532 345 554.0 325.5Q576 306 591.0 275.5Q606 245 606 201Q606 159 592.5 "
     "122.0Q579 85 555.0 58.0Q531 31 498.0 15.5Q465 0 426 0H86ZM199 97H393Q437 97 462.0 120.0Q487 143 487 186V220"
     "Q487 263 462.0 286.0Q437 309 393 309H199ZM199 403H374Q416 403 439.0 424.5Q462 446 462 486V518Q462 558 439.0 "
     "579.5Q416 601 374 601H199Z")
T = "M345 598V0H232V598H24V698H553V598Z"
B_DX, T_DX = -86, 560                 # B from x 0 to 520, then a gap of 64, then T (stem from 792 to 905)
STEM_R, MID, T_BAR = 905, 349, 50     # right edge of the T's stem; middle of the letters; centre of the T's bar
W, R, GAP = 46, 68, 30                # branch width (about 40 % of the stem), dot radius, gap before a dot
DOT_X = STEM_R + 640
DOT_Y = (T_BAR, MID, 698 - T_BAR)
FORK, BEND = STEM_R + 185, STEM_R + 478
END = DOT_X - R - GAP

LIGHT = {"ink": "#1B1E23", "dots": ("#4C7FC0", "#D9825B", "#4E9B7C")}
DARK = {"ink": "#F2F1EC", "dots": ("#6E9AD6", "#E09572", "#68B293")}
MENU = {"dots": ("#5A8BCB", "#DC8B66", "#5BA687")}   # between the two: the menu has both modes
VIEW = (-20, -20, DOT_X + R + 40, 738)


def letters(c):
    """B, T and the branch, all in one colour: the branch grows out of the stem, no seam."""
    h = W / 2
    joint = (f'M{STEM_R - 2} {MID - h - 44}Q{STEM_R - 2} {MID - h} {STEM_R + 44} {MID - h}V{MID + h}'
             f'Q{STEM_R - 2} {MID + h} {STEM_R - 2} {MID + h + 44}Z')            # rounded joint, filled
    up, down = DOT_Y[0], DOT_Y[2]
    branch = (f'M{STEM_R - 10} {MID}H{END}'
              f'M{FORK} {MID}C{FORK + 160} {MID} {BEND - 150} {up} {BEND} {up}H{END}'
              f'M{FORK} {MID}C{FORK + 160} {MID} {BEND - 150} {down} {BEND} {down}H{END}')
    return (f'<g fill="{c}"><g transform="translate({B_DX} 698) scale(1 -1)"><path d="{B}"/></g>'
            f'<g transform="translate({T_DX} 698) scale(1 -1)"><path d="{T}"/></g><path d="{joint}"/></g>'
            f'<path d="{branch}" fill="none" stroke="{c}" stroke-width="{W}" stroke-linecap="butt" stroke-linejoin="round"/>')


def dots(cols):
    return "".join(f'<circle cx="{DOT_X}" cy="{y}" r="{R}" fill="{c}"/>' for c, y in zip(cols, DOT_Y))


def svg(body, view=VIEW):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{" ".join(str(v) for v in view)}">{body}</svg>'


def wordmark(p):
    x = VIEW[2] + 260
    return svg(letters(p["ink"]) + dots(p["dots"]) + f'<text x="{x}" y="698" font-family="Source Serif 4, Georgia, '
               f'serif" font-weight="600" font-size="1050" fill="{p["ink"]}">Beyond Text</text>',
               (-20, -20, x + 5900, 1000))


def icon():
    s = 54 / VIEW[2]
    return svg('<rect width="64" height="64" rx="14" fill="#15161A"/>'
               f'<g transform="translate({5 + 20 * s:.2f} {32 - 349 * s:.2f}) scale({s:.5f})">'
               + letters(DARK["ink"]) + dots(DARK["dots"]) + "</g>", (0, 0, 64, 64))


FILES = {
    "mark_light.svg": svg(letters(LIGHT["ink"]) + dots(LIGHT["dots"])),
    "mark_dark.svg": svg(letters(DARK["ink"]) + dots(DARK["dots"])),
    "mark_on_dark.svg": svg(letters(DARK["ink"]) + dots(DARK["dots"])),       # Home hero
    "wordmark_light.svg": wordmark(LIGHT),
    "wordmark_dark.svg": wordmark(DARK),
    # top menu: the image holds the dots only; letters and branch are painted in the page's text colour through
    # menu_letters.svg as a mask (kit.py), so they are ink in light mode and off-white in dark mode
    "logo.svg": svg(dots(MENU["dots"])),
    "menu_letters.svg": svg(letters("#000")),
    "icon.svg": icon(),
}

if __name__ == "__main__":
    for name, body in FILES.items():
        open(name, "w").write(body)
    print("written:", ", ".join(FILES), "- render icon.png (64) and icon_512.png from icon.svg")
