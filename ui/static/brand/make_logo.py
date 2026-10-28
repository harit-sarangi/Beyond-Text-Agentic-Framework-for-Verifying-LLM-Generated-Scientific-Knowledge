"""Writes the logo files (run from this folder: python make_logo.py). The logo: B and T in Source Serif 4 SemiBold,
the font of the app's titles (outlines taken from the font, SIL Open Font License), so the logo and "Beyond Text."
read as one; from the middle of the T's stem a branch as thin as the T's bar grows out through a rounded joint and
forks into three dots in muted text, table and figure colours (Oct 28 2026). Units: the font's (cap height 664);
light files for light backgrounds, dark for dark ones."""

# glyph outlines of Source Serif 4 SemiBold, font units, y up
B = ("M298 320H252Q252 246 252.5 180.5Q253 115 254 52H302Q472 52 472 184Q472 253 430.0 286.5Q388 320 298 320Z"
     "M308 613H254Q253 549 252.5 485.5Q252 422 252 369H293Q371 369 407.0 400.0Q443 431 443 495Q443 557 409.5 585.0"
     "Q376 613 308 613ZM39 617V664H344Q459 664 514.0 619.0Q569 574 569 505Q569 453 533.0 410.0Q497 367 407 350"
     "Q512 336 558.5 291.5Q605 247 605 184Q605 151 590.5 118.5Q576 86 543.5 59.0Q511 32 455.5 16.0Q400 0 318 0H39"
     "V47L123 56Q125 119 125.0 183.0Q125 247 125 312V351Q125 415 125.0 479.5Q125 544 123 608Z")
T = ("M20 482 26 664H592L598 482H528L508 611H375Q374 548 373.5 483.0Q373 418 373 353V310Q373 247 373.5 183.5"
     "Q374 120 375 57L470 47V0H149V47L243 57Q245 119 245.0 182.5Q245 246 245 310V353Q245 417 245.0 482.0"
     "Q245 547 243 611H111L90 482Z")
CAP = 664
B_DX, T_DX = -39, 606                 # B from x 0 to 566, then the font's own spacing, then T (stem 851 to 979)
STEM_R, MID, T_BAR = 979, 332, 26.5   # right edge of the T's stem; middle of the letters; centre of the T's bar
W, R, GAP = 53, 64, 28                # branch width = the T's bar, dot radius, gap before a dot
DOT_X = STEM_R + 610
DOT_Y = (T_BAR, MID, CAP - T_BAR)
FORK, BEND = STEM_R + 176, STEM_R + 455
END = DOT_X - R - GAP

LIGHT = {"ink": "#1B1E23", "dots": ("#4C7FC0", "#D9825B", "#4E9B7C")}
DARK = {"ink": "#F2F1EC", "dots": ("#6E9AD6", "#E09572", "#68B293")}
MENU = {"dots": ("#5A8BCB", "#DC8B66", "#5BA687")}   # between the two: the menu has both modes
VIEW = (-20, -20, DOT_X + R + 40, CAP + 40)


def letters(c):
    """B, T and the branch, all in one colour: the branch grows out of the stem, no seam."""
    h = W / 2
    joint = (f'M{STEM_R - 2} {MID - h - 44}Q{STEM_R - 2} {MID - h} {STEM_R + 44} {MID - h}V{MID + h}'
             f'Q{STEM_R - 2} {MID + h} {STEM_R - 2} {MID + h + 44}Z')            # rounded joint, filled
    up, down = DOT_Y[0], DOT_Y[2]
    branch = (f'M{STEM_R - 10} {MID}H{END}'
              f'M{FORK} {MID}C{FORK + 160} {MID} {BEND - 150} {up} {BEND} {up}H{END}'
              f'M{FORK} {MID}C{FORK + 160} {MID} {BEND - 150} {down} {BEND} {down}H{END}')
    return (f'<g fill="{c}"><g transform="translate({B_DX} {CAP}) scale(1 -1)"><path d="{B}"/></g>'
            f'<g transform="translate({T_DX} {CAP}) scale(1 -1)"><path d="{T}"/></g><path d="{joint}"/></g>'
            f'<path d="{branch}" fill="none" stroke="{c}" stroke-width="{W}" stroke-linecap="butt" stroke-linejoin="round"/>')


def dots(cols):
    return "".join(f'<circle cx="{DOT_X}" cy="{y}" r="{R}" fill="{c}"/>' for c, y in zip(cols, DOT_Y))


def svg(body, view=VIEW):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{" ".join(str(v) for v in view)}">{body}</svg>'


def wordmark(p):
    x = VIEW[2] + 260
    return svg(letters(p["ink"]) + dots(p["dots"]) + f'<text x="{x}" y="{CAP}" font-family="Source Serif 4, Georgia, '
               f'serif" font-weight="600" font-size="1000" fill="{p["ink"]}">Beyond Text</text>',
               (-20, -20, x + 5900, 1000))


def icon():
    s = 54 / VIEW[2]
    return svg('<rect width="64" height="64" rx="14" fill="#15161A"/>'
               f'<g transform="translate({5 + 20 * s:.2f} {32 - MID * s:.2f}) scale({s:.5f})">'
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
