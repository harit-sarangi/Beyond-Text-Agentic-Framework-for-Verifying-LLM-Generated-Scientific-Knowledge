"""Writes the logo files (run from this folder: python make_logo.py). The logo: heavy B and T in ink; from the
middle of the T's stem a thin line branches into three dots in muted text, table and figure colours (version 1,
chosen Oct 28 2026). Light files for light backgrounds, dark files for dark ones."""
import base64

LIGHT = {"ink": "#1B1E23", "line": "#A8A59C", "dots": ("#4C7FC0", "#D9825B", "#4E9B7C")}
DARK = {"ink": "#F2F1EC", "line": "#5E6168", "dots": ("#6E9AD6", "#E09572", "#68B293")}
MENU = {"line": "#8C8F95", "dots": ("#5A8BCB", "#DC8B66", "#5BA687")}   # between the two: the menu has both modes


def letters(c):
    return (f'<g fill="none" stroke="{c}" stroke-width="8" stroke-linejoin="miter" stroke-linecap="butt">'
            '<path d="M8 4V44M4 8H21A8 8 0 0 1 21 24H8M8 24H23A8 8 0 0 1 23 40H4"/><path d="M39 8H67M53 4V44"/></g>')


def branch(line, dots):
    return (f'<g fill="none" stroke="{line}" stroke-width="3" stroke-linecap="round">'
            '<path d="M57 24H71C77 24 77 8 83 8"/><path d="M71 24H83"/><path d="M71 24C77 24 77 40 83 40"/></g>'
            + "".join(f'<circle cx="88" cy="{y}" r="5" fill="{c}"/>' for c, y in zip(dots, (8, 24, 40))))


def svg(body, w=96, h=48):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{body}</svg>'


def wordmark(p):
    return svg(letters(p["ink"]) + branch(p["line"], p["dots"]) + '<text x="106" y="38" font-family="Source Serif 4, '
               f'Georgia, serif" font-weight="600" font-size="34" fill="{p["ink"]}">Beyond Text</text>', 300)


FILES = {
    "mark_light.svg": svg(letters(LIGHT["ink"]) + branch(LIGHT["line"], LIGHT["dots"])),
    "mark_dark.svg": svg(letters(DARK["ink"]) + branch(DARK["line"], DARK["dots"])),
    "mark_on_dark.svg": svg(letters(DARK["ink"]) + branch(DARK["line"], DARK["dots"])),       # Home hero
    "wordmark_light.svg": wordmark(LIGHT),
    "wordmark_dark.svg": wordmark(DARK),
    # top menu: the image holds line and dots only; the letters are painted in the page's text colour through
    # menu_letters.svg as a mask (kit.py), so they are ink in light mode and off-white in dark mode
    "logo.svg": svg(branch(MENU["line"], MENU["dots"])),
    "menu_letters.svg": svg(letters("#000")),
    "icon.svg": svg('<rect width="64" height="64" rx="14" fill="#15161A"/><g transform="translate(5 18.5) scale(0.56)">'
                    + letters(DARK["ink"]) + branch(DARK["line"], DARK["dots"]) + "</g>", 64, 64),
}

if __name__ == "__main__":
    for name, body in FILES.items():
        open(name, "w").write(body)
    print("written:", ", ".join(FILES), "- render icon.png (64) and icon_512.png from icon.svg")
