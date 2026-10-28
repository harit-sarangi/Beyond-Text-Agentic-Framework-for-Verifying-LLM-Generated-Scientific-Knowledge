"""Writes the logo files (run from this folder: python make_logo.py). The logo: heavy B and T in ink; from the
middle of the T's stem a thin line branches into three dots in muted text, table and figure colours (version 1,
chosen Oct 28 2026). Light files for light backgrounds, dark files for dark ones."""
import base64

LIGHT = {"ink": "#1B1E23", "line": "#A8A59C", "dots": ("#4C7FC0", "#D9825B", "#4E9B7C")}
DARK = {"ink": "#F2F1EC", "line": "#83868D", "dots": ("#6E9AD6", "#E09572", "#68B293")}
MENU = {"line": "#8C8F95", "dots": ("#5A8BCB", "#DC8B66", "#5BA687")}   # between the two: the menu has both modes


# proportions measured from the concept image: cap height 100, stroke 15.5 (about 15 % of the height), a wide B with
# round bowls, a T whose bar spans the letter; the line (6, about a third of the stroke) leaves the T's stem in the
# middle and forks in smooth curves to dots level with the T's bar, middle and foot
def letters(c):
    return (f'<g fill="none" stroke="{c}" stroke-width="15.5" stroke-linejoin="miter" stroke-linecap="butt">'
            '<path d="M17.75 10V110M10 17.75H58A20.275 20.275 0 0 1 58 58.3H17.75'
            'M17.75 58.3H61.3A21.975 21.975 0 0 1 61.3 102.25H10"/>'
            '<path d="M92 17.75H174M133.3 10V110"/></g>')


def branch(line, dots):
    # the lines stop just short of the dots (a small gap, as in the concept image)
    return (f'<g fill="none" stroke="{line}" stroke-width="6" stroke-linecap="butt">'
            '<path d="M133.3 59.2H218"/>'
            '<path d="M167.5 59.2C190 59.2 187 18.4 209.5 18.4H218"/>'
            '<path d="M167.5 59.2C190 59.2 187 99.5 209.5 99.5H218"/></g>'
            + "".join(f'<circle cx="232.6" cy="{y}" r="10" fill="{c}"/>' for c, y in zip(dots, (18.4, 59.2, 99.5))))


def svg(body, w=250, h=120, vh=None):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {vh or h}">{body}</svg>'


def wordmark(p):
    return svg(letters(p["ink"]) + branch(p["line"], p["dots"]) + '<text x="280" y="110" font-family="Source Serif 4, '
               f'Georgia, serif" font-weight="600" font-size="148" fill="{p["ink"]}">Beyond Text</text>', 1180, 150)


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
    "icon.svg": svg('<rect width="64" height="64" rx="14" fill="#15161A"/><g transform="translate(3.9 18.8) scale(0.22)">'
                    + letters(DARK["ink"]) + branch(DARK["line"], DARK["dots"]) + "</g>", 64, 64),
}

if __name__ == "__main__":
    for name, body in FILES.items():
        open(name, "w").write(body)
    print("written:", ", ".join(FILES), "- render icon.png (64) and icon_512.png from icon.svg")
