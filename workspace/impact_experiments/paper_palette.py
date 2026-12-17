"""
Shared color palette for the paper figures.

These hex codes mirror the draw.io/Tango family used by the paper's main
schematic (workloads / mapping / factorization figure), so the generated
results plots sit coherently next to it: saturated method colors, pastel
category fills, and a consistent gray for borders/spines/baselines.

Import this from the plotting scripts instead of hard-coding hex strings.
"""

# ── Paper palette (verbatim from the schematic figure) ───────────────────────
HEADER_BLUE   = "#22509A"   # Panel A header
HEADER_PURPLE = "#6A4785"   # Panel B header
HEADER_TEAL   = "#187764"   # Panel C header

WHITE         = "#FFFFFF"
LIGHT_GRAY    = "#F5F5F5"   # light background / boxes

FILL_BLUE     = "#DAE8FC"   # input tensor / light blue
FILL_PINK     = "#F8CECC"   # weights / light red-pink
FILL_LAVENDER = "#E1D5E7"   # output tensor / light lavender
DRAM_PURPLE   = "#9673A6"   # DRAM block / medium purple
GLB_MINT      = "#70C0B0"   # GLB block / mint-teal
PE_ORANGE     = "#FFB366"   # PE / orange
FANOUT_TAN    = "#E2B675"   # PE fanout / tan-orange

PALE_LAVENDER = "#ECE7F1"   # pale code-background block
PALE_PURPLE   = "#E5DCE9"   # pale purple small cell
PALE_CYAN     = "#D2FFFA"   # pale cyan highlight
PALE_YELLOW   = "#FFFFD0"   # pale yellow highlight

RED_EMPHASIS  = "#F82D1D"   # red/orange emphasis text

# Saturated sibling of PE_ORANGE: same hue family as the schematic's PE fill,
# but darker/richer so it reads strongly as a bar color next to the deep blue
# (the pale PE_ORANGE washes out at bar scale).
RUBY_ORANGE   = "#E8810E"

BORDER_GRAY   = "#666666"   # main border / spines / baseline
GRAY_2        = "#8C8C8C"   # secondary gray
BLACK         = "#000000"   # text / arrows / emphasis edges

# ── Method colors — saturated paper hues, blue/orange/teal contrast ──────────
# IMPACT is the hero (panel-A blue); Ruby keeps the orange it always had (PE
# orange); Manual takes the GLB mint-teal. Colorblind-safe across the three.
METHOD_COLORS = {
    "IMPACT": HEADER_BLUE,
    #"Ruby":   RUBY_ORANGE,
    #"Ruby": RUBY_ORANGE,
    "Ruby": RUBY_ORANGE,
    "Manual": GLB_MINT,
}

# ── Category band colors — pastel tensor/block fills (used as backgrounds) ────
SUB_COLORS = {
    "DeepSpeech":'#322FCC',
    #"Face": '#E07070',
    #"OCR":        '#5BB85B',
    "Speaker-ID": '#E07070',
    #"Vision":     '#69AFD8',
    "Mean":       '#A066B0',

    #"DeepSpeech": FILL_LAVENDER,
    #"Face":       FILL_PINK,
    "Face":'#9B8EC4',
    "OCR":        FANOUT_TAN,
    #"Speaker-ID": FILL_BLUE,
    "Vision":     GLB_MINT,
    #"Mean":       DRAM_PURPLE,
}
