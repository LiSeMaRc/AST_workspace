import plotly.io as pio
import plotly.graph_objects as go
import plotly.express as px
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.environ["WORKSPACE_DATA_DIR"])
INPUT_DIR = DATA_DIR / "inputs"
OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


# ---- Palettes: burgundy, moving towards purple ----
# Discrete colours (groups, series). Ordered so the first two differ strongly in lightness
# (burgundy / light rose), then a new hue (purple), then lighter versions and a neutral grey.
COLORWAY = ["#7a1f3d", "#d4889b", "#5b3a80", "#b9a3d6", "#8c8c8c"]

# Sequential (magnitudes): almost white -> rose -> burgundy -> deep purple, lightness always decreasing
SEQ = ["#fbf0f3", "#ecbfca", "#d4889b", "#b0506f", "#7a1f3d", "#4a1a4f"]

# Diverging (deviations): slate blue (negative) -> light grey (0) -> burgundy (positive)
DIV = ["#2f5d62", "#8fb3b0", "#f5f5f5", "#d4889b", "#7a1f3d"]  # teal -> light grey -> burgundy

GREY_LINE = "#9a9994"   # axes, ticks, reference lines
GREY_GRID = "#eeeeec"   # light horizontal grid

pio.templates["project"] = go.layout.Template(
    layout=dict(
        # Fonts: Arial everywhere, dark grey text, left-aligned title
        font=dict(family="Arial", size=13, color="#2b2b2b"),
        title=dict(font=dict(size=20), x=0.05, xanchor="left"),
        annotationdefaults=dict(font=dict(size=13)),        # facet titles and text annotations

        # Colours
        colorway=COLORWAY,                                   # discrete series
        colorscale=dict(sequential=SEQ, diverging=DIV),      # px uses `sequential` by default
        coloraxis=dict(colorscale=SEQ,                       # continuous colour (go figures)
                       colorbar=dict(thickness=12, len=0.8, outlinewidth=0)),

        # Background and default size
        paper_bgcolor="white", plot_bgcolor="white",
        width=900, height=450,
        margin=dict(l=70, r=30, t=60, b=60),

        # Axes: thin grey lines, outside ticks, horizontal grid only
        xaxis=dict(showline=True, linecolor=GREY_LINE, ticks="outside", tickcolor=GREY_LINE,
                   showgrid=False, zeroline=False, title_standoff=8),
        yaxis=dict(showline=True, linecolor=GREY_LINE, ticks="outside", tickcolor=GREY_LINE,
                   showgrid=True, gridcolor=GREY_GRID, zeroline=False, title_standoff=8),

        # Legend below the plot, no frame (px sets its own legend title: use labels={...: ""})
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", title_text=""),

        # Hover boxes: white with a burgundy border
        hoverlabel=dict(font_family="Arial", bgcolor="white", bordercolor=COLORWAY[0]),

        # Reference lines (add_vline / add_hline) in grey dashes by default
        shapedefaults=dict(line=dict(color=GREY_LINE, dash="dash", width=1)),

        bargap=0.05,
    ),
    data=dict(
        scatter=[go.Scatter(line=dict(width=2), marker=dict(size=8))],
        histogram=[go.Histogram(marker=dict(line=dict(width=0)))],
        bar=[go.Bar(marker=dict(line=dict(width=0)))],
        heatmap=[go.Heatmap(colorscale=SEQ, xgap=1, ygap=1)],   # go heatmaps; px heatmaps use coloraxis
    ),
)
pio.templates.default = "project"
