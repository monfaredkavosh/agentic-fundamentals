#!/usr/bin/env python3
"""
Generate all figures for the Agentic Fundamentals module.

Outputs:
    docs/images/function_calling_flow.png
    docs/images/tool_ecosystem.png
    docs/images/react_loop.png
    docs/images/extraction_results.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# -- Theme -------------------------------------------------------------------

BG_COLOR = "#1a1a2e"
BLUE = "#4f7cac"
TEAL = "#5a9e8f"
PURPLE = "#9b6b9e"
ORANGE = "#c47e3a"
RED = "#b85450"
TEXT_COLOR = "#e0e0e0"
SUBTLE_TEXT = "#a0a0a0"
GRID_COLOR = "#2a2a4e"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def apply_theme(fig, ax):
    """Apply the dark theme to a figure and axes."""
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def draw_box(ax, x, y, w, h, text, color, fontsize=10, text_color="white"):
    """Draw a rounded box with centered text."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.1",
        facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.9,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, fontweight="bold")


def draw_arrow(ax, x1, y1, x2, y2, color="white"):
    """Draw an arrow between two points."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
    )


# ============================================================================
# Figure 1: Function Calling Flow
# ============================================================================

def generate_function_calling_flow():
    fig, ax = plt.subplots(figsize=(14, 4))
    apply_theme(fig, ax)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    ax.text(7, 3.6, "OpenAI Function Calling Flow", ha="center", va="center",
            fontsize=16, color=TEXT_COLOR, fontweight="bold")

    # Boxes
    nodes = [
        (1.2, 2, 2.0, 0.9, "User Input\n(Clinical Note)", BLUE),
        (3.8, 2, 2.0, 0.9, "LLM\n(GPT-4)", PURPLE),
        (6.4, 2, 2.0, 0.9, "Function\nSchema", TEAL),
        (9.0, 2, 2.0, 0.9, "Tool Call\n(execute)", ORANGE),
        (11.0, 2, 1.6, 0.9, "Result", RED),
        (12.8, 2, 1.6, 0.9, "Response", BLUE),
    ]
    for x, y, w, h, text, color in nodes:
        draw_box(ax, x, y, w, h, text, color, fontsize=9)

    # Arrows
    arrow_pairs = [
        (2.2, 2, 2.8, 2),
        (4.8, 2, 5.4, 2),
        (7.4, 2, 8.0, 2),
        (10.0, 2, 10.2, 2),
        (11.8, 2, 12.0, 2),
    ]
    for x1, y1, x2, y2 in arrow_pairs:
        draw_arrow(ax, x1, y1, x2, y2)

    # LLM feedback loop
    ax.annotate(
        "", xy=(4.4, 2.55), xytext=(10.4, 2.55),
        arrowprops=dict(
            arrowstyle="->", color=SUBTLE_TEXT, lw=1.0, ls="--",
            connectionstyle="arc3,rad=-0.35",
        ),
    )
    ax.text(7.4, 3.15, "result fed back to LLM", ha="center", va="center",
            fontsize=7.5, color=SUBTLE_TEXT, fontstyle="italic")

    # Annotations
    labels = [
        (2.9, 1.2, "structured\nJSON schema"),
        (5.9, 1.2, "model selects\nfunction + args"),
        (8.5, 1.2, "your code\nexecutes"),
        (11.5, 1.2, "structured\ndata"),
    ]
    for x, y, text in labels:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=7, color=SUBTLE_TEXT, fontstyle="italic")

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "function_calling_flow.png", dpi=180,
                facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)
    print("  Generated: function_calling_flow.png")


# ============================================================================
# Figure 2: Tool Ecosystem
# ============================================================================

def generate_tool_ecosystem():
    fig, ax = plt.subplots(figsize=(14, 7))
    apply_theme(fig, ax)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    ax.text(7, 6.6, "Clinical Tool Ecosystem", ha="center", va="center",
            fontsize=16, color=TEXT_COLOR, fontweight="bold")

    # Central agent box
    draw_box(ax, 7, 5, 3, 0.9, "ReAct Agent (LLM)", PURPLE, fontsize=12)

    # Tool 1: ICD-10 Lookup
    draw_box(ax, 2.5, 3.2, 3.2, 0.8, "ICD-10 Lookup", BLUE, fontsize=11)
    draw_box(ax, 2.5, 2.1, 3.2, 0.65, "Input: condition name (str)", BLUE, fontsize=8, text_color=TEXT_COLOR)
    draw_box(ax, 2.5, 1.25, 3.2, 0.65, "Output: code, description,\ncategory, billable", BLUE, fontsize=8, text_color=TEXT_COLOR)
    draw_arrow(ax, 5.5, 4.7, 4.1, 3.6)
    # Examples
    ax.text(2.5, 0.5, 'e.g. "type 2 diabetes" -> E11.9', ha="center",
            fontsize=7, color=SUBTLE_TEXT, fontstyle="italic")

    # Tool 2: Drug Interaction Checker
    draw_box(ax, 7, 3.2, 3.2, 0.8, "Drug Interaction\nChecker", TEAL, fontsize=11)
    draw_box(ax, 7, 2.1, 3.2, 0.65, "Input: medications (list[str])", TEAL, fontsize=8, text_color=TEXT_COLOR)
    draw_box(ax, 7, 1.25, 3.2, 0.65, "Output: interactions, severity,\nclinical_action", TEAL, fontsize=8, text_color=TEXT_COLOR)
    draw_arrow(ax, 7, 4.55, 7, 3.6)
    ax.text(7, 0.5, 'e.g. warfarin + aspirin -> MAJOR', ha="center",
            fontsize=7, color=SUBTLE_TEXT, fontstyle="italic")

    # Tool 3: FHIR Validator
    draw_box(ax, 11.5, 3.2, 3.2, 0.8, "FHIR Validator", ORANGE, fontsize=11)
    draw_box(ax, 11.5, 2.1, 3.2, 0.65, "Input: resource_type,\nresource (dict)", ORANGE, fontsize=8, text_color=TEXT_COLOR)
    draw_box(ax, 11.5, 1.25, 3.2, 0.65, "Output: valid (bool),\nerrors, warnings", ORANGE, fontsize=8, text_color=TEXT_COLOR)
    draw_arrow(ax, 8.5, 4.7, 9.9, 3.6)
    ax.text(11.5, 0.5, 'e.g. Patient resource -> valid=True', ha="center",
            fontsize=7, color=SUBTLE_TEXT, fontstyle="italic")

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "tool_ecosystem.png", dpi=180,
                facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)
    print("  Generated: tool_ecosystem.png")


# ============================================================================
# Figure 3: ReAct Loop
# ============================================================================

def generate_react_loop():
    fig, ax = plt.subplots(figsize=(10, 8))
    apply_theme(fig, ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(5, 7.6, "ReAct Agent Loop", ha="center", va="center",
            fontsize=16, color=TEXT_COLOR, fontweight="bold")

    # Main loop nodes (circular layout)
    cx, cy = 5, 4.2
    r = 2.2

    # Thought (top)
    draw_box(ax, cx, cy + r, 2.5, 0.9, "Thought\n(Reasoning)", PURPLE, fontsize=11)

    # Action (right)
    draw_box(ax, cx + r + 0.5, cy, 2.5, 0.9, "Action\n(Tool Call)", ORANGE, fontsize=11)

    # Observation (bottom)
    draw_box(ax, cx, cy - r, 2.5, 0.9, "Observation\n(Tool Result)", TEAL, fontsize=11)

    # Arrows forming the loop
    # Thought -> Action
    ax.annotate(
        "", xy=(cx + r - 0.7, cy + 0.5), xytext=(cx + 1.2, cy + r - 0.4),
        arrowprops=dict(arrowstyle="->", color="white", lw=2,
                        connectionstyle="arc3,rad=-0.2"),
    )
    # Action -> Observation
    ax.annotate(
        "", xy=(cx + 1.2, cy - r + 0.4), xytext=(cx + r - 0.7, cy - 0.5),
        arrowprops=dict(arrowstyle="->", color="white", lw=2,
                        connectionstyle="arc3,rad=-0.2"),
    )
    # Observation -> Thought (loop back)
    ax.annotate(
        "", xy=(cx - 1.2, cy + r - 0.4), xytext=(cx - 1.2, cy - r + 0.4),
        arrowprops=dict(arrowstyle="->", color="white", lw=2,
                        connectionstyle="arc3,rad=-0.4"),
    )

    # Repeat label
    ax.text(cx - 2.8, cy, "Repeat until\ntask complete", ha="center", va="center",
            fontsize=9, color=SUBTLE_TEXT, fontstyle="italic")

    # Final Answer (bottom exit)
    draw_box(ax, cx, cy - r - 1.8, 2.5, 0.9, "Final Answer\n(Structured Output)", RED, fontsize=11)
    ax.annotate(
        "", xy=(cx, cy - r - 1.35), xytext=(cx, cy - r - 0.45),
        arrowprops=dict(arrowstyle="->", color="white", lw=2),
    )

    # Example annotations
    examples = [
        (cx + 0.3, cy + r + 0.7, '"I need to look up ICD-10 for diabetes"', PURPLE),
        (cx + r + 2.3, cy + 0.7, 'icd10_lookup("type 2 diabetes")', ORANGE),
        (cx + 0.3, cy - r - 0.7, '{"code": "E11.9", "found": true}', TEAL),
    ]
    for x, y, text, color in examples:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=7, color=color, fontstyle="italic", alpha=0.8)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "react_loop.png", dpi=180,
                facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)
    print("  Generated: react_loop.png")


# ============================================================================
# Figure 4: Extraction Results Bar Chart
# ============================================================================

def generate_extraction_results():
    fig, ax = plt.subplots(figsize=(10, 6))
    apply_theme(fig, ax)

    categories = ["Medications", "Diagnoses", "Allergies", "Risk Factors"]
    counts = [6, 5, 3, 4]
    sub_counts = [5, 5, 1, 4]  # active meds, validated codes, high-risk, flagged
    sub_labels = ["Active", "ICD-10 Validated", "High-Risk", "Flagged"]

    colors = [BLUE, TEAL, PURPLE, ORANGE]
    sub_colors = [RED, RED, RED, RED]

    x = range(len(categories))
    bar_width = 0.35

    bars1 = ax.bar([i - bar_width / 2 for i in x], counts, bar_width,
                   label="Total Extracted", color=colors, edgecolor="white",
                   linewidth=0.5, alpha=0.9)
    bars2 = ax.bar([i + bar_width / 2 for i in x], sub_counts, bar_width,
                   label="Subset", color=[c + "80" for c in colors],
                   edgecolor="white", linewidth=0.5, alpha=0.7)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=12, color=TEXT_COLOR, fontweight="bold")

    for bar, label in zip(bars2, sub_labels):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{int(bar.get_height())} {label}", ha="center", va="bottom",
                fontsize=8, color=SUBTLE_TEXT)

    ax.set_xlabel("Entity Category", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Clinical Entity Extraction Results", fontsize=14,
                 color=TEXT_COLOR, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, color=TEXT_COLOR)
    ax.set_ylim(0, 8)
    ax.grid(axis="y", color=GRID_COLOR, alpha=0.3)

    # Patient label
    ax.text(0.98, 0.95, "Patient: Maria Santos, 67F\nSource: clinical_note.txt",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=SUBTLE_TEXT, fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=GRID_COLOR, alpha=0.5))

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "extraction_results.png", dpi=180,
                facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)
    print("  Generated: extraction_results.png")


# ============================================================================
# Main
# ============================================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating figures for 12-agentic-fundamentals...")
    generate_function_calling_flow()
    generate_tool_ecosystem()
    generate_react_loop()
    generate_extraction_results()
    print(f"All figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
