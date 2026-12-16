
import pandas as pd
import matplotlib.pyplot as plt

# Each point: model name, budget used (%), validation score,
# experiment group, short label for the graph.
points = [
    ("A + baseline SFT", 68.77, 14.88, "Pretraining", "A"),
    ("B + baseline SFT", 68.77, 13.10, "Pretraining", "B"),
    ("C seed 1 + baseline SFT", 68.77, 16.81, "Pretraining", "C1"),
    ("C seed 2 + baseline SFT", 68.77, 14.60, "Pretraining", "C2"),
    ("D seed 1 + baseline SFT", 68.77, 18.55, "Pretraining", "D1"),
    ("D seed 2 + baseline SFT", 68.77, 20.52, "Pretraining", "D2"),
    ("E seed 1 + baseline SFT", 68.77, 21.97, "Pretraining", "E1"),
    ("E seed 2 + baseline SFT", 68.77, 23.25, "Pretraining", "E2"),

    ("SFT no chat", 68.04, 18.54, "SFT variants", "no-chat"),
    ("SFT baseline", 68.77, 21.76, "SFT variants", "base"),
    ("SFT MBPP x16", 68.78, 23.06, "SFT variants", "MBPPx16"),
    ("SFT code-heavy", 68.77, 22.93, "SFT variants", "code"),
    ("SFT math-heavy", 68.84, 22.16, "SFT variants", "math"),
    ("SFT larger TinyGSM", 69.27, 24.30, "SFT variants", "TinyGSM+"),
    ("SFT balanced", 69.76, 23.08, "SFT variants", "balanced"),
    ("SFT big-all", 70.55, 33.63, "SFT variants", "big-all"),
    ("SFT all GSM8K x8", 70.69, 34.43, "SFT variants", "all-GSM"),

    ("Final full SFT best", 72.79, 40.93, "Final recipe", "best 40.93"),
    ("Submitted seed 42", 72.79, 39.20, "Final recipe", "submitted 39.20"),
]

df = pd.DataFrame(
    points,
    columns=["model", "budget_used_pct", "score", "group", "label"]
)

# Export the data to CSV so it can also be opened in Excel.
excel_data = df[["model", "budget_used_pct", "score", "group"]].copy()
excel_data["error_low"] = 0.0
excel_data["error_high"] = 0.0

# Eight-run summary supplied for the final recipe.
excel_data.loc[len(excel_data)] = [
    "Final full SFT: 8-run mean",
    72.79, 39.1, "8-run mean", 1.3, 1.3
]

excel_data.to_csv("progression_score_budget_data.csv", index=False)

# Create the scatter plot.
fig, ax = plt.subplots(figsize=(12, 7))

colors = {
    "Course baseline": "C0",
    "Pretraining": "C1",
    "SFT variants": "C2",
    "Final recipe": "C3"
}

markers = {
    "Course baseline": "P",
    "Pretraining": "o",
    "SFT variants": "s",
    "Final recipe": "*"
}

# Plot the experiment groups.
for group in ["Pretraining", "SFT variants", "Final recipe"]:
    subset = df[df.group == group]

    # Small horizontal offsets separate points with similar budgets.
    offsets = [-0.045, -0.032, -0.019, -0.006,
                0.006, 0.019, 0.032, 0.045]

    x_values = []
    for j, (_, row) in enumerate(subset.iterrows()):
        x = row.budget_used_pct

        if group == "Pretraining" and x == 68.77:
            x += offsets[j % len(offsets)]

        x_values.append(x)

    size = 190 if group == "Final recipe" else 85

    ax.scatter(
        x_values,
        subset.score,
        marker=markers[group],
        s=size,
        alpha=0.88,
        color=colors[group],
        label=group
    )

    # Add short labels next to each point.
    for x, (_, row) in zip(x_values, subset.iterrows()):
        ax.annotate(
            row.label,
            (x, row.score),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.5
        )

# Add the eight-run mean and standard deviation.
ax.errorbar(
    72.79,
    39.1,
    yerr=1.3,
    fmt="D",
    capsize=5,
    markersize=7,
    color="C4",
    label="8-run mean ± 1.3"
)

ax.annotate(
    "8-run mean 39.1 ± 1.3",
    (72.79, 39.1),
    xytext=(-155, -26),
    textcoords="offset points",
    fontsize=9
)

# Formatting.
ax.set_xlabel("Total training budget used (%)")
ax.set_ylabel("Final score (638-problem validation set)")
ax.set_title("Validation score versus compute budget")

ax.set_xlim(67.8, 73.45)
ax.set_ylim(8, 45)

ax.grid(True, alpha=0.25)
ax.legend(frameon=False, loc="upper left")

fig.tight_layout()

# Save the figure.
fig.savefig(
    "progression_score_budget_figure.png",
    dpi=220,
    bbox_inches="tight"
)

plt.show()
