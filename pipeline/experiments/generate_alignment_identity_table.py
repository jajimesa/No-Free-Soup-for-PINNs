import csv
import os

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import (
    ALIGNMENT_IDENTITY, ALIGNMENT_IDENTITY_SIGN_VS_GIT, ALIGNMENT_IDENTITY_SUMMARY,
)


# Routes and files definitions...

INPUT_CSV = fnames.results_data_csv(ALIGNMENT_IDENTITY_SUMMARY)
TABLE_TEX = fnames.results_table_tex(ALIGNMENT_IDENTITY)
SIGN_VS_GIT_TEX = fnames.results_table_tex(ALIGNMENT_IDENTITY_SIGN_VS_GIT)

METHOD_ORDER = (regimes.SOUP_REGIME_GITREBASIN, regimes.SOUP_REGIME_SIGNREBASIN)

# Default captions
TABLE_CAPTION = (
    "Each exact cell pools 36 configurations $\\times$ 2 ranking criteria $\\times$ 7 non-anchor "
    "seeds $=$ 504 recovered transformations. Each barrier-proxy cell covers the 36 anchor pairs, "
    "one per configuration."
)
SIGN_VS_GIT_CAPTION = (
    "Median sign flips is computed over the 504 recovered transformations of the cell. The "
    "remaining columns are per anchor pair: one per configuration, 36 per regime, minus the pairs "
    "excluded because $B \\leq 0$ under either method, where the log ratio is undefined."
)


# Helpers...

def escape_underscores(text):
    return text.replace("_", "\\_")


def monospaced(text):
    return f"\\texttt{{{escape_underscores(text)}}}"


def format_percent(value):
    return f"${float(value):.1f}$\\%"


def format_fraction(value):
    return f"${float(value):.3f}$"


def format_count(value):
    """Counts share a column with the blocks that leave them empty, so they arrive as floats."""
    return str(int(float(value)))


def write_tex(lines, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as tex_file:
        for line in lines:
            tex_file.write(line + "\n")


def regime_cell(training_regime):
    return f"\\multirow{{2}}{{*}}{{{monospaced(training_regime)}}}"


rows_by_key = {}
with open(INPUT_CSV, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)
    for row in reader:
        key = (row["grouping"], row["training_regime"], row["soup_regime"], row["matching_type"])
        rows_by_key[key] = row


# Table 1: identity rate, exact against the barrier proxy
#────────────────────────────────────────────────────────────────────────────────────────────────

lines = []
lines.append("\\begin{table}")
lines.append("\\centering")
lines.append("\\begin{tabular}{llcccccc}")
lines.append("\\toprule")
lines.append(
    " &  & \\multicolumn{2}{c}{Identity (exact)} & \\multicolumn{2}{c}{Identity (barrier proxy)} "
    "& \\multicolumn{2}{c}{Median units fixed} \\\\"
)
lines.append("\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}")
lines.append("Regime & Matching & Git & Sign & Git & Sign & Git & Sign \\\\")
lines.append("\\midrule")

n_table_rows = 0
for regime_index, training_regime in enumerate(regimes.TRAINING_REGIME_ORDER):
    for matching_index, matching_type in enumerate(regimes.MATCHING_TYPE_ORDER):
        cells = []
        for column, formatter in (
            ("pct_identity_direct", format_percent),
            ("pct_acts_as_identity_proxy", format_percent),
            ("median_frac_units_fixed", format_fraction),
        ):
            for soup_regime in METHOD_ORDER:
                row = rows_by_key.get(("identity_rate", training_regime, soup_regime, matching_type))
                cells.append(formatter(row[column]) if row else "")

        label = regime_cell(training_regime) if matching_index == 0 else ""
        lines.append(f"{label} & {monospaced(matching_type)} & " + " & ".join(cells) + " \\\\")
        n_table_rows += 1

    if regime_index < len(regimes.TRAINING_REGIME_ORDER) - 1:
        lines.append("\\cmidrule{1-8}")

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append(f"\\caption{{{TABLE_CAPTION}}}")
lines.append("\\label{tab:alignment_identity}")
lines.append("\\end{table}")

write_tex(lines, TABLE_TEX)
print(f"[TABLE] Wrote {n_table_rows} rows -> {TABLE_TEX}")


# Table 2: Sign Re-Basin against Git Re-Basin, paired
#────────────────────────────────────────────────────────────────────────────────────────────────

lines = []
lines.append("\\begin{table}")
lines.append("\\centering")
lines.append("\\begin{tabular}{llcrrrrr}")
lines.append("\\toprule")
lines.append(
    " &  & \\multicolumn{1}{c}{Per transform} & \\multicolumn{5}{c}{Per anchor pair} \\\\"
)
lines.append("\\cmidrule(lr){3-3} \\cmidrule(lr){4-8}")
lines.append(
    "Regime & Matching & Median sign flips & Pairs & Sign wins & Median gain (dec.) & "
    "Exact ties & Excluded \\\\"
)
lines.append("\\midrule")

n_sign_rows = 0
for regime_index, training_regime in enumerate(regimes.TRAINING_REGIME_ORDER):
    for matching_index, matching_type in enumerate(regimes.MATCHING_TYPE_ORDER):
        paired = rows_by_key.get(("sign_vs_git", training_regime, "", matching_type))
        flips = rows_by_key.get(
            ("identity_rate", training_regime, regimes.SOUP_REGIME_SIGNREBASIN, matching_type)
        )
        if paired is None:
            continue

        cells = [
            format_fraction(flips["median_frac_signs_flipped"]) if flips else "",
            format_count(paired["n_pairs"]),
            format_percent(paired["pct_sign_wins"]),
            format_fraction(paired["median_delta_decades"]),
            format_count(paired["n_exact_ties"]),
            format_count(paired["n_excluded_nonpositive"]),
        ]

        label = regime_cell(training_regime) if matching_index == 0 else ""
        lines.append(f"{label} & {monospaced(matching_type)} & " + " & ".join(cells) + " \\\\")
        n_sign_rows += 1

    if regime_index < len(regimes.TRAINING_REGIME_ORDER) - 1:
        lines.append("\\cmidrule{1-8}")

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append(f"\\caption{{{SIGN_VS_GIT_CAPTION}}}")
lines.append("\\label{tab:alignment_identity_sign_vs_git}")
lines.append("\\end{table}")

write_tex(lines, SIGN_VS_GIT_TEX)
print(f"[TABLE] Wrote {n_sign_rows} rows -> {SIGN_VS_GIT_TEX}")
