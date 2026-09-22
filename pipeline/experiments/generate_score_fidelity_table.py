import csv
import math
import os

from configuration import file_names as fnames
from configuration.experiments import SCORE_FIDELITY, SCORE_FIDELITY_SUMMARY


# Routes and files definitions...

INPUT_CSV = fnames.results_data_csv(SCORE_FIDELITY_SUMMARY)
OUTPUT_TEX = fnames.results_table_tex(SCORE_FIDELITY)

P_VALUE_FLOOR = 1e-10

BLOCK_HEADINGS = {
    "training_regime": "By training regime",
    "constraint": "By constraint",
}

SKIPPED_GROUPINGS = ("diagnostic",)


def escape_underscores(text):
    return text.replace("_", "\\_")


def format_p_value(value):
    if value < P_VALUE_FLOOR:
        exponent = int(round(abs(math.log10(P_VALUE_FLOOR))))
        return f"$<10^{{-{exponent}}}$"
    return f"${value:.3f}$"


def format_tau(value):
    return f"${value:.3f}$"


def format_interval(low, high):
    return f"$[{low:.3f},\\, {high:.3f}]$"


def table_row(row):
    group = escape_underscores(row["group"])
    if row["grouping"] == "all":
        label = "All"
    else:
        label = f"\\texttt{{{group}}}"

    tau = format_tau(float(row["kendall_tau"]))
    interval = format_interval(float(row["ci_low"]), float(row["ci_high"]))
    p_value = format_p_value(float(row["p_value"]))
    median = float(row["tau_median"])
    q1, q3 = float(row["tau_q1"]), float(row["tau_q3"])
    spread = f"${median:.3f}$ $[{q1:.3f},\\, {q3:.3f}]$"
    significant = f"{row['n_significant_blocks']}/{row['n_blocks']}"

    return (
        f"{label} & {row['n_blocks']} & {row['n_ingredients']} & {tau} & {interval} & "
        f"{p_value} & {spread} & {significant} \\\\"
    )


rows = []
with open(INPUT_CSV, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)
    for row in reader:
        if row["grouping"] in SKIPPED_GROUPINGS:
            continue
        rows.append(row)

groupings = []
rows_by_grouping = {}
for row in rows:
    grouping = row["grouping"]
    if grouping not in rows_by_grouping:
        groupings.append(grouping)
        rows_by_grouping[grouping] = []
    rows_by_grouping[grouping].append(row)

lines = []
lines.append("\\begin{table}")
lines.append("\\centering")
lines.append("\\begin{tabular}{lrrcccrc}")
lines.append("\\toprule")
lines.append(
    "Subset & Cfg. & Ingr. & $\\tau$ & 95\\% CI & $p$ & "
    "Median $\\tau$ [IQR] & $p<0.05$ \\\\"
)
lines.append("\\midrule")

for grouping_index, grouping in enumerate(groupings):
    if grouping in BLOCK_HEADINGS:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{BLOCK_HEADINGS[grouping]}}}}} \\\\")
    for row in rows_by_grouping[grouping]:
        lines.append(table_row(row))
    if grouping_index < len(groupings) - 1:
        lines.append("\\midrule")

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\label{tab:score_fidelity}")
lines.append("\\end{table}")

os.makedirs(os.path.dirname(OUTPUT_TEX), exist_ok=True)
with open(OUTPUT_TEX, "w", encoding="utf-8") as tex_file:
    for line in lines:
        tex_file.write(line + "\n")

print(f"[TABLE] Wrote {len(rows)} subset rows -> {OUTPUT_TEX}")
