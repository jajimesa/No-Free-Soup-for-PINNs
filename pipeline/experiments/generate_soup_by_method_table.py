import csv
import os

from configuration import file_names as fnames
from configuration import regimes
from configuration.experiments import SOUP_BY_METHOD, SOUP_BY_METHOD_SUMMARY
from pipeline.experiments.soup_by_method import METHOD_ORDER


# Routes and files definitions...

INPUT_CSV = fnames.results_data_csv(SOUP_BY_METHOD_SUMMARY)
OUTPUT_TEX = fnames.results_table_tex(SOUP_BY_METHOD)

METHOD_LABELS = {
    regimes.SOUP_REGIME_NAIVE: "naive",
    regimes.SOUP_REGIME_GITREBASIN: "git-rebasin",
    regimes.SOUP_REGIME_SIGNREBASIN: "sign-rebasin",
    regimes.SOUP_REGIME_ENSEMBLE: "ensemble",
}

# Helpers...

def format_value(value):
    """Rounds before signing, so a -0.004 prints as 0.00 and not as -0.00."""
    value = round(float(value), 2) + 0.0
    return f"{value:.2f}"


def format_cell(row):
    median = format_value(row["y_median"])
    q1, q3 = format_value(row["y_q1"]), format_value(row["y_q3"])
    return f"${median}$ {{\\scriptsize$[{q1},\\,{q3}]$}} & ${int(row['n_improved'])}$"


def method_cells(soup_regime, matching_type, previous_regime):
    label = f"\\texttt{{{METHOD_LABELS[soup_regime]}}}" if soup_regime != previous_regime else ""
    matching = matching_type if matching_type else "--"
    return f"{label} & {matching}"


rows_by_key = {}
with open(INPUT_CSV, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)
    for row in reader:
        rows_by_key[(row["training_regime"], row["soup_regime"], row["matching_type"])] = row

lines = []
lines.append("\\begin{table}[t]")
lines.append(f"\\caption{{{TABLE_CAPTION}}}")
lines.append("\\label{tab:soup_by_method}")
lines.append("\\centering")
lines.append("\\footnotesize")
lines.append("\\setlength{\\tabcolsep}{3pt}")
lines.append("\\begin{tabular}{llcccccc}")
lines.append("\\toprule")
lines.append(
    " & & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{\\texttt{{{training_regime}}}}}"
        for training_regime in regimes.TRAINING_REGIME_ORDER
    ) + " \\\\"
)
lines.append("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}")
lines.append("Method & Matching & Mdn. [IQR] & $n$ & Mdn. [IQR] & $n$ & Mdn. [IQR] & $n$ \\\\")
lines.append("\\midrule")

n_table_rows = 0
previous_regime = None
for soup_regime, matching_type in METHOD_ORDER:
    if soup_regime == regimes.SOUP_REGIME_ENSEMBLE:
        lines.append("\\midrule\\midrule")

    cells = []
    for training_regime in regimes.TRAINING_REGIME_ORDER:
        row = rows_by_key.get((training_regime, soup_regime, matching_type))
        cells.append(format_cell(row) if row else " & ")

    lines.append(method_cells(soup_regime, matching_type, previous_regime) + " & " + " & ".join(cells) + " \\\\")
    previous_regime = soup_regime
    n_table_rows += 1

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\end{table}")

os.makedirs(os.path.dirname(OUTPUT_TEX), exist_ok=True)
with open(OUTPUT_TEX, "w", encoding="utf-8") as tex_file:
    for line in lines:
        tex_file.write(line + "\n")

print(f"[TABLE] Wrote {n_table_rows} rows -> {OUTPUT_TEX}")
