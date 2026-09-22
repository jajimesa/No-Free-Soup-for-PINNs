import csv
import os

from configuration import file_names as fnames
from configuration.experiments import QUALITY


# Routes and files definitions...

INPUT_CSV = fnames.quality_csv(fnames.INGREDIENTS_ROOT)
OUTPUT_TEX = fnames.results_table_tex(QUALITY)

ARCH_SIZE_NAMES = {"1": "narrow", "2": "standard", "3": "wide", "4": "overparametrised"}


def escape_underscores(text):
    return text.replace("_", "\\_")


def format_scientific(value, sig_figs=3):
    if value == 0:
        return "0"
    exponent = 0
    mantissa = value
    while abs(mantissa) >= 10:
        mantissa /= 10
        exponent += 1
    while abs(mantissa) < 1:
        mantissa *= 10
        exponent -= 1
    mantissa = round(mantissa, sig_figs - 1)
    if abs(mantissa) >= 10:
        mantissa /= 10
        exponent += 1
    return f"{mantissa:.{sig_figs - 1}f} \\times 10^{{{exponent}}}"


rows = []
with open(INPUT_CSV, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)
    for row in reader:
        rows.append(row)

problems = []
rows_by_problem = {}
for row in rows:
    problem = row["problem"]
    if problem not in rows_by_problem:
        problems.append(problem)
        rows_by_problem[problem] = []
    rows_by_problem[problem].append(row)

base_names = []
for problem in problems:
    base_name = problem[:-3] if problem.endswith("_hc") else problem
    if base_name not in base_names:
        base_names.append(base_name)

grouped_problems = []
for base_name in base_names:
    if base_name in rows_by_problem:
        grouped_problems.append(base_name)
    hc_name = base_name + "_hc"
    if hc_name in rows_by_problem:
        grouped_problems.append(hc_name)
problems = grouped_problems

for problem in problems:
    rows_by_problem[problem].sort(key=lambda row: row["arch"][1:])

lines = []
lines.append("\\begin{table}")
lines.append("\\centering")
lines.append("\\begin{tabular}{lllc}")
lines.append("\\toprule")
lines.append("Problem & Architecture & Label & Median $e_{L2}$ [IQR] \\\\")
lines.append("\\midrule")

for problem_index, problem in enumerate(problems):
    problem_rows = rows_by_problem[problem]
    n_rows = len(problem_rows)
    for row_index, row in enumerate(problem_rows):
        arch_label = row["arch"]
        size_name = ARCH_SIZE_NAMES[arch_label[1:]]
        median = float(row["l2_median"])
        q1, q3 = float(row["l2_q1"]), float(row["l2_q3"])
        spread = f"${format_scientific(median)}$ $[{format_scientific(q1)},\\, {format_scientific(q3)}]$"
        arch_str = f"\\texttt{{{escape_underscores(size_name)}}}"
        label_str = f"\\texttt{{{escape_underscores(arch_label)}}}"
        if row_index == 0:
            problem_str = f"\\multirow{{{n_rows}}}{{*}}{{\\texttt{{{escape_underscores(problem)}}}}}"
        else:
            problem_str = ""
        lines.append(f"{problem_str} & {arch_str} & {label_str} & {spread} \\\\")
    if problem_index < len(problems) - 1:
        lines.append("\\cmidrule{1-4}")

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\label{tab:quality_by_arch}")
lines.append("\\end{table}")

os.makedirs(os.path.dirname(OUTPUT_TEX), exist_ok=True)
with open(OUTPUT_TEX, "w", encoding="utf-8") as tex_file:
    for line in lines:
        tex_file.write(line + "\n")

print(f"[TABLE] Wrote {len(problems)} problems x up to 3 architectures -> {OUTPUT_TEX}")
