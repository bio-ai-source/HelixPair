"""Compare the workbook's two atlas reference tables with their regenerated CSVs."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    sheets = {
        "Reference comparison": "atlas_reference_comparison.csv",
        "Reference comparison pairs": "atlas_reference_comparison_pairs.csv",
    }
    for sheet, name in sheets.items():
        csv_rows = pd.read_csv(ROOT / "data/binding" / name)
        excel_rows = pd.read_excel(ROOT / "Supplementary_Data_2.xlsx", sheet_name=sheet)
        # Excel imports columns mixing booleans and empty cells as numeric 0/1.
        for col in ("v1_held_both_gates", "v2_held_both_gates", "held_witness"):
            if col in csv_rows:
                csv_rows[col] = csv_rows[col].astype("boolean")
                excel_rows[col] = excel_rows[col].astype("boolean")
        pd.testing.assert_frame_equal(csv_rows, excel_rows, check_dtype=False,
                                      check_exact=False, rtol=1e-12, atol=1e-13)
        print(f"{sheet}: matched {len(csv_rows)} rows and {len(csv_rows.columns)} columns")


if __name__ == "__main__":
    main()
