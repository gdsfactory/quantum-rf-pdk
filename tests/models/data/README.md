# Model Reference Data

This directory contains reference data for validating qpdk's models: mostly S-parameter data generated from
[Qucs-S](https://ra3xdh.github.io/) simulations, plus digitized device data described in the last section.

## Overview

The data files contain frequency-domain S-parameters exported from Qucs-S circuit simulations. Each file corresponds to
a specific component or test case, and the S-parameters are stored in a format with real and imaginary parts in separate
columns.

## File Format

All CSV files follow a consistent format:

```csv
frequency,"r S[i,j]","i S[i,j]", ...
1000000000.0,0.00145942,0.037644, ...
```

- **`frequency`**: Frequency points in $`\text{Hz}`$
- **`r S[i,j]`**: Real part of S-parameter $`S_{ij}`$
- **`i S[i,j]`**: Imaginary part of S-parameter $`S_{ij}`$

## Data Files

### Primary Test Data

These files are actively used in the test suite (`test_compare_to_qucs.py`).

### Supporting Files

- **`dut.sch`**: Example Qucs-S schematic file showing the circuit setup used to generate reference data
- **`merge_csvs.py`**: Python script to merge multiple single-parameter CSV files into a combined file

## Generating New Reference Data

To generate new reference data:

1. Create or modify a circuit in Qucs-S
1. Add an S-parameter simulation (`.SP` component)
1. Run the simulation
1. Export S-parameter data as CSV from the data display
1. Ensure the CSV follows the format described above
1. Add corresponding test class in `test_compare_to_qucs.py`

## Notes

- Only S-parameters where `i >= j` (lower triangular) are typically needed due to reciprocity

## Digitized JoFET Device Data (approximate)

`jofet_arxiv2401_05089_tg2_digitized.csv` holds the normal-state resistance and critical current of the graphene JoFET
device TG#2 (W = 20 µm, L = 350 nm, 42 mK) versus top-gate voltage. The values were digitized from the vector figures of
arXiv:2401.05089v3 (Generalov et al., published as Appl. Phys. Lett. 125, 012602 (2024), doi:10.1063/5.0203515): Fig. 2b
for $`R_\text{n}`$ and Fig. 3c for $`I_\text{c}`$, 97 points each. **They are approximate.** $`I_\text{c}`$ is a
switching current read on a bias grid of about 12.5 nA, and $`R_\text{n}`$ includes the contacts.

Columns: `figure`, `panel`, `quantity` (`Rn_ohm` in Ω or `Ic_A` in A), `vg_V` (gate voltage in V), `value`, and
`unc_value` (digitization uncertainty of `value`, same unit). `test_jofet.py` uses the file for a trend check of
`qpdk.models.jofet`.
