# Data quality report: penguins.parquet

349 rows, 8 columns. 17 rules: 8 passed, 9 failed, 0 errors.

## Rules

| # | Rule | Column | Parameters | Outcome | Violating rows | Message |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | row_count | — | min=100 | passed | — | 349 rows |
| 2 | not_null | species | max_null_pct=0.0 | **failed** | 5 (1.43%) | 1.43% nulls, at most 0.0% allowed |
| 3 | allowed_values | species | values=Adelie, Gentoo, Chinstrap | passed | 0 (0.00%) | — |
| 4 | not_null | island | max_null_pct=0.0 | passed | 0 (0.00%) | 0.00% nulls, at most 0.0% allowed |
| 5 | allowed_values | island | values=Biscoe, Dream, Torgersen | **failed** | 5 (1.43%) | — |
| 6 | not_null | bill_length_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) | 0.57% nulls, at most 0.0% allowed |
| 7 | range | bill_length_mm | min=32.0, max=60.0 | passed | 0 (0.00%) | — |
| 8 | not_null | bill_depth_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) | 0.57% nulls, at most 0.0% allowed |
| 9 | range | bill_depth_mm | min=13.0, max=22.0 | passed | 0 (0.00%) | — |
| 10 | not_null | flipper_length_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) | 0.57% nulls, at most 0.0% allowed |
| 11 | range | flipper_length_mm | min=170, max=235 | **failed** | 5 (1.43%) | — |
| 12 | not_null | body_mass_g | max_null_pct=0.0 | **failed** | 2 (0.57%) | 0.57% nulls, at most 0.0% allowed |
| 13 | range | body_mass_g | min=2500, max=6500 | **failed** | 5 (1.43%) | — |
| 14 | not_null | sex | max_null_pct=5.0 | passed | 11 (3.15%) | 3.15% nulls, at most 5.0% allowed |
| 15 | allowed_values | sex | values=male, female | **failed** | 5 (1.43%) | — |
| 16 | not_null | year | max_null_pct=0.0 | passed | 0 (0.00%) | 0.00% nulls, at most 0.0% allowed |
| 17 | range | year | min=2007, max=2009 | passed | 0 (0.00%) | — |

## Examples of violating rows

### 2. not_null on species

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 108 | null | Biscoe | 38.1 | 17.0 | 181 | 3175 | female | 2009 |
| 240 | null | Biscoe | 47.5 | 14.0 | 212 | 4875 | female | 2009 |
| 272 | null | Biscoe | 46.8 | 14.3 | 215 | 4850 | female | 2009 |
| 276 | null | Dream | 46.5 | 17.9 | 192 | 3500 | female | 2007 |
| 336 | null | Dream | 51.9 | 19.5 | 206 | 3950 | male | 2009 |

### 5. allowed_values on island

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Adelie | Atlantis | 36.0 | 18.5 | 186 | 3100 | female | 2007 |
| 145 | Adelie | biscoe | 39.0 | 18.7 | 185 | 3650 | male | 2009 |
| 163 | Gentoo | Torgersen Island | 49.0 | 16.1 | 216 | 5550 | male | 2007 |
| 172 | Gentoo | Atlantis | 50.2 | 14.3 | 218 | 5700 | male | 2007 |
| 182 | Gentoo | biscoe | 47.3 | 15.3 | 222 | 5250 | male | 2007 |

### 6. not_null on bill_length_mm

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | Adelie | Torgersen | null | null | null | null | null | 2007 |
| 271 | Gentoo | Biscoe | null | null | null | null | null | 2009 |

### 8. not_null on bill_depth_mm

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | Adelie | Torgersen | null | null | null | null | null | 2007 |
| 271 | Gentoo | Biscoe | null | null | null | null | null | 2009 |

### 10. not_null on flipper_length_mm

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | Adelie | Torgersen | null | null | null | null | null | 2007 |
| 271 | Gentoo | Biscoe | null | null | null | null | null | 2009 |

### 11. range on flipper_length_mm

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Adelie | Torgersen | 39.1 | 18.7 | -190 | 3750 | male | 2007 |
| 143 | Adelie | Dream | 40.7 | 17.0 | 2100 | 3725 | male | 2009 |
| 255 | Gentoo | Biscoe | 49.1 | 15.0 | -190 | 5500 | male | 2009 |
| 282 | Chinstrap | Dream | 46.1 | 18.2 | 2100 | 3250 | female | 2007 |
| 295 | Chinstrap | Dream | 49.2 | 18.2 | -190 | 4400 | male | 2007 |

### 12. not_null on body_mass_g

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | Adelie | Torgersen | null | null | null | null | null | 2007 |
| 271 | Gentoo | Biscoe | null | null | null | null | null | 2009 |

### 13. range on body_mass_g

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 56 | Adelie | Biscoe | 39.0 | 17.5 | 186 | 0 | female | 2008 |
| 161 | Gentoo | Biscoe | 46.8 | 15.4 | 215 | -4200 | male | 2007 |
| 201 | Gentoo | Biscoe | 45.2 | 15.8 | 215 | 42000 | male | 2008 |
| 299 | Chinstrap | Dream | 50.6 | 19.4 | 193 | 0 | male | 2007 |
| 323 | Chinstrap | Dream | 49.0 | 19.6 | 212 | -4200 | male | 2009 |

### 15. allowed_values on sex

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 46 | Adelie | Dream | 41.1 | 19.0 | 182 | 3425 | M | 2007 |
| 53 | Adelie | Biscoe | 42.0 | 19.5 | 200 | 4050 | unknown | 2008 |
| 114 | Adelie | Biscoe | 39.6 | 20.7 | 191 | 3900 | M | 2009 |
| 261 | Gentoo | Biscoe | 48.1 | 15.1 | 209 | 5500 | unknown | 2009 |
| 335 | Chinstrap | Dream | 45.6 | 19.4 | 194 | 3525 | M | 2009 |

## Explanations

_Written by an LLM from the rules and the example rows; check them before acting._

### 2. not_null on species: 5 (1.43%) violating rows

- **What:** The species column is null in 5 rows (1.43%), while the rule requires zero nulls. The affected rows still have valid measurements and sex, so only the species label is missing.
- **Likely cause:** Probably a data-entry or processing error where the species field was not recorded for these individuals, possibly because they were not identified to species in the field.
- **Suggestion:** Investigate whether the species can be inferred from the other measurements (e.g., bill dimensions and body mass) and fill in the missing values, or remove these rows if they cannot be reliably classified.

### 5. allowed_values on island: 5 (1.43%) violating rows

- **What:** The island column contains values not in the allowed list: 'Atlantis' (a fabricated island name), 'biscoe' (lowercase instead of 'Biscoe'), and 'Torgersen Island' (extra words instead of just 'Torgersen').
- **Likely cause:** Probably a mix of data-entry errors: inconsistent capitalization, verbose naming, and possibly a placeholder or test value ('Atlantis') injected during data processing.
- **Suggestion:** Fix the data by normalizing 'biscoe' to 'Biscoe' and 'Torgersen Island' to 'Torgersen', and investigate the 'Atlantis' entries to determine whether they are valid or should be corrected or removed.

### 6. not_null on bill_length_mm: 2 (0.57%) violating rows

- **What:** The bill_length_mm column is null in 2 rows, and in both examples all other measurement columns (bill_depth_mm, flipper_length_mm, body_mass_g) and sex are also null, leaving only species, island, and year.
- **Likely cause:** These are probably rows where the penguin was observed but not measured, possibly a placeholder record or an incomplete data collection entry.
- **Suggestion:** Remove these rows since they carry no usable measurement data, or allow a small percentage of nulls in the rule if such incomplete records are expected and harmless.

### 8. not_null on bill_depth_mm: 2 (0.57%) violating rows

- **What:** The bill_depth_mm column is null in the same 2 rows as bill_length_mm, and all other measurements and sex are also null in those rows.
- **Likely cause:** These are the same incomplete observation rows flagged for bill_length_mm; the entire measurement block is missing.
- **Suggestion:** Remove these rows or consolidate the not_null checks for all measurement columns into a single rule that flags rows with any null measurement.

### 10. not_null on flipper_length_mm: 2 (0.57%) violating rows

- **What:** The flipper_length_mm column is null in the same 2 rows where all other measurements are also null.
- **Likely cause:** Same incomplete observation rows as the other measurement columns; no measurements were taken for these individuals.
- **Suggestion:** Remove these rows or treat them together with the other measurement-column null violations as a single data-quality issue.

### 11. range on flipper_length_mm: 5 (1.43%) violating rows

- **What:** The flipper_length_mm column has values of -190 and 2100, which fall far outside the expected range of 170–235 mm. The value -190 appears to be a sign error, and 2100 looks like a unit or decimal-place mistake.
- **Likely cause:** The -190 values are probably a negation error (the true value may be 190), and the 2100 values are possibly a decimal-point shift (the true value may be 210 mm).
- **Suggestion:** Correct the -190 values to 190 and the 2100 values to 210, or investigate the data pipeline for systematic sign and scaling errors that may affect more rows.

### 12. not_null on body_mass_g: 2 (0.57%) violating rows

- **What:** The body_mass_g column is null in the same 2 rows where all other measurements are null, consistent with incomplete observation records.
- **Likely cause:** Same incomplete observation rows flagged for the other measurement columns.
- **Suggestion:** Remove these rows or handle them as part of a consolidated rule for incomplete records.

### 13. range on body_mass_g: 5 (1.43%) violating rows

- **What:** The body_mass_g column contains values of 0, -4200, and 42000, all outside the expected range of 2500–6500 grams. The value 0 may represent a missing measurement, -4200 looks like a sign error, and 42000 appears to be a decimal-place error.
- **Likely cause:** The 0 values are probably placeholders for missing data, -4200 is likely a sign error (true value 4200), and 42000 is possibly a unit error (true value 4200 grams).
- **Suggestion:** Correct the sign error (-4200 → 4200) and the scaling error (42000 → 4200), and decide whether 0 should be treated as missing and replaced with null or removed.

### 15. allowed_values on sex: 5 (1.43%) violating rows

- **What:** The sex column contains values 'M' and 'unknown' instead of the expected 'male' or 'female'. 'M' is likely an abbreviation for male, and 'unknown' indicates the sex could not be determined.
- **Likely cause:** Probably inconsistent data entry where some records used abbreviated codes ('M') instead of full labels, and 'unknown' was used when sex identification was not possible in the field.
- **Suggestion:** Map 'M' to 'male' to standardize the values. For 'unknown', either expand the allowed values list to include it or remove those rows if sex is required for analysis.
