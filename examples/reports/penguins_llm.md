# Data quality report: penguins.parquet

349 rows, 8 columns. 8 rules: 4 passed, 4 failed, 0 errors.

## Rules

| # | Rule | Column | Parameters | Outcome | Violating rows | Message |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | allowed_values | species | values=Adelie, Gentoo, Chinstrap | passed | 0 (0.00%) | — |
| 2 | allowed_values | island | values=Biscoe, Dream, Torgersen | **failed** | 5 (1.43%) | — |
| 3 | range | bill_length_mm | min=32.1, max=59.6 | passed | 0 (0.00%) | — |
| 4 | range | bill_depth_mm | min=13.1, max=21.5 | passed | 0 (0.00%) | — |
| 5 | range | flipper_length_mm | min=172, max=231 | **failed** | 5 (1.43%) | — |
| 6 | range | body_mass_g | min=2700, max=6300 | **failed** | 5 (1.43%) | — |
| 7 | allowed_values | sex | values=male, female | **failed** | 5 (1.43%) | — |
| 8 | range | year | min=2007, max=2009 | passed | 0 (0.00%) | — |

## Examples of violating rows

### 2. allowed_values on island

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Adelie | Atlantis | 36.0 | 18.5 | 186 | 3100 | female | 2007 |
| 145 | Adelie | biscoe | 39.0 | 18.7 | 185 | 3650 | male | 2009 |
| 163 | Gentoo | Torgersen Island | 49.0 | 16.1 | 216 | 5550 | male | 2007 |
| 172 | Gentoo | Atlantis | 50.2 | 14.3 | 218 | 5700 | male | 2007 |
| 182 | Gentoo | biscoe | 47.3 | 15.3 | 222 | 5250 | male | 2007 |

### 5. range on flipper_length_mm

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Adelie | Torgersen | 39.1 | 18.7 | -190 | 3750 | male | 2007 |
| 143 | Adelie | Dream | 40.7 | 17.0 | 2100 | 3725 | male | 2009 |
| 255 | Gentoo | Biscoe | 49.1 | 15.0 | -190 | 5500 | male | 2009 |
| 282 | Chinstrap | Dream | 46.1 | 18.2 | 2100 | 3250 | female | 2007 |
| 295 | Chinstrap | Dream | 49.2 | 18.2 | -190 | 4400 | male | 2007 |

### 6. range on body_mass_g

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 56 | Adelie | Biscoe | 39.0 | 17.5 | 186 | 0 | female | 2008 |
| 161 | Gentoo | Biscoe | 46.8 | 15.4 | 215 | -4200 | male | 2007 |
| 201 | Gentoo | Biscoe | 45.2 | 15.8 | 215 | 42000 | male | 2008 |
| 299 | Chinstrap | Dream | 50.6 | 19.4 | 193 | 0 | male | 2007 |
| 323 | Chinstrap | Dream | 49.0 | 19.6 | 212 | -4200 | male | 2009 |

### 7. allowed_values on sex

| row | species | island | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex | year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 46 | Adelie | Dream | 41.1 | 19.0 | 182 | 3425 | M | 2007 |
| 53 | Adelie | Biscoe | 42.0 | 19.5 | 200 | 4050 | unknown | 2008 |
| 114 | Adelie | Biscoe | 39.6 | 20.7 | 191 | 3900 | M | 2009 |
| 261 | Gentoo | Biscoe | 48.1 | 15.1 | 209 | 5500 | unknown | 2009 |
| 335 | Chinstrap | Dream | 45.6 | 19.4 | 194 | 3525 | M | 2009 |

## Explanations

_Written by an LLM from the rules and the example rows; check them before acting._

### 2. allowed_values on island: 5 (1.43%) violating rows

- **What:** Some penguins are recorded on islands like 'Atlantis', 'biscoe', or 'Torgersen Island', which do not match the expected values of 'Biscoe', 'Dream', or 'Torgersen'.
- **Likely cause:** Data entry inconsistencies, such as typos (e.g., 'biscoe' vs 'Biscoe'), extra words (e.g., 'Torgersen Island'), or fictional names ('Atlantis') were introduced during data collection or cleaning.
- **Suggestion:** Standardize the island names by trimming whitespace and removing suffixes like 'Island', then update the rule to include valid variations or correct the source data.

### 5. range on flipper_length_mm: 5 (1.43%) violating rows

- **What:** Flipper lengths are sometimes negative (e.g., -190) or extremely large (e.g., 2100), which fall outside the expected range of 172 to 231.
- **Likely cause:** Data corruption or erroneous entries occurred, possibly due to sensor errors, unit conversion mistakes, or manual input errors where negative signs were misplaced or values were swapped.
- **Suggestion:** Investigate the source of these outliers; if they represent valid but rare measurements, adjust the rule's range. Otherwise, clean the data by replacing impossible values with nulls or correcting them based on species averages.

### 6. range on body_mass_g: 5 (1.43%) violating rows

- **What:** Body mass values include zeros and negative numbers (e.g., -4200) or excessively high figures (e.g., 42000), violating the expected range of 2700 to 6300.
- **Likely cause:** Data quality issues such as missing values being recorded as zero, sign errors leading to negative masses, or unit mismatches causing inflated numbers likely caused the violations.
- **Suggestion:** Review how missing data is handled and ensure mass values are positive; consider imputing plausible values for zeros/negatives or adjusting the rule if extreme values are valid.

### 7. allowed_values on sex: 5 (1.43%) violating rows

- **What:** The 'sex' column contains values like 'M' and 'unknown', which are not in the allowed list of 'male' and 'female'.
- **Likely cause:** Inconsistent data entry practices, where some records use single-letter codes ('M') or placeholder text ('unknown') instead of the standardized full words.
- **Suggestion:** Update the rule to accept 'M' as an alias for 'male', or clean the data by mapping 'M' to 'male' and handling 'unknown' separately if it represents missing information.
