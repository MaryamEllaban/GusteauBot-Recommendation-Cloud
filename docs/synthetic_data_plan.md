# Synthetic User Dataset Plan and Production Data Record

## 1. Purpose

Synthetic user profiles and ratings are used for development,
testing, and evaluation of the recommendation algorithms.

Synthetic records are not real customer data and must never be
presented as real customer activity.

## 2. Initial Generation Plan

The initial generation plan specified:

- Target users: 100
- Random seed: 20261210
- Ratings per generated user: 15-30 distinct menu items
- Rating scale: 1 to 5
- Unrated items remain missing, not zero.

The initial target describes the generation plan. It does not
represent the final production database size.

## 3. Production Dataset Record

The latest documented production database inventory, dated
2026-12-12, recorded:

- Synthetic users: 1,000
- Total ratings: 22,491
- Menu items: 134
- Distinct users represented in ratings: 1,000
- Distinct rated menu items: 134

These are production inventory figures, not the initial generation
target. Recheck the database before describing them as current totals.

Synthetic users must remain distinguishable from non-synthetic
accounts through the database synthetic-data flag.

## 4. Demographic and Preference Design

The initial 100-user generation plan specified the following
demographic distributions.

### Age Distribution

| Age Group | Count |
|---|---:|
| 18-25 | 20 |
| 26-35 | 20 |
| 36-45 | 20 |
| 46-55 | 20 |
| 56+ | 20 |

### Gender Distribution

| Gender | Count |
|---|---:|
| Female | 48 |
| Male | 48 |
| Undisclosed | 4 |

Gender must not determine food preferences.

### Dietary Distribution

| Dietary Profile | Count |
|---|---:|
| Omnivore | 55 |
| Vegetarian | 20 |
| Vegan | 8 |
| Pescatarian | 12 |
| Flexible / Other | 5 |

### Cuisine Preferences

Cuisine preferences are multi-label:

- Egyptian
- Middle Eastern
- Italian
- Asian
- American
- Mediterranean
- Other

Users may prefer multiple cuisines.

### Budget Distribution

| Budget Level | Count |
|---|---:|
| Budget | 30 |
| Medium | 50 |
| High | 20 |

Budget values are generated in EGP and should remain consistent
with the menu price range.

The distributions above describe the initial 100-user plan.
They should not be assumed to describe the final 1,000 production
users unless independently verified.

## 5. Rating Design

- Ratings use a 1-to-5-star scale.
- Each initially planned user rates 15-30 distinct menu items.
- Ratings should vary between users and items.
- Unrated items remain missing, not zero.
- Avoid deterministic ratings based only on demographic attributes.
- Aim for broad coverage across menu items.

## 6. Reproducibility

The initial generation plan uses random seed 20261210.

The seed supports reproducibility of the generation process when
the same generator version and inputs are used.

## 7. Data Integrity and Privacy

- Set users.is_synthetic = TRUE for every generated user.
- Use synthetic usernames and reserved .test email addresses.
- Generate secure random password hashes.
- Never store plaintext passwords.
- Preserve non-synthetic users and their data.
- Make the generator safe to run repeatedly.
- Evaluate synthetic data separately from real customer data.
- Do not publish credentials, private user information, or
  production database backups.

## 8. Menu Catalog Provenance

The menu catalog was transcribed from the user-supplied document:

- Document: Jewel Menu.pdf
- Restaurant / venue shown on the cover: Golden Jewel Ismailia
  Hotel & Resort
- Document length: 21 pages
- Menu content transcribed from pages 3-21.
- Project catalog files:
  - datasets/raw/menu_catalog.csv
  - datasets/raw/menu_catalog.json
- The source_page field records the page used for each item.
- A public URL and publication date were not established from
  the supplied document.

Menu spellings were transcribed as printed. Some entries contain
notes requesting verification with the restaurant. Menu metadata
should not be treated as independently verified.

## 9. Known Limitations

- Menu items do not yet have verified cuisine labels.
- Cuisine-based item matching requires a separate metadata step.
- Structured ingredient and allergen metadata is not verified.
- Dietary preferences alone cannot guarantee dietary safety.
- Synthetic interaction data does not establish real customer
  satisfaction or real-world recommendation performance.

## 10. Evaluation Data

Evaluation reports include ranking metrics such as Precision@K,
Recall@K, and NDCG@K, as well as rating prediction metrics such
as MAE and RMSE.

The H2 hybrid ranking results and rating-prediction comparison
results are separate evaluation tasks and must be reported
separately.

The documented H2 evaluation uses five folds and reports
Precision@3, Recall@3, and NDCG@3.

The rating-prediction comparison uses 2,283 test ratings.
These test-set counts must not be confused with the total number
of production database ratings.
