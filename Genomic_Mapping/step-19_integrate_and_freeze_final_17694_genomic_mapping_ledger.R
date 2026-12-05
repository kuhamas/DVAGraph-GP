# ============================================================
# STEP 19 — FINAL GENOMIC-MAPPING LEDGER INTEGRATION
#            AND VALIDATION FOR ALL 17,694 MODEL FEATURES
# ============================================================
#
# PROCESS NAME
# Final genomic-mapping ledger integration, mapping-unit
# classification, and consistency validation.
#
# PURPOSE
# 1. Combine the high-confidence physical SNP mappings from
#    Step 14 with the composite component tag-locus mappings
#    produced in Step 18.
# 2. Preserve the distinction between single physical SNPs
#    and composite component DNA-tag loci.
# 3. Classify all 17,694 model features by mapping-unit type.
# 4. Verify that composite features are not assigned artificial
#    single-SNP coordinates.
# 5. Produce the final integrated genomic-mapping ledger and
#    supporting audit tables.
#
# CRITICAL SCIENTIFIC RULE
# Composite component tag loci are NOT converted into single-SNP
# coordinates for the composite model feature.
#
# INPUTS
# - STEP14_FULL_17694_PHYSICAL_MAPPING_LEDGER.csv
# - STEP18_3228_COMPOSITE_FEATURE_TAG_LOCUS_SUMMARY.csv
# - STEP18_COMPOSITE_COMPONENT_OCCURRENCE_MAPPING.csv
#
# EXPECTED INPUT COUNTS
# - 17,694 model features in the Step 14 physical-mapping ledger
# - 3,228 composite features in the Step 18 feature summary
# - 6,456 component occurrences in the Step 18 occurrence table
#
# IMPORTANT
# Replace PROJECT_ROOT with the local project directory.
# This script creates new STEP19 output files. It does not
# overwrite the Step 14 or Step 18 source files.
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 19 — FINAL GENOMIC-MAPPING LEDGER\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT ROOT AND INPUT PATHS
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

STEP14_LEDGER_FILE <- file.path(
  REFERENCE_DIR,
  "STEP14_FULL_17694_PHYSICAL_MAPPING_LEDGER.csv"
)

STEP18_FEATURE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_3228_COMPOSITE_FEATURE_TAG_LOCUS_SUMMARY.csv"
)

STEP18_OCCURRENCE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_COMPOSITE_COMPONENT_OCCURRENCE_MAPPING.csv"
)

if (!dir.exists(REFERENCE_DIR)) {
  stop(
    "Reference directory was not found: ",
    REFERENCE_DIR
  )
}

input_files <- c(
  STEP14_LEDGER_FILE,
  STEP18_FEATURE_FILE,
  STEP18_OCCURRENCE_FILE
)

cat("\nInput-file checks:\n")

for (f in input_files) {
  cat(
    basename(f),
    ":",
    file.exists(f),
    "\n"
  )
}

if (!all(file.exists(input_files))) {
  stop(
    "One or more required Step 14/Step 18 input files are missing. ",
    "Check the filenames and complete the preceding steps first."
  )
}


# ============================================================
# 2. READ INPUT FILES
# ============================================================

ledger14 <- fread(
  STEP14_LEDGER_FILE,
  showProgress = TRUE
)

feature18 <- fread(
  STEP18_FEATURE_FILE,
  showProgress = TRUE
)

occurrence18 <- fread(
  STEP18_OCCURRENCE_FILE,
  showProgress = TRUE
)


# ============================================================
# 3. VALIDATE REQUIRED INPUT COLUMNS
# ============================================================

required_ledger_columns <- c(
  "MarkerID",
  "model_order",
  "Physical_mapping_status",
  "Physical_chr",
  "Physical_bp_1based",
  "Mapping_note"
)

required_feature_columns <- c(
  "MarkerID",
  "model_order",
  "component_count",
  "safe_tag_components",
  "high_confidence_tag_components",
  "high_confidence_chromosomes",
  "high_confidence_tag_loci",
  "composite_tag_mapping_status"
)

required_occurrence_columns <- c(
  "MarkerID",
  "model_order",
  "component_index",
  "component_clone_id",
  "QueryID",
  "high_confidence_tag_locus",
  "accepted_tag_chr",
  "accepted_tag_start_bp",
  "accepted_tag_end_bp",
  "accepted_tag_locus_key",
  "consensus_vs_refseq_chr_match"
)

missing_ledger_columns <- setdiff(
  required_ledger_columns,
  names(ledger14)
)

missing_feature_columns <- setdiff(
  required_feature_columns,
  names(feature18)
)

missing_occurrence_columns <- setdiff(
  required_occurrence_columns,
  names(occurrence18)
)

if (length(missing_ledger_columns) > 0L) {
  stop(
    "Step 14 ledger is missing required columns: ",
    paste(missing_ledger_columns, collapse = ", ")
  )
}

if (length(missing_feature_columns) > 0L) {
  stop(
    "Step 18 feature summary is missing required columns: ",
    paste(missing_feature_columns, collapse = ", ")
  )
}

if (length(missing_occurrence_columns) > 0L) {
  stop(
    "Step 18 occurrence table is missing required columns: ",
    paste(missing_occurrence_columns, collapse = ", ")
  )
}


# ============================================================
# 4. STANDARDIZE IDENTIFIER AND COORDINATE TYPES
# ============================================================

ledger14[
  ,
  MarkerID := as.character(MarkerID)
]

feature18[
  ,
  MarkerID := as.character(MarkerID)
]

occurrence18[
  ,
  MarkerID := as.character(MarkerID)
]

occurrence18[
  ,
  component_clone_id :=
    as.character(component_clone_id)
]

occurrence18[
  ,
  QueryID := as.character(QueryID)
]

ledger14[
  ,
  model_order := as.integer(model_order)
]

feature18[
  ,
  model_order := as.integer(model_order)
]

occurrence18[
  ,
  model_order := as.integer(model_order)
]


# ============================================================
# 5. NORMALIZE EXISTING PHYSICAL COORDINATES
#
# Empty chromosome strings are converted to NA.
# Physical positions are retained as numeric coordinates.
# ============================================================

ledger14[
  ,
  Physical_chr :=
    trimws(as.character(Physical_chr))
]

ledger14[
  is.na(Physical_chr) |
    Physical_chr %in% c(
      "",
      "NA",
      "NaN",
      "NULL"
    ),
  Physical_chr := NA_character_
]

ledger14[
  ,
  Physical_bp_1based :=
    suppressWarnings(
      as.numeric(Physical_bp_1based)
    )
]


# ============================================================
# 6. INPUT COUNT AND IDENTIFIER CHECKS
# ============================================================

EXPECTED_MODEL_FEATURES <- 17694L
EXPECTED_COMPOSITE_FEATURES <- 3228L
EXPECTED_COMPONENT_OCCURRENCES <- 6456L

cat("\n========================================\n")
cat("INPUT SUMMARY\n")
cat("========================================\n")

cat(
  "Step 14 ledger rows:",
  nrow(ledger14),
  "\n"
)

cat(
  "Unique Step 14 MarkerIDs:",
  uniqueN(ledger14$MarkerID),
  "\n"
)

cat(
  "Step 18 composite feature rows:",
  nrow(feature18),
  "\n"
)

cat(
  "Step 18 component occurrence rows:",
  nrow(occurrence18),
  "\n"
)

if (nrow(ledger14) != EXPECTED_MODEL_FEATURES) {
  stop(
    "Expected 17,694 Step 14 ledger rows but found ",
    nrow(ledger14),
    "."
  )
}

if (
  uniqueN(ledger14$MarkerID) !=
    EXPECTED_MODEL_FEATURES
) {
  stop("Step 14 MarkerIDs are not unique.")
}

if (
  anyNA(ledger14$MarkerID) ||
  any(ledger14$MarkerID == "")
) {
  stop("Step 14 ledger contains missing or empty MarkerIDs.")
}

if (anyNA(ledger14$model_order)) {
  stop("Step 14 ledger contains missing model_order values.")
}

if (anyDuplicated(ledger14$model_order)) {
  stop("Step 14 model_order values are not unique.")
}

if (nrow(feature18) != EXPECTED_COMPOSITE_FEATURES) {
  stop(
    "Expected 3,228 Step 18 composite features but found ",
    nrow(feature18),
    "."
  )
}

if (anyDuplicated(feature18[, .(MarkerID, model_order)])) {
  stop(
    "Step 18 feature summary contains duplicated MarkerID/model_order keys."
  )
}

if (uniqueN(feature18$MarkerID) != EXPECTED_COMPOSITE_FEATURES) {
  stop("Step 18 composite feature MarkerIDs are not unique.")
}

if (nrow(occurrence18) != EXPECTED_COMPONENT_OCCURRENCES) {
  stop(
    "Expected 6,456 Step 18 component occurrences but found ",
    nrow(occurrence18),
    "."
  )
}

if (anyNA(occurrence18$component_clone_id)) {
  stop("Step 18 occurrence table contains missing component_clone_id values.")
}


# ============================================================
# 7. VERIFY THAT STEP 18 FEATURES EXIST IN THE STEP 14 LEDGER
# ============================================================

step18_not_in_step14 <- feature18[
  !ledger14,
  on = .(
    MarkerID,
    model_order
  )
]

if (nrow(step18_not_in_step14) > 0L) {
  stop(
    nrow(step18_not_in_step14),
    " Step 18 composite features could not be matched to the Step 14 ledger."
  )
}

cat(
  "Step 18 composite features matched to Step 14:",
  nrow(feature18),
  "/",
  EXPECTED_COMPOSITE_FEATURES,
  "\n"
)


# ============================================================
# 8. PREPARE COMPOSITE FEATURE INFORMATION
# ============================================================

feature_small <- feature18[
  ,
  .(
    MarkerID,
    model_order,

    composite_component_count =
      component_count,

    composite_safe_tag_components =
      safe_tag_components,

    composite_high_conf_tag_components =
      high_confidence_tag_components,

    composite_high_conf_chromosomes =
      high_confidence_chromosomes,

    composite_high_conf_tag_loci =
      high_confidence_tag_loci,

    composite_tag_mapping_status =
      as.character(composite_tag_mapping_status)
  )
]


# ============================================================
# 9. VALIDATE STEP 18 STATUS LABELS
#
# Step 18 uses TWO_OR_MORE_COMPONENTS...
# The earlier source version used TWO_COMPONENTS...
# Both are accepted here to maintain compatibility.
# ============================================================

allowed_composite_statuses <- c(
  "TWO_OR_MORE_COMPONENTS_HIGH_CONFIDENCE_TAG_LOCI",
  "TWO_COMPONENTS_HIGH_CONFIDENCE_TAG_LOCI",
  "ONE_COMPONENT_HIGH_CONFIDENCE_TAG_LOCUS",
  "SAFE_TAG_AVAILABLE_BUT_NO_HIGH_CONFIDENCE_LOCUS",
  "NO_SAFE_COMPONENT_TAG"
)

unknown_statuses <- setdiff(
  unique(
    feature_small$composite_tag_mapping_status
  ),
  allowed_composite_statuses
)

unknown_statuses <- unknown_statuses[
  !is.na(unknown_statuses)
]

if (length(unknown_statuses) > 0L) {
  stop(
    "Unrecognized Step 18 composite mapping status: ",
    paste(unknown_statuses, collapse = "; ")
  )
}

if (anyNA(feature_small$composite_tag_mapping_status)) {
  stop(
    "Step 18 feature summary contains missing composite mapping statuses."
  )
}


# ============================================================
# 10. MERGE COMPOSITE INFORMATION INTO THE FULL LEDGER
# ============================================================

final_ledger <- merge(
  ledger14,
  feature_small,

  by = c(
    "MarkerID",
    "model_order"
  ),

  all.x = TRUE,
  sort = FALSE
)

if (nrow(final_ledger) != EXPECTED_MODEL_FEATURES) {
  stop(
    "Composite merge changed the ledger row count to ",
    nrow(final_ledger),
    "."
  )
}

setorder(
  final_ledger,
  model_order
)


# ============================================================
# 11. IDENTIFY COMPOSITE MODEL FEATURES
# ============================================================

final_ledger[
  ,
  is_composite_feature :=
    !is.na(composite_tag_mapping_status)
]

composite_count <- sum(
  final_ledger$is_composite_feature,
  na.rm = TRUE
)

cat("\nComposite features detected:", composite_count, "\n")

if (composite_count != EXPECTED_COMPOSITE_FEATURES) {
  stop(
    "Expected exactly 3,228 composite model features but detected ",
    composite_count,
    "."
  )
}


# ============================================================
# 12. PRESERVE HIGH-CONFIDENCE SINGLE-SNP FEATURES
#
# A composite feature must never be classified as a
# high-confidence single physical SNP.
# ============================================================

final_ledger[
  ,
  high_confidence_single_SNP :=
    !is_composite_feature &
    Physical_mapping_status ==
      "HIGH_CONFIDENCE_PHYSICAL_SNP"
]

final_ledger[
  is.na(high_confidence_single_SNP),
  high_confidence_single_SNP := FALSE
]

cat(
  "High-confidence single-SNP features:",
  sum(final_ledger$high_confidence_single_SNP),
  "\n"
)


# ============================================================
# 13. DEFINE HIGH-CONFIDENCE COMPOSITE TAG-LOCUS STATUS
# ============================================================

final_ledger[
  ,
  high_confidence_composite_tag_locus :=
    is_composite_feature &
    !is.na(composite_high_conf_tag_components) &
    composite_high_conf_tag_components > 0
]

final_ledger[
  is.na(high_confidence_composite_tag_locus),
  high_confidence_composite_tag_locus := FALSE
]


# ============================================================
# 14. UPDATE COMPOSITE MAPPING STATUS
#
# These labels describe component TAG LOCI.
# They do not assign a single physical SNP coordinate
# to the composite model feature.
# ============================================================

two_or_more_statuses <- c(
  "TWO_OR_MORE_COMPONENTS_HIGH_CONFIDENCE_TAG_LOCI",
  "TWO_COMPONENTS_HIGH_CONFIDENCE_TAG_LOCI"
)

final_ledger[
  is_composite_feature &
    composite_tag_mapping_status %in% two_or_more_statuses,
  Physical_mapping_status :=
    "COMPOSITE_TWO_OR_MORE_EXACT_UNIQUE_TAG_LOCI"
]

final_ledger[
  is_composite_feature &
    composite_tag_mapping_status ==
      "ONE_COMPONENT_HIGH_CONFIDENCE_TAG_LOCUS",
  Physical_mapping_status :=
    "COMPOSITE_ONE_EXACT_UNIQUE_TAG_LOCUS"
]

final_ledger[
  is_composite_feature &
    composite_tag_mapping_status ==
      "SAFE_TAG_AVAILABLE_BUT_NO_HIGH_CONFIDENCE_LOCUS",
  Physical_mapping_status :=
    "COMPOSITE_SAFE_TAG_NO_EXACT_UNIQUE_LOCUS"
]

final_ledger[
  is_composite_feature &
    composite_tag_mapping_status ==
      "NO_SAFE_COMPONENT_TAG",
  Physical_mapping_status :=
    "COMPOSITE_NO_SAFE_COMPONENT_TAG"
]


# ============================================================
# 15. DEFINE MAPPING-UNIT TYPE
# ============================================================

final_ledger[
  ,
  Mapping_unit_type :=
    fifelse(
      high_confidence_single_SNP,
      "SINGLE_PHYSICAL_SNP",

      fifelse(
        high_confidence_composite_tag_locus,
        "COMPOSITE_COMPONENT_TAG_LOCUS",

        fifelse(
          is_composite_feature,
          "COMPOSITE_FEATURE_UNRESOLVED_OR_PARTIAL",
          "SINGLE_MARKER_UNRESOLVED"
        )
      )
    )
]


# ============================================================
# 16. GENOMIC INTERPRETATION READINESS
#
# This is an evidence-readiness flag. For composite features,
# readiness is based on component tag-locus evidence, not on
# a single physical SNP coordinate for the composite feature.
# ============================================================

final_ledger[
  ,
  genomic_interpretation_ready :=
    high_confidence_single_SNP |
    high_confidence_composite_tag_locus
]


# ============================================================
# 17. UPDATE COMPOSITE MAPPING NOTES
# ============================================================

final_ledger[
  is_composite_feature &
    high_confidence_composite_tag_locus == TRUE,
  Mapping_note :=
    paste0(
      "Composite model feature. ",
      "One or more component DNA tags have unique perfect ",
      "full-length IWGSC RefSeq v1.0 genomic tag loci. ",
      "These are component tag loci and are not interpreted ",
      "as a single physical SNP coordinate for the model feature."
    )
]

final_ledger[
  is_composite_feature &
    high_confidence_composite_tag_locus == FALSE,
  Mapping_note :=
    paste0(
      "Composite model feature. ",
      "No exact-unique component tag locus was accepted ",
      "under the predefined conservative mapping criteria."
    )
]


# ============================================================
# 18. CRITICAL COMPOSITE SINGLE-SNP COORDINATE SAFETY CHECK
#
# Composite features must not carry single-SNP coordinates
# in Physical_chr or Physical_bp_1based.
# ============================================================

bad_composite_single_bp <- final_ledger[
  is_composite_feature == TRUE &
    (
      (
        !is.na(Physical_chr) &
          nzchar(trimws(Physical_chr))
      ) |
        !is.na(Physical_bp_1based)
    )
]

cat("\n========================================\n")
cat("COMPOSITE SINGLE-SNP COORDINATE SAFETY CHECK\n")
cat("========================================\n")

cat(
  "Composite features carrying single-SNP coordinates:",
  nrow(bad_composite_single_bp),
  "\n"
)

if (nrow(bad_composite_single_bp) > 0L) {

  cat("\nFirst problematic composite records:\n")

  print(
    bad_composite_single_bp[
      1:min(20L, .N),
      .(
        MarkerID,
        Physical_chr,
        Physical_bp_1based,
        Physical_mapping_status,
        composite_tag_mapping_status
      )
    ]
  )

  stop(
    "Physical SNP coordinates remain in composite features. ",
    "Review these records before freezing the final ledger."
  )
}

cat("Composite single-SNP coordinate safety check: PASSED\n")


# ============================================================
# 19. HIGH-CONFIDENCE COMPOSITE TAG-LOCUS OCCURRENCES
# ============================================================

composite_exact_occurrences <- occurrence18[
  high_confidence_tag_locus == TRUE,
  .(
    MarkerID,
    model_order,

    component_index,
    component_clone_id,

    QueryID,

    accepted_tag_chr,
    accepted_tag_start_bp,
    accepted_tag_end_bp,
    accepted_tag_locus_key,

    consensus_vs_refseq_chr_match
  )
]

cat("\n========================================\n")
cat("HIGH-CONFIDENCE COMPOSITE TAG LOCI\n")
cat("========================================\n")

cat(
  "High-confidence composite tag-locus occurrences:",
  nrow(composite_exact_occurrences),
  "\n"
)


# ============================================================
# 20. UNIQUE HIGH-CONFIDENCE COMPONENT-CLONE TAG LOCI
# ============================================================

composite_unique_tag_loci <- unique(
  composite_exact_occurrences[
    ,
    .(
      component_clone_id,

      QueryID,

      accepted_tag_chr,
      accepted_tag_start_bp,
      accepted_tag_end_bp,

      accepted_tag_locus_key
    )
  ]
)

cat(
  "Unique high-confidence component tag loci:",
  nrow(composite_unique_tag_loci),
  "\n"
)


# ============================================================
# 21. VERIFY ONE ACCEPTED LOCUS PER COMPONENT CLONE
# ============================================================

clone_locus_check <- composite_unique_tag_loci[
  ,
  .(
    accepted_loci =
      uniqueN(accepted_tag_locus_key)
  ),
  by = component_clone_id
]

bad_clone_loci <- clone_locus_check[
  accepted_loci != 1L
]

cat(
  "Component clone IDs with more than one accepted locus:",
  nrow(bad_clone_loci),
  "\n"
)

if (nrow(bad_clone_loci) > 0L) {

  print(bad_clone_loci)

  stop(
    "A component clone has more than one accepted exact-unique tag locus."
  )
}


# ============================================================
# 22. VERIFY HIGH-CONFIDENCE SINGLE-SNP COORDINATES
# ============================================================

bad_high_confidence_snps <- final_ledger[
  high_confidence_single_SNP == TRUE &
    (
      is.na(Physical_chr) |
        is.na(Physical_bp_1based)
    )
]

if (nrow(bad_high_confidence_snps) > 0L) {
  stop(
    nrow(bad_high_confidence_snps),
    " high-confidence single-SNP features lack a chromosome ",
    "or 1-based physical coordinate."
  )
}


# ============================================================
# 23. RESTORE ORIGINAL MODEL ORDER
# ============================================================

setorder(
  final_ledger,
  model_order
)


# ============================================================
# 24. FINAL ACCOUNTING
# ============================================================

single_snp_ready <- sum(
  final_ledger$high_confidence_single_SNP,
  na.rm = TRUE
)

composite_ready <- sum(
  final_ledger$high_confidence_composite_tag_locus,
  na.rm = TRUE
)

total_ready <- sum(
  final_ledger$genomic_interpretation_ready,
  na.rm = TRUE
)

cat("\n========================================\n")
cat("STEP 19 FINAL ACCOUNTING\n")
cat("========================================\n")

cat(
  "Total model features:",
  nrow(final_ledger),
  "\n"
)

cat(
  "High-confidence single-SNP features:",
  single_snp_ready,
  "\n"
)

cat(
  "Composite features with at least one high-confidence tag locus:",
  composite_ready,
  "\n"
)

cat(
  "Total features ready for genomic interpretation:",
  total_ready,
  "\n"
)

cat(
  "Overall interpretation-ready percentage:",
  round(
    100 * total_ready / nrow(final_ledger),
    2
  ),
  "%\n"
)


# ============================================================
# 25. FINAL PHYSICAL-MAPPING STATUS DISTRIBUTION
# ============================================================

cat("\n========================================\n")
cat("FINAL MAPPING STATUS DISTRIBUTION\n")
cat("========================================\n")

final_status_counts <- final_ledger[
  ,
  .N,
  by = Physical_mapping_status
][
  order(-N)
]

print(final_status_counts)


# ============================================================
# 26. MAPPING-UNIT DISTRIBUTION
# ============================================================

cat("\n========================================\n")
cat("MAPPING UNIT DISTRIBUTION\n")
cat("========================================\n")

mapping_unit_counts <- final_ledger[
  ,
  .N,
  by = Mapping_unit_type
][
  order(-N)
]

print(mapping_unit_counts)


# ============================================================
# 27. FINAL CONSISTENCY CHECKS
# ============================================================

cat("\n========================================\n")
cat("FINAL CONSISTENCY CHECKS\n")
cat("========================================\n")

cat(
  "Ledger rows:",
  nrow(final_ledger),
  "\n"
)

cat(
  "Unique MarkerIDs:",
  uniqueN(final_ledger$MarkerID),
  "\n"
)

cat(
  "Composite features:",
  sum(final_ledger$is_composite_feature),
  "\n"
)

cat(
  "High-confidence physical SNP features:",
  sum(final_ledger$high_confidence_single_SNP),
  "\n"
)

cat(
  "Composite interpretation-ready features:",
  sum(final_ledger$high_confidence_composite_tag_locus),
  "\n"
)

if (nrow(final_ledger) != EXPECTED_MODEL_FEATURES) {
  stop("Final ledger does not contain exactly 17,694 rows.")
}

if (uniqueN(final_ledger$MarkerID) != EXPECTED_MODEL_FEATURES) {
  stop("Final ledger MarkerIDs are not unique.")
}

if (anyDuplicated(final_ledger$model_order)) {
  stop("Final ledger model_order values are not unique.")
}

if (
  sum(final_ledger$is_composite_feature) !=
    EXPECTED_COMPOSITE_FEATURES
) {
  stop("Final ledger does not contain exactly 3,228 composite features.")
}


# ============================================================
# 28. SAVE FINAL STEP 19 OUTPUTS
# ============================================================

FINAL_LEDGER_FILE <- file.path(
  REFERENCE_DIR,
  "STEP19_FINAL_17694_GENOMIC_MAPPING_LEDGER.csv"
)

COMPOSITE_OCCURRENCE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP19_COMPOSITE_EXACT_UNIQUE_TAG_LOCUS_OCCURRENCES.csv"
)

COMPOSITE_UNIQUE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP19_COMPOSITE_UNIQUE_HIGH_CONFIDENCE_TAG_LOCI.csv"
)

STATUS_FILE <- file.path(
  REFERENCE_DIR,
  "STEP19_FINAL_MAPPING_STATUS_COUNTS.csv"
)

MAPPING_UNIT_FILE <- file.path(
  REFERENCE_DIR,
  "STEP19_MAPPING_UNIT_COUNTS.csv"
)

fwrite(
  final_ledger,
  FINAL_LEDGER_FILE
)

fwrite(
  composite_exact_occurrences,
  COMPOSITE_OCCURRENCE_FILE
)

fwrite(
  composite_unique_tag_loci,
  COMPOSITE_UNIQUE_FILE
)

fwrite(
  final_status_counts,
  STATUS_FILE
)

fwrite(
  mapping_unit_counts,
  MAPPING_UNIT_FILE
)


# ============================================================
# 29. VERIFY SAVED OUTPUT FILES
# ============================================================

output_files <- c(
  FINAL_LEDGER_FILE,
  COMPOSITE_OCCURRENCE_FILE,
  COMPOSITE_UNIQUE_FILE,
  STATUS_FILE,
  MAPPING_UNIT_FILE
)

cat("\n========================================\n")
cat("STEP 19 SAVED-FILE CHECK\n")
cat("========================================\n")

for (f in output_files) {
  cat(
    basename(f),
    ":",
    file.exists(f),
    "\n"
  )
}

if (!all(file.exists(output_files))) {
  stop("One or more Step 19 output files were not created.")
}

cat("\nFinal ledger:\n")
cat(FINAL_LEDGER_FILE, "\n")

cat("\n========================================\n")
cat("STEP 19 FINISHED\n")
cat("========================================\n")
