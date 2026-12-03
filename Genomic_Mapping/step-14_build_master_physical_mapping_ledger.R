# ============================================================
# STEP 14 — BUILD THE MASTER PHYSICAL-MAPPING LEDGER
#            FOR ALL 17,694 DVAGraph-GP MODEL MARKERS
# ============================================================
#
# PURPOSE
# Integrate the independently supported physical-mapping evidence
# from MOESM6 and the two RefSeq BLAST batches into one marker-level
# ledger covering all 17,694 model-input features.
#
# MAPPING EVIDENCE HIERARCHY
# 1. Exact full-MarkerID matches in MOESM6.
# 2. Exact-unique RefSeq BLAST mappings from the first batch.
# 3. Non-exact first-batch BLAST mappings independently validated
#    against the 25 unique MOESM6 sequence anchors.
# 4. Exact-unique RefSeq BLAST mappings from the second batch.
# 5. Non-exact second-batch BLAST mappings independently validated
#    against the 240 unique MOESM6 sequence anchors.
#
# Composite markers are not automatically assigned a single SNP
# coordinate. They remain separately flagged unless supported by
# the dedicated composite-marker workflow.
#
# IMPORTANT
# This script integrates mapping evidence; it does not perform
# sequence alignment or gene annotation.
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 14 — MASTER PHYSICAL-MAPPING LEDGER\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT PATHS AND INPUT FILES
#
# Replace "yourpath" with the local project directory.
# The reference directory should contain the input files below.
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

MASTER_FILE <- file.path(
  REFERENCE_DIR,
  "DVAGraphGP_MODEL_MARKER_MASTER_INVENTORY.csv"
)

# First BLAST batch: 503 raw-DArTseq sequences
STEP5_BLAST_SUMMARY_FILE <- file.path(
  REFERENCE_DIR,
  "STEP5_503_BLAST_QUERY_SUMMARY.csv"
)

STEP7_ANCHOR_VALIDATION_FILE <- file.path(
  REFERENCE_DIR,
  "STEP7_25_SEQUENCE_ANCHOR_COORDINATE_VALIDATION.csv"
)

# Second BLAST batch: consensus-map-recovered sequences
STEP12_BLAST_SUMMARY_FILE <- file.path(
  REFERENCE_DIR,
  "STEP12_2085_BLAST_QUERY_SUMMARY.csv"
)

STEP13_ANCHOR_VALIDATION_FILE <- file.path(
  REFERENCE_DIR,
  "STEP13_240_MOESM6_SEQUENCE_ANCHOR_VALIDATION.csv"
)

# Optional output from the composite-marker review in Step 9.
# If the Step 9 output uses a different filename, update this path.
COMPOSITE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP9_COMPOSITE_MARKERS_DO_NOT_AUTOMAP.csv"
)

EXPECTED_MARKER_COUNT <- 17694L


# ============================================================
# 2. CHECK REQUIRED INPUT FILES
# ============================================================

required_files <- c(
  MASTER_FILE,
  STEP5_BLAST_SUMMARY_FILE,
  STEP7_ANCHOR_VALIDATION_FILE,
  STEP12_BLAST_SUMMARY_FILE,
  STEP13_ANCHOR_VALIDATION_FILE
)

missing_files <- required_files[
  !file.exists(required_files)
]

if (length(missing_files) > 0) {
  stop(
    "Required input file(s) not found:\n",
    paste(missing_files, collapse = "\n"),
    "\nCheck the filenames and the preceding workflow steps."
  )
}

cat(
  "Master inventory exists:",
  file.exists(MASTER_FILE),
  "\n"
)

cat(
  "Step 5 BLAST summary exists:",
  file.exists(STEP5_BLAST_SUMMARY_FILE),
  "\n"
)

cat(
  "Step 7 anchor validation exists:",
  file.exists(STEP7_ANCHOR_VALIDATION_FILE),
  "\n"
)

cat(
  "Step 12 BLAST summary exists:",
  file.exists(STEP12_BLAST_SUMMARY_FILE),
  "\n"
)

cat(
  "Step 13 anchor validation exists:",
  file.exists(STEP13_ANCHOR_VALIDATION_FILE),
  "\n"
)

cat(
  "Optional Step 9 composite-marker file exists:",
  file.exists(COMPOSITE_FILE),
  "\n"
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

normalize_chr <- function(x) {

  x <- trimws(
    as.character(x)
  )

  x <- sub(
    "^chr",
    "",
    x,
    ignore.case = TRUE
  )

  gsub(
    "\\s+",
    "",
    x
  )
}


check_columns <- function(data, required, object_name) {

  missing <- setdiff(
    required,
    names(data)
  )

  if (length(missing) > 0) {
    stop(
      object_name,
      " is missing required column(s): ",
      paste(missing, collapse = ", ")
    )
  }
}


check_unique_marker_ids <- function(data, object_name) {

  if (anyNA(data$MarkerID) ||
      any(trimws(as.character(data$MarkerID)) == "")) {
    stop(
      object_name,
      " contains missing or empty MarkerID values."
    )
  }

  duplicated_ids <- data[
    ,
    .N,
    by = MarkerID
  ][N > 1]

  if (nrow(duplicated_ids) > 0) {
    stop(
      object_name,
      " contains duplicated MarkerID values. ",
      "Resolve duplicates before building the ledger. ",
      "Number of duplicated IDs: ",
      nrow(duplicated_ids)
    )
  }
}


make_blast_mapping <- function(
    blast_summary,
    selected_ids,
    source_name,
    mapping_note
) {

  selected <- blast_summary[
    MarkerID %in% selected_ids,
    .(
      MarkerID,
      Physical_chr = normalize_chr(best_chr),
      Physical_bp_1based = suppressWarnings(
        as.numeric(best_snp_bp)
      )
    )
  ]

  if (nrow(selected) != length(unique(selected_ids))) {
    stop(
      source_name,
      ": selected validation IDs do not have a one-to-one ",
      "match in the corresponding BLAST summary."
    )
  }

  if (anyNA(selected$Physical_chr) ||
      any(selected$Physical_chr == "") ||
      anyNA(selected$Physical_bp_1based)) {
    stop(
      source_name,
      ": one or more accepted mappings lack a chromosome ",
      "or reconstructed physical SNP coordinate."
    )
  }

  selected[
    ,
    `:=`(
      Physical_mapping_status =
        "HIGH_CONFIDENCE_PHYSICAL_SNP",

      Mapping_source =
        source_name,

      Mapping_confidence =
        "HIGH",

      Mapping_note =
        mapping_note
    )
  ]

  selected
}


# ============================================================
# 4. LOAD AND VALIDATE THE MASTER MARKER INVENTORY
# ============================================================

master_M <- fread(
  MASTER_FILE,
  showProgress = TRUE
)

check_columns(
  master_M,
  c(
    "MarkerID",
    "model_order",
    "has_exact_MOESM6",
    "MOESM6_Chr",
    "MOESM6_Position_original"
  ),
  "Master marker inventory"
)

master_M[
  ,
  MarkerID := trimws(as.character(MarkerID))
]

check_unique_marker_ids(
  master_M,
  "Master marker inventory"
)

cat(
  "\nMaster markers:",
  nrow(master_M),
  "\n"
)

if (nrow(master_M) != EXPECTED_MARKER_COUNT) {
  stop(
    "Expected ",
    EXPECTED_MARKER_COUNT,
    " model markers but found ",
    nrow(master_M),
    "."
  )
}

if (anyDuplicated(master_M$model_order)) {
  stop(
    "The master inventory contains duplicated model_order values."
  )
}

setorder(
  master_M,
  model_order
)


# Convert the exact-MOESM6 flag safely to logical.
if (!is.logical(master_M$has_exact_MOESM6)) {
  master_M[
    ,
    has_exact_MOESM6 :=
      as.logical(as.character(has_exact_MOESM6))
  ]
}

if (anyNA(master_M$has_exact_MOESM6)) {
  stop(
    "The has_exact_MOESM6 column contains values that ",
    "cannot be interpreted as TRUE or FALSE."
  )
}


# ============================================================
# 5. INITIALIZE THE COMPLETE 17,694-MARKER LEDGER
# ============================================================

ledger <- master_M[
  ,
  .(
    MarkerID,
    model_order
  )
]

ledger[
  ,
  `:=`(
    Physical_mapping_status =
      "UNRESOLVED",

    Physical_chr =
      NA_character_,

    Physical_bp_1based =
      NA_real_,

    Mapping_source =
      NA_character_,

    Mapping_confidence =
      NA_character_,

    Mapping_note =
      NA_character_
  )
]


# ============================================================
# 6. SOURCE 1 — EXACT MOESM6 FULL-MARKERID MAPPINGS
#
# Retain the published MOESM6 position separately in the
# source inventory. The physical coordinate convention used
# in the preceding validation is:
#
# FASTA-compatible 1-based bp = MOESM6 Position + 1
# ============================================================

exact_moesm6 <- master_M[
  has_exact_MOESM6 == TRUE,
  .(
    MarkerID,

    Physical_chr =
      normalize_chr(MOESM6_Chr),

    MOESM6_Position_original =
      suppressWarnings(
        as.numeric(MOESM6_Position_original)
      )
  )
]

if (anyNA(exact_moesm6$Physical_chr) ||
    any(exact_moesm6$Physical_chr == "") ||
    anyNA(exact_moesm6$MOESM6_Position_original)) {
  stop(
    "Some records flagged as exact MOESM6 mappings lack ",
    "a chromosome or published physical position."
  )
}

exact_moesm6[
  ,
  Physical_bp_1based :=
    MOESM6_Position_original + 1
]

exact_moesm6[
  ,
  `:=`(
    Physical_mapping_status =
      "HIGH_CONFIDENCE_PHYSICAL_SNP",

    Mapping_source =
      "EXACT_MOESM6_ID",

    Mapping_confidence =
      "HIGH",

    Mapping_note =
      paste0(
        "Exact full MarkerID match in MOESM6; ",
        "FASTA-compatible 1-based physical coordinate ",
        "calculated as published MOESM6 Position + 1."
      )
  )
]

exact_moesm6[
  ,
  MOESM6_Position_original := NULL
]

cat(
  "\nExact MOESM6 mappings:",
  nrow(exact_moesm6),
  "\n"
)


# ============================================================
# 7. LOAD AND VALIDATE FIRST-BATCH BLAST EVIDENCE
# ============================================================

blast1 <- fread(
  STEP5_BLAST_SUMMARY_FILE,
  showProgress = TRUE
)

validation1 <- fread(
  STEP7_ANCHOR_VALIDATION_FILE,
  showProgress = TRUE
)

check_columns(
  blast1,
  c(
    "MarkerID",
    "mapping_class_initial",
    "best_chr",
    "best_snp_bp"
  ),
  "Step 5 BLAST summary"
)

check_columns(
  validation1,
  c(
    "MarkerID",
    "mapping_class_initial",
    "full_locus_validation"
  ),
  "Step 7 anchor validation"
)

check_unique_marker_ids(
  blast1,
  "Step 5 BLAST summary"
)

check_unique_marker_ids(
  validation1,
  "Step 7 anchor validation"
)


# ============================================================
# 8. FIRST BATCH — EXACT-UNIQUE REFSEQ MAPPINGS
# ============================================================

batch1_exact_ids <- blast1[
  mapping_class_initial ==
    "EXACT_UNIQUE_REFSEQ_MATCH",
  unique(MarkerID)
]

batch1_exact <- make_blast_mapping(
  blast_summary = blast1,
  selected_ids = batch1_exact_ids,
  source_name = "RAW_DARTSEQ_BLAST_EXACT_UNIQUE",
  mapping_note = paste0(
    "Unique full-length perfect RefSeq alignment; ",
    "100% identity and 100% query coverage, as classified ",
    "by the preceding BLAST analysis."
  )
)

cat(
  "First-batch exact-unique mappings:",
  nrow(batch1_exact),
  "\n"
)


# ============================================================
# 9. FIRST BATCH — NON-EXACT BUT INDEPENDENTLY VALIDATED
#
# Accept a non-exact mapping only when Step 7 confirms both
# chromosome and physical-coordinate concordance against
# the unique MOESM6 sequence anchor.
# ============================================================

validated_nonexact1_ids <- validation1[
  mapping_class_initial ==
    "NONEXACT_REQUIRES_CONFIDENCE_REVIEW" &
    full_locus_validation == TRUE,
  unique(MarkerID)
]

batch1_nonexact_valid <- make_blast_mapping(
  blast_summary = blast1,
  selected_ids = validated_nonexact1_ids,
  source_name = "RAW_DARTSEQ_BLAST_NONEXACT_MOESM6_VALIDATED",
  mapping_note = paste0(
    "Non-exact RefSeq alignment accepted only after ",
    "independent unique MOESM6 sequence-anchor validation ",
    "confirmed chromosome and physical-locus concordance."
  )
)

cat(
  "First-batch independently validated non-exact mappings:",
  nrow(batch1_nonexact_valid),
  "\n"
)


# ============================================================
# 10. LOAD AND VALIDATE SECOND-BATCH BLAST EVIDENCE
# ============================================================

blast2 <- fread(
  STEP12_BLAST_SUMMARY_FILE,
  showProgress = TRUE
)

validation2 <- fread(
  STEP13_ANCHOR_VALIDATION_FILE,
  showProgress = TRUE
)

check_columns(
  blast2,
  c(
    "MarkerID",
    "mapping_class_initial",
    "best_chr",
    "best_snp_bp"
  ),
  "Step 12 BLAST summary"
)

check_columns(
  validation2,
  c(
    "MarkerID",
    "mapping_class_initial",
    "full_locus_validation"
  ),
  "Step 13 anchor validation"
)

check_unique_marker_ids(
  blast2,
  "Step 12 BLAST summary"
)

check_unique_marker_ids(
  validation2,
  "Step 13 anchor validation"
)


# ============================================================
# 11. SECOND BATCH — EXACT-UNIQUE REFSEQ MAPPINGS
# ============================================================

batch2_exact_ids <- blast2[
  mapping_class_initial ==
    "EXACT_UNIQUE_REFSEQ_MATCH",
  unique(MarkerID)
]

batch2_exact <- make_blast_mapping(
  blast_summary = blast2,
  selected_ids = batch2_exact_ids,
  source_name = "DART_CONSENSUS_SEQUENCE_BLAST_EXACT_UNIQUE",
  mapping_note = paste0(
    "Sequence recovered from the DArT consensus map; ",
    "unique full-length perfect RefSeq alignment, as ",
    "classified by the preceding BLAST analysis."
  )
)

cat(
  "Second-batch exact-unique mappings:",
  nrow(batch2_exact),
  "\n"
)


# ============================================================
# 12. SECOND BATCH — NON-EXACT BUT INDEPENDENTLY VALIDATED
#
# Accept a non-exact mapping only when Step 13 confirms both
# chromosome and physical-coordinate concordance against
# the unique MOESM6 sequence anchor.
# ============================================================

validated_nonexact2_ids <- validation2[
  mapping_class_initial ==
    "NONEXACT_REQUIRES_CONFIDENCE_REVIEW" &
    full_locus_validation == TRUE,
  unique(MarkerID)
]

batch2_nonexact_valid <- make_blast_mapping(
  blast_summary = blast2,
  selected_ids = validated_nonexact2_ids,
  source_name = "DART_CONSENSUS_BLAST_NONEXACT_MOESM6_VALIDATED",
  mapping_note = paste0(
    "Non-exact RefSeq alignment accepted only after ",
    "independent unique MOESM6 sequence-anchor validation ",
    "confirmed chromosome and physical-locus concordance."
  )
)

cat(
  "Second-batch independently validated non-exact mappings:",
  nrow(batch2_nonexact_valid),
  "\n"
)


# ============================================================
# 13. COMBINE ALL HIGH-CONFIDENCE PHYSICAL MAPPINGS
# ============================================================

high_confidence <- rbindlist(
  list(
    exact_moesm6,
    batch1_exact,
    batch1_nonexact_valid,
    batch2_exact,
    batch2_nonexact_valid
  ),
  use.names = TRUE,
  fill = TRUE
)

check_unique_marker_ids(
  high_confidence,
  "Combined high-confidence mapping table"
)

cat(
  "\nCombined high-confidence mappings:",
  nrow(high_confidence),
  "\n"
)


# ============================================================
# 14. APPLY HIGH-CONFIDENCE MAPPINGS TO THE FULL LEDGER
# ============================================================

ledger[
  high_confidence,
  on = "MarkerID",
  `:=`(
    Physical_mapping_status =
      i.Physical_mapping_status,

    Physical_chr =
      i.Physical_chr,

    Physical_bp_1based =
      i.Physical_bp_1based,

    Mapping_source =
      i.Mapping_source,

    Mapping_confidence =
      i.Mapping_confidence,

    Mapping_note =
      i.Mapping_note
  )
]


# ============================================================
# 15. COMBINE FIRST- AND SECOND-BATCH BLAST STATUS TABLES
# ============================================================

blast_status1 <- blast1[
  ,
  .(
    MarkerID,
    mapping_class_initial
  )
]

blast_status2 <- blast2[
  ,
  .(
    MarkerID,
    mapping_class_initial
  )
]

blast_status <- rbindlist(
  list(
    blast_status1,
    blast_status2
  ),
  use.names = TRUE
)

if (anyDuplicated(blast_status$MarkerID)) {
  stop(
    "A MarkerID occurs in both BLAST batches or more than once ",
    "in the combined status table. Confirm that the two batches ",
    "are disjoint before continuing."
  )
}


# ============================================================
# 16. ASSIGN UNRESOLVED BLAST CATEGORIES
#
# These categories are assigned only to markers that were
# not already accepted as high-confidence physical mappings.
# ============================================================

apply_unresolved_status <- function(
    mapping_class,
    new_status
) {

  selected_ids <- blast_status[
    mapping_class_initial == mapping_class,
    unique(MarkerID)
  ]

  ledger[
    .(MarkerID = selected_ids),
    on = "MarkerID",
    Physical_mapping_status :=
      fifelse(
        Physical_mapping_status == "UNRESOLVED",
        new_status,
        Physical_mapping_status
      )
  ]
}

apply_unresolved_status(
  "EXACT_MULTIPLE_REFSEQ_MATCH",
  "AMBIGUOUS_EXACT_MULTIPLE"
)

apply_unresolved_status(
  "NONEXACT_REQUIRES_CONFIDENCE_REVIEW",
  "NONEXACT_UNRESOLVED"
)

apply_unresolved_status(
  "SNP_NOT_RELIABLY_ALIGNED",
  "SNP_NOT_RELIABLY_ALIGNED"
)

apply_unresolved_status(
  "NO_BLAST_HIT",
  "NO_BLAST_HIT"
)


# ============================================================
# 17. SPECIAL CASE — TAG LOCUS VALIDATED,
#     BUT MODEL SNP PHYSICAL POSITION UNRESOLVED
#
# Step 13 may validate the MOESM6 anchor/tag locus even when
# the model SNP itself was not reliably aligned by BLAST.
# Do not assign the anchor coordinate to the model SNP.
# ============================================================

tag_only_validated_ids <- validation2[
  mapping_class_initial ==
    "SNP_NOT_RELIABLY_ALIGNED" &
    full_locus_validation == TRUE,
  unique(MarkerID)
]

ledger[
  MarkerID %in% tag_only_validated_ids &
    Physical_mapping_status ==
      "SNP_NOT_RELIABLY_ALIGNED",
  Physical_mapping_status :=
    "TAG_LOCUS_VALIDATED_MODEL_SNP_BP_UNRESOLVED"
]


# ============================================================
# 18. FLAG UNRESOLVED COMPOSITE MARKERS
#
# The composite-marker input is optional. Composite features
# are not automatically assigned a single SNP coordinate.
# ============================================================

if (file.exists(COMPOSITE_FILE)) {

  composite_M <- fread(
    COMPOSITE_FILE,
    showProgress = TRUE
  )

  check_columns(
    composite_M,
    "MarkerID",
    "Step 9 composite-marker table"
  )

  composite_ids <- unique(
    trimws(as.character(composite_M$MarkerID))
  )

  ledger[
    MarkerID %in% composite_ids &
      Physical_mapping_status == "UNRESOLVED",
    Physical_mapping_status :=
      "COMPOSITE_MARKER_PENDING_RESOLUTION"
  ]

} else {

  warning(
    "Optional Step 9 composite-marker file was not found. ",
    "Composite markers will not receive the dedicated ",
    "pending-resolution status in this run."
  )
}


# ============================================================
# 19. ASSIGN REMAINING UNRESOLVED MARKERS
# ============================================================

ledger[
  Physical_mapping_status == "UNRESOLVED",
  Physical_mapping_status :=
    "NO_RELIABLE_PHYSICAL_MAPPING_YET"
]


# ============================================================
# 20. FINAL SAFETY CHECKS
# ============================================================

setorder(
  ledger,
  model_order
)

if (nrow(ledger) != EXPECTED_MARKER_COUNT) {
  stop(
    "Final ledger row count does not equal ",
    EXPECTED_MARKER_COUNT,
    "."
  )
}

check_unique_marker_ids(
  ledger,
  "Final physical-mapping ledger"
)

if (!identical(
  ledger$MarkerID,
  master_M$MarkerID
)) {
  stop(
    "Final ledger MarkerID order does not match the original ",
    "model-marker order."
  )
}

accepted <- ledger[
  Physical_mapping_status ==
    "HIGH_CONFIDENCE_PHYSICAL_SNP"
]

if (anyNA(accepted$Physical_chr) ||
    any(accepted$Physical_chr == "") ||
    anyNA(accepted$Physical_bp_1based)) {
  stop(
    "At least one high-confidence mapping lacks a physical ",
    "chromosome or 1-based physical SNP coordinate."
  )
}

cat("\n========================================\n")
cat("STEP 14 FINAL ACCOUNTING\n")
cat("========================================\n")

cat(
  "Total ledger rows:",
  nrow(ledger),
  "\n"
)

cat(
  "Unique MarkerIDs:",
  uniqueN(ledger$MarkerID),
  "\n"
)

cat(
  "High-confidence physical SNP mappings:",
  nrow(accepted),
  "\n"
)

cat(
  "High-confidence percentage:",
  round(
    100 * nrow(accepted) / nrow(ledger),
    2
  ),
  "%\n"
)


# ============================================================
# 21. MAPPING-STATUS AND SOURCE SUMMARIES
# ============================================================

cat("\nMapping-status distribution:\n")

status_counts <- ledger[
  ,
  .N,
  by = Physical_mapping_status
][
  order(-N)
]

print(
  status_counts
)

cat("\nHigh-confidence mapping sources:\n")

source_counts <- accepted[
  ,
  .N,
  by = Mapping_source
][
  order(-N)
]

print(
  source_counts
)


# ============================================================
# 22. SAVE THE COMPLETE LEDGER AND AUDIT TABLES
# ============================================================

ledger_file <- file.path(
  REFERENCE_DIR,
  "STEP14_FULL_17694_PHYSICAL_MAPPING_LEDGER.csv"
)

high_conf_file <- file.path(
  REFERENCE_DIR,
  "STEP14_HIGH_CONFIDENCE_PHYSICAL_MAPPINGS.csv"
)

status_file <- file.path(
  REFERENCE_DIR,
  "STEP14_MAPPING_STATUS_COUNTS.csv"
)

source_file <- file.path(
  REFERENCE_DIR,
  "STEP14_HIGH_CONFIDENCE_SOURCE_COUNTS.csv"
)

fwrite(
  ledger,
  ledger_file
)

fwrite(
  accepted,
  high_conf_file
)

fwrite(
  status_counts,
  status_file
)

fwrite(
  source_counts,
  source_file
)

cat("\n========================================\n")
cat("STEP 14 FILES SAVED\n")
cat("========================================\n")

cat(ledger_file, "\n")
cat(high_conf_file, "\n")
cat(status_file, "\n")
cat(source_file, "\n")

cat("\n========================================\n")
cat("STEP 14 FINISHED\n")
cat("========================================\n")
