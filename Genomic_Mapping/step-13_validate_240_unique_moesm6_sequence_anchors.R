# ============================================================
# STEP 13 — VALIDATE 240 UNIQUE MOESM6 SEQUENCE ANCHORS
#            AGAINST REFSEQ BLAST CHROMOSOME + PHYSICAL BP
# ============================================================

library(data.table)
library(readxl)

cat("\n========================================\n")
cat("STEP 13 — 240-ANCHOR VALIDATION\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT PATHS AND REQUIRED INPUT FILES
#
# Replace "yourpath" with the local project directory.
# Keep the repository directory structure described in README.
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

MOESM6_FILE <- file.path(
  PROJECT_ROOT,
  "41467_2020_18404_MOESM6_ESM.xlsx"
)

STEP10_AUDIT_FILE <- file.path(
  REFERENCE_DIR,
  "STEP10_2085_NEW_SEQUENCE_TARGETS_AUDIT.csv"
)

STEP12_SUMMARY_FILE <- file.path(
  REFERENCE_DIR,
  "STEP12_2085_BLAST_QUERY_SUMMARY.csv"
)

EXPECTED_ANCHOR_COUNT <- 240L

required_files <- c(
  MOESM6_FILE,
  STEP10_AUDIT_FILE,
  STEP12_SUMMARY_FILE
)

missing_files <- required_files[
  !file.exists(required_files)
]

if (length(missing_files) > 0) {
  stop(
    "Required input file(s) not found:\n",
    paste(missing_files, collapse = "\n")
  )
}

cat(
  "MOESM6 workbook exists:",
  file.exists(MOESM6_FILE),
  "\n"
)

cat(
  "Step 10 audit exists:",
  file.exists(STEP10_AUDIT_FILE),
  "\n"
)

cat(
  "Step 12 BLAST summary exists:",
  file.exists(STEP12_SUMMARY_FILE),
  "\n"
)


# ============================================================
# 2. READ STEP 10 AUDIT AND STEP 12 BLAST SUMMARY
# ============================================================

targets_13 <- fread(
  STEP10_AUDIT_FILE,
  showProgress = TRUE
)

summary_13 <- fread(
  STEP12_SUMMARY_FILE,
  showProgress = TRUE
)

required_target_cols <- c(
  "MarkerID",
  "query_sequence",
  "preBLAST_MOESM6_sequence_class"
)

missing_target_cols <- setdiff(
  required_target_cols,
  names(targets_13)
)

if (length(missing_target_cols) > 0) {
  stop(
    "Required Step 10 columns missing: ",
    paste(missing_target_cols, collapse = ", ")
  )
}

required_summary_cols <- c(
  "MarkerID",
  "mapping_class_initial",
  "best_chr",
  "best_pident",
  "best_qcovhsp",
  "best_alignment_length",
  "best_mismatch",
  "best_gapopen",
  "best_qstart",
  "best_qend",
  "best_sstart",
  "best_send",
  "best_evalue",
  "best_bitscore",
  "second_bitscore",
  "bitscore_gap",
  "bitscore_ratio",
  "best_strand",
  "best_btop",
  "best_snp_inside_alignment",
  "best_snp_bp",
  "DArT_map_chr",
  "DArT_BLAST_chr_match"
)

missing_summary_cols <- setdiff(
  required_summary_cols,
  names(summary_13)
)

if (length(missing_summary_cols) > 0) {
  stop(
    "Required Step 12 columns missing: ",
    paste(missing_summary_cols, collapse = ", ")
  )
}

if (anyDuplicated(summary_13$MarkerID)) {
  stop(
    "Step 12 summary contains duplicated MarkerID values. ",
    "A one-to-one marker-level join cannot be guaranteed."
  )
}


# ============================================================
# 3. KEEP THE 240 UNIQUE MOESM6 SEQUENCE ANCHORS
# ============================================================

anchor_targets <- copy(
  targets_13[
    preBLAST_MOESM6_sequence_class ==
      "UNIQUE_MOESM6_SEQUENCE"
  ]
)

cat(
  "\nUnique MOESM6 sequence anchors expected:",
  EXPECTED_ANCHOR_COUNT,
  "\n"
)

cat(
  "Unique MOESM6 sequence anchors found:",
  nrow(anchor_targets),
  "\n"
)

if (nrow(anchor_targets) != EXPECTED_ANCHOR_COUNT) {
  stop(
    "Expected ",
    EXPECTED_ANCHOR_COUNT,
    " anchors but found ",
    nrow(anchor_targets),
    ". Check the Step 10 audit before proceeding."
  )
}

if (anyNA(anchor_targets$query_sequence) ||
    any(trimws(anchor_targets$query_sequence) == "")) {
  stop(
    "One or more selected anchor records have missing query sequences."
  )
}


# ============================================================
# 4. READ ORIGINAL MOESM6 HEXAPLOID TABLE
# ============================================================

moesm6_raw <- as.data.table(
  read_excel(
    MOESM6_FILE,
    sheet = "Hexaploid"
  )
)

cat(
  "\nRows in MOESM6 Hexaploid sheet:",
  nrow(moesm6_raw),
  "\n"
)

required_moesm6_cols <- c(
  "Marker ID",
  "Sequence",
  "Chromossome",
  "Position"
)

missing_moesm6_cols <- setdiff(
  required_moesm6_cols,
  names(moesm6_raw)
)

if (length(missing_moesm6_cols) > 0) {
  stop(
    "Missing MOESM6 columns: ",
    paste(missing_moesm6_cols, collapse = ", ")
  )
}


# ============================================================
# 5. CLEAN MOESM6 DATA
# ============================================================

moesm6_raw[
  ,
  anchor_MOESM6_MarkerID :=
    trimws(
      as.character(`Marker ID`)
    )
]

moesm6_raw[
  ,
  anchor_sequence := toupper(
    gsub(
      "\\s+",
      "",
      as.character(Sequence)
    )
  )
]

normalize_chromosome <- function(x) {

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

moesm6_raw[
  ,
  anchor_chr :=
    normalize_chromosome(
      Chromossome
    )
]

moesm6_raw[
  ,
  anchor_position_original :=
    suppressWarnings(
      as.numeric(Position)
    )
]


# ============================================================
# 6. USE NONEMPTY MOESM6 SEQUENCES
# ============================================================

moesm6_seq <- moesm6_raw[
  !is.na(anchor_sequence) &
    anchor_sequence != ""
]


# ============================================================
# 7. RECONFIRM UNIQUE MOESM6 SEQUENCE OCCURRENCES
# ============================================================

seq_counts <- moesm6_seq[
  ,
  .N,
  by = anchor_sequence
]

unique_moesm6_sequences <- seq_counts[
  N == 1
]

anchor_targets[
  ,
  anchor_order := seq_len(.N)
]

anchor_targets <- merge(
  anchor_targets,
  unique_moesm6_sequences,
  by.x = "query_sequence",
  by.y = "anchor_sequence",
  all.x = TRUE,
  sort = FALSE
)

anchor_targets[
  ,
  unique_confirmed :=
    !is.na(N) &
    N == 1
]

setorder(
  anchor_targets,
  anchor_order
)

cat(
  "\nUnique sequences reconfirmed:",
  sum(anchor_targets$unique_confirmed),
  "/",
  nrow(anchor_targets),
  "\n"
)

if (!all(anchor_targets$unique_confirmed)) {
  stop(
    "Not all selected sequences were reconfirmed as unique in MOESM6. ",
    "Review the sequence audit before continuing."
  )
}


# ============================================================
# 8. ATTACH EXACT MOESM6 ANCHOR ROW
# ============================================================

anchor_lookup <- moesm6_seq[
  anchor_sequence %in%
    anchor_targets$query_sequence
]

anchor_240 <- merge(
  anchor_targets,
  anchor_lookup,
  by.x = "query_sequence",
  by.y = "anchor_sequence",
  all.x = TRUE,
  sort = FALSE
)

setorder(
  anchor_240,
  anchor_order
)

cat(
  "Anchor rows after MOESM6 join:",
  nrow(anchor_240),
  "\n"
)

if (nrow(anchor_240) != EXPECTED_ANCHOR_COUNT) {
  stop(
    "MOESM6 anchor join did not preserve the expected ",
    EXPECTED_ANCHOR_COUNT,
    " rows. Check for duplicate sequence records."
  )
}


# ============================================================
# 9. PARSE SNP POSITION FROM THE MOESM6 ANCHOR MARKER
#
# Example:
# 1000432|F|0--26:G>C
#
# 26 = zero-based position in tag
# 27 = one-based query position
# ============================================================

anchor_240[
  ,
  anchor_snp_parse_ok :=
    grepl(
      "--[0-9]+:",
      anchor_MOESM6_MarkerID
    )
]

anchor_240[
  ,
  anchor_snp_pos0 := fifelse(
    anchor_snp_parse_ok,
    as.integer(
      sub(
        ".*--([0-9]+):.*",
        "\\1",
        anchor_MOESM6_MarkerID
      )
    ),
    NA_integer_
  )
]

anchor_240[
  ,
  anchor_snp_qpos :=
    anchor_snp_pos0 + 1L
]


# ============================================================
# 10. APPLY MOESM6 → FASTA COORDINATE CONVENTION
#
# Physical FASTA 1-based coordinate =
# MOESM6 published Position + 1
#
# Preserve original published Position separately.
# ============================================================

anchor_240[
  ,
  anchor_expected_bp_1based :=
    anchor_position_original + 1
]


# ============================================================
# 11. ATTACH STEP 12 BLAST RESULTS
# ============================================================

blast_columns_13 <- summary_13[
  ,
  .(
    MarkerID,

    mapping_class_initial,

    best_chr,
    best_pident,
    best_qcovhsp,
    best_alignment_length,
    best_mismatch,
    best_gapopen,

    best_qstart,
    best_qend,
    best_sstart,
    best_send,

    best_evalue,
    best_bitscore,
    second_bitscore,
    bitscore_gap,
    bitscore_ratio,

    best_strand,
    best_btop,

    best_snp_inside_alignment,
    best_snp_bp,

    DArT_map_chr,
    DArT_BLAST_chr_match
  )
]

anchor_240 <- merge(
  anchor_240,
  blast_columns_13,
  by = "MarkerID",
  all.x = TRUE,
  sort = FALSE
)

setorder(
  anchor_240,
  anchor_order
)


# ============================================================
# 12. BTOP POSITION-MAPPING FUNCTION
# ============================================================

map_anchor_position_btop <- function(
    qstart,
    sstart,
    send,
    btop,
    target_qpos
) {

  if (
    any(is.na(c(
      qstart,
      sstart,
      send,
      target_qpos
    ))) ||
    length(btop) == 0 ||
    is.na(btop) ||
    !nzchar(btop)
  ) {
    return(NA_integer_)
  }

  step <- ifelse(
    send >= sstart,
    1L,
    -1L
  )

  qcur <- as.integer(qstart)
  scur <- as.integer(sstart)

  tokens <- regmatches(
    btop,
    gregexpr(
      "[0-9]+|[A-Za-z*\\-]{2}",
      btop,
      perl = TRUE
    )
  )[[1]]

  if (length(tokens) == 0) {
    return(NA_integer_)
  }

  for (tok in tokens) {

    # Consecutive matching bases
    if (grepl("^[0-9]+$", tok)) {

      nmatch <- as.integer(tok)

      if (nmatch > 0) {

        block_end <-
          qcur + nmatch - 1L

        if (
          target_qpos >= qcur &&
          target_qpos <= block_end
        ) {

          offset <-
            target_qpos - qcur

          return(
            as.integer(
              scur + step * offset
            )
          )
        }

        qcur <- qcur + nmatch
        scur <- scur + step * nmatch
      }

    } else {

      pair <- strsplit(
        tok,
        ""
      )[[1]]

      qbase <- pair[1]
      sbase <- pair[2]

      query_advances <-
        qbase != "-"

      subject_advances <-
        sbase != "-"

      if (
        query_advances &&
        qcur == target_qpos
      ) {

        if (!subject_advances) {
          return(NA_integer_)
        }

        return(
          as.integer(scur)
        )
      }

      if (query_advances) {
        qcur <- qcur + 1L
      }

      if (subject_advances) {
        scur <- scur + step
      }
    }
  }

  NA_integer_
}


# ============================================================
# 13. MAP MOESM6 ANCHOR SNP THROUGH BLAST ALIGNMENT
# ============================================================

anchor_240[
  ,
  anchor_BLAST_bp := mapply(
    map_anchor_position_btop,

    best_qstart,
    best_sstart,
    best_send,
    best_btop,

    anchor_snp_qpos
  )
]


# ============================================================
# 14. TRUE CHROMOSOME + COORDINATE VALIDATION
# ============================================================

anchor_240[
  ,
  anchor_chr_normalized :=
    normalize_chromosome(anchor_chr)
]

anchor_240[
  ,
  best_chr_normalized :=
    normalize_chromosome(best_chr)
]

anchor_240[
  ,
  chromosome_match :=
    !is.na(anchor_chr_normalized) &
    anchor_chr_normalized != "" &
    !is.na(best_chr_normalized) &
    best_chr_normalized != "" &
    anchor_chr_normalized == best_chr_normalized
]

anchor_240[
  ,
  coordinate_difference :=
    anchor_BLAST_bp -
    anchor_expected_bp_1based
]

anchor_240[
  ,
  coordinate_exact_match :=
    !is.na(coordinate_difference) &
    coordinate_difference == 0
]

anchor_240[
  ,
  full_locus_validation :=
    !is.na(chromosome_match) &
    chromosome_match &
    coordinate_exact_match
]


# ============================================================
# 15. MAIN VALIDATION SUMMARY
# ============================================================

cat("\n========================================\n")
cat("240-MARKER VALIDATION SUMMARY\n")
cat("========================================\n")

cat(
  "Total anchors:",
  nrow(anchor_240),
  "\n"
)

cat(
  "Anchor SNP positions parsed:",
  sum(
    anchor_240$anchor_snp_parse_ok,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor_240),
  "\n"
)

cat(
  "Chromosome matches:",
  sum(
    anchor_240$chromosome_match,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor_240),
  "\n"
)

cat(
  "Exact coordinate matches:",
  sum(
    anchor_240$coordinate_exact_match,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor_240),
  "\n"
)

cat(
  "Full chromosome + bp validation:",
  sum(
    anchor_240$full_locus_validation,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor_240),
  "\n"
)


# ============================================================
# 16. VALIDATION BY BLAST MAPPING CLASS
# ============================================================

cat("\n========================================\n")
cat("VALIDATION BY BLAST CLASS\n")
cat("========================================\n\n")

print(
  table(
    anchor_240$mapping_class_initial,
    anchor_240$full_locus_validation,
    useNA = "ifany"
  )
)


# ============================================================
# 17. SUMMARY SPECIFICALLY FOR NONEXACT ANCHORS
# ============================================================

nonexact_anchor_240 <- anchor_240[
  mapping_class_initial ==
    "NONEXACT_REQUIRES_CONFIDENCE_REVIEW"
]

cat("\n========================================\n")
cat("NONEXACT ANCHOR VALIDATION\n")
cat("========================================\n")

cat(
  "Nonexact anchors:",
  nrow(nonexact_anchor_240),
  "\n"
)

cat(
  "Nonexact anchors with correct chr + bp:",
  sum(
    nonexact_anchor_240$full_locus_validation,
    na.rm = TRUE
  ),
  "/",
  nrow(nonexact_anchor_240),
  "\n"
)

if (nrow(nonexact_anchor_240) > 0) {

  n_valid_nonexact <- sum(
    nonexact_anchor_240$full_locus_validation,
    na.rm = TRUE
  )

  cat(
    "Validation percentage:",
    round(
      100 * n_valid_nonexact /
        nrow(nonexact_anchor_240),
      2
    ),
    "%\n"
  )
}


# ============================================================
# 18. QUALITY DISTRIBUTION:
#     VALIDATED vs FAILED NONEXACT ANCHORS
# ============================================================

cat("\n========================================\n")
cat("NONEXACT QUALITY BY VALIDATION RESULT\n")
cat("========================================\n")

safe_median <- function(x) {

  x <- x[is.finite(x)]

  if (length(x) == 0) {
    return(NA_real_)
  }

  median(x)
}

safe_min <- function(x) {

  x <- x[is.finite(x)]

  if (length(x) == 0) {
    return(NA_real_)
  }

  min(x)
}

safe_max <- function(x) {

  x <- x[is.finite(x)]

  if (length(x) == 0) {
    return(NA_real_)
  }

  max(x)
}

quality_summary <- nonexact_anchor_240[
  ,
  .(
    N = .N,

    median_identity =
      safe_median(best_pident),

    median_coverage =
      safe_median(best_qcovhsp),

    median_bitscore =
      safe_median(best_bitscore),

    median_bitscore_gap =
      safe_median(bitscore_gap),

    min_identity =
      safe_min(best_pident),

    min_coverage =
      safe_min(best_qcovhsp),

    min_bitscore_gap =
      safe_min(bitscore_gap),

    max_bitscore_gap =
      safe_max(bitscore_gap)
  ),
  by = full_locus_validation
]

print(
  quality_summary
)


# ============================================================
# 19. DArT CHROMOSOME vs MOESM6 ANCHOR CHROMOSOME
# ============================================================

anchor_240[
  ,
  DArT_map_chr_normalized :=
    normalize_chromosome(DArT_map_chr)
]

anchor_240[
  ,
  DArT_anchor_chr_match :=
    !is.na(DArT_map_chr_normalized) &
    DArT_map_chr_normalized != "" &
    !is.na(anchor_chr_normalized) &
    anchor_chr_normalized != "" &
    DArT_map_chr_normalized == anchor_chr_normalized
]

cat("\n========================================\n")
cat("DArT CHROMOSOME vs MOESM6 ANCHOR\n")
cat("========================================\n")

n_dart_comparable <- sum(
  !is.na(anchor_240$DArT_map_chr_normalized) &
    anchor_240$DArT_map_chr_normalized != "" &
    !is.na(anchor_240$anchor_chr_normalized) &
    anchor_240$anchor_chr_normalized != ""
)

n_dart_agree <- sum(
  anchor_240$DArT_anchor_chr_match,
  na.rm = TRUE
)

cat(
  "Comparable DArT/MOESM6 chromosomes:",
  n_dart_comparable,
  "\n"
)

cat(
  "DArT chromosome agreement:",
  n_dart_agree,
  "/",
  n_dart_comparable,
  "\n"
)

if (n_dart_comparable > 0) {
  cat(
    "Agreement percentage:",
    round(
      100 * n_dart_agree / n_dart_comparable,
      2
    ),
    "%\n"
  )
} else {
  cat(
    "Agreement percentage: not estimable (no comparable records)\n"
  )
}


# ============================================================
# 20. SHOW FAILED OR UNRESOLVED VALIDATIONS
# ============================================================

failed_anchor_240 <- anchor_240[
  full_locus_validation == FALSE |
    is.na(full_locus_validation)
]

cat("\n========================================\n")
cat("FAILED / UNRESOLVED ANCHORS\n")
cat("========================================\n")

cat(
  "Failed/unresolved anchors:",
  nrow(failed_anchor_240),
  "\n"
)

if (nrow(failed_anchor_240) > 0) {

  print(
    failed_anchor_240[
      ,
      .(
        MarkerID,
        anchor_MOESM6_MarkerID,

        mapping_class_initial,

        anchor_chr,
        best_chr,

        anchor_expected_bp_1based,
        anchor_BLAST_bp,
        coordinate_difference,

        best_pident,
        best_qcovhsp,
        best_mismatch,
        best_gapopen,

        best_bitscore,
        second_bitscore,
        bitscore_gap,

        DArT_map_chr
      )
    ]
  )
}


# ============================================================
# 21. SAVE VALIDATION TABLES
# ============================================================

validation_file <- file.path(
  REFERENCE_DIR,
  "STEP13_240_MOESM6_SEQUENCE_ANCHOR_VALIDATION.csv"
)

nonexact_file <- file.path(
  REFERENCE_DIR,
  "STEP13_NONEXACT_ANCHOR_VALIDATION.csv"
)

failed_file <- file.path(
  REFERENCE_DIR,
  "STEP13_FAILED_OR_UNRESOLVED_ANCHORS.csv"
)

quality_file <- file.path(
  REFERENCE_DIR,
  "STEP13_NONEXACT_VALIDATION_QUALITY_SUMMARY.csv"
)

fwrite(
  anchor_240,
  validation_file
)

fwrite(
  nonexact_anchor_240,
  nonexact_file
)

fwrite(
  failed_anchor_240,
  failed_file
)

fwrite(
  quality_summary,
  quality_file
)


cat("\n========================================\n")
cat("STEP 13 FILES SAVED\n")
cat("========================================\n")

cat(validation_file, "\n")
cat(nonexact_file, "\n")
cat(failed_file, "\n")
cat(quality_file, "\n")


cat("\n========================================\n")
cat("STEP 13 FINISHED\n")
cat("========================================\n")
