# ============================================================
# STEP 6 — INTERNAL CALIBRATION OF NON-EXACT BLAST MAPPINGS
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 6 — NON-EXACT MAPPING CALIBRATION\n")
cat("========================================\n")


# ============================================================
# 1. LOAD REQUIRED TABLES IF NECESSARY
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

if (!exists("query_summary")) {

  query_summary <- fread(
    file.path(
      reference_dir,
      "STEP5_503_BLAST_QUERY_SUMMARY.csv"
    )
  )
}

if (!exists("unique_recovered")) {

  unique_recovered <- fread(
    file.path(
      reference_dir,
      "STEP2_UNIQUE_MOESM6_SEQUENCE_RECOVERIES.csv"
    )
  )
}


# ============================================================
# 2. BUILD INDEPENDENT MOESM6 SEQUENCE-ANCHOR TABLE
#
# These 25 markers had:
#
#   no exact MOESM6 MarkerID
#   BUT
#   one unique exact sequence match in MOESM6
#
# Therefore they provide an independent locus reference.
# ============================================================

sequence_anchor <- unique_recovered[
  ,
  .(
    MarkerID,

    anchor_chr = sub(
      "^chr",
      "",
      MOESM6_Chr_original_SEQREC
    ),

    anchor_position_MOESM6 =
      as.numeric(
        MOESM6_Position_original_SEQREC
      ),

    anchor_gene =
      MOESM6_GeneId_SEQREC,

    anchor_annotation =
      MOESM6_Annotation_SEQREC
  )
]


# ============================================================
# 3. APPLY THE VALIDATED +1 COORDINATE NORMALIZATION
# ============================================================

sequence_anchor[
  ,
  anchor_bp_1based :=
    anchor_position_MOESM6 + 1
]


# ============================================================
# 4. JOIN THE 25 ANCHORS TO BLAST RESULTS
# ============================================================

calibration <- merge(
  sequence_anchor,
  query_summary,
  by = "MarkerID",
  all.x = TRUE
)


# ============================================================
# 5. COMPARE BLAST BEST LOCUS WITH MOESM6 SEQUENCE ANCHOR
# ============================================================

calibration[
  ,
  chromosome_match :=
    anchor_chr == best_chr
]

calibration[
  ,
  bp_difference :=
    best_snp_bp - anchor_bp_1based
]


# ============================================================
# 6. SUMMARY OF ALL 25 INDEPENDENT ANCHORS
# ============================================================

cat("\n========================================\n")
cat("25-MARKER INDEPENDENT CALIBRATION SET\n")
cat("========================================\n")

cat(
  "Calibration markers:",
  nrow(calibration),
  "\n"
)

cat(
  "BLAST chromosome matches:",
  sum(
    calibration$chromosome_match,
    na.rm = TRUE
  ),
  "/",
  nrow(calibration),
  "\n"
)


cat("\nBLAST classes among 25 anchors:\n")

print(
  table(
    calibration$mapping_class_initial,
    useNA = "ifany"
  )
)


# ============================================================
# 7. EXAMINE THE SIX NON-EXACT CALIBRATION MARKERS
# ============================================================

nonexact_calibration <- calibration[
  mapping_class_initial ==
    "NONEXACT_REQUIRES_CONFIDENCE_REVIEW"
]


cat("\n========================================\n")
cat("NON-EXACT CALIBRATION MARKERS\n")
cat("========================================\n")

cat(
  "Number of non-exact anchors:",
  nrow(nonexact_calibration),
  "\n\n"
)


print(
  nonexact_calibration[
    ,
    .(
      MarkerID,

      anchor_chr,
      best_chr,
      chromosome_match,

      anchor_bp_1based,
      best_snp_bp,
      bp_difference,

      best_pident,
      best_qcovhsp,
      best_alignment_length,
      best_mismatch,
      best_gapopen,

      best_bitscore,
      second_bitscore,
      bitscore_gap,
      bitscore_ratio,

      best_strand
    )
  ]
)


# ============================================================
# 8. NON-EXACT 172-MARKER QUALITY DISTRIBUTION
# ============================================================

nonexact_all <- query_summary[
  mapping_class_initial ==
    "NONEXACT_REQUIRES_CONFIDENCE_REVIEW"
]


cat("\n========================================\n")
cat("ALL 172 NON-EXACT MARKERS\n")
cat("========================================\n")

cat(
  "Number:",
  nrow(nonexact_all),
  "\n"
)


cat("\nIdentity distribution:\n")

print(
  summary(
    nonexact_all$best_pident
  )
)


cat("\nCoverage distribution:\n")

print(
  summary(
    nonexact_all$best_qcovhsp
  )
)


cat("\nBit-score gap distribution:\n")

print(
  summary(
    nonexact_all$bitscore_gap
  )
)


cat("\nMismatch distribution:\n")

print(
  table(
    nonexact_all$best_mismatch,
    useNA = "ifany"
  )
)


cat("\nGap-open distribution:\n")

print(
  table(
    nonexact_all$best_gapopen,
    useNA = "ifany"
  )
)


# ============================================================
# 9. CROSS-TAB COVERAGE AND IDENTITY
# ============================================================

nonexact_all[
  ,
  coverage_group := cut(
    best_qcovhsp,
    breaks = c(
      -Inf,
      79,
      89,
      94,
      98,
      99,
      Inf
    ),
    labels = c(
      "<80",
      "80-89",
      "90-94",
      "95-98",
      "99",
      "100"
    )
  )
]

nonexact_all[
  ,
  identity_group := cut(
    best_pident,
    breaks = c(
      -Inf,
      89,
      94,
      97,
      98.5,
      99.9,
      Inf
    ),
    labels = c(
      "<90",
      "90-94",
      "95-97",
      "97-98.5",
      "98.5-99.9",
      "100"
    )
  )
]


cat("\nCoverage groups:\n")

print(
  table(
    nonexact_all$coverage_group,
    useNA = "ifany"
  )
)


cat("\nIdentity groups:\n")

print(
  table(
    nonexact_all$identity_group,
    useNA = "ifany"
  )
)


# ============================================================
# 10. EXACT-MULTIPLE GROUP
# ============================================================

exact_multiple <- query_summary[
  mapping_class_initial ==
    "EXACT_MULTIPLE_REFSEQ_MATCH"
]


cat("\n========================================\n")
cat("EXACT MULTIPLE-MAPPING MARKERS\n")
cat("========================================\n")

cat(
  "Number:",
  nrow(exact_multiple),
  "\n"
)

cat("\nNumber of exact loci per marker:\n")

print(
  table(
    exact_multiple$exact_full_length_loci
  )
)


# ============================================================
# 11. SAVE CALIBRATION TABLES
# ============================================================

fwrite(
  calibration,
  file.path(
    reference_dir,
    "STEP6_25_SEQUENCE_ANCHOR_CALIBRATION.csv"
  )
)

fwrite(
  nonexact_calibration,
  file.path(
    reference_dir,
    "STEP6_NONEXACT_SEQUENCE_ANCHORS.csv"
  )
)

fwrite(
  nonexact_all,
  file.path(
    reference_dir,
    "STEP6_ALL_NONEXACT_MARKERS_FOR_REVIEW.csv"
  )
)


cat("\n========================================\n")
cat("STEP 6 FINISHED\n")
cat("========================================\n")
