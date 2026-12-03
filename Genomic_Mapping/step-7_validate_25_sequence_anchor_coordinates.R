# ============================================================
# STEP 7 — COORDINATE VALIDATION OF 25 UNIQUE MOESM6 SEQUENCE ANCHORS
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 7 — SEQUENCE-ANCHOR COORDINATE VALIDATION\n")
cat("========================================\n")


# ============================================================
# 1. CHECK REQUIRED OBJECTS
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

if (!exists("unique_recovered")) {

  unique_recovered <- fread(
    file.path(
      reference_dir,
      "STEP2_UNIQUE_MOESM6_SEQUENCE_RECOVERIES.csv"
    )
  )
}

if (!exists("query_summary")) {

  query_summary <- fread(
    file.path(
      reference_dir,
      "STEP5_503_BLAST_QUERY_SUMMARY.csv"
    )
  )
}


# Check that the matched MOESM6 MarkerID exists
if (!"MarkerID_SEQREC" %in% names(unique_recovered)) {
  stop(
    "MarkerID_SEQREC was not found in unique_recovered."
  )
}


# ============================================================
# 2. BUILD THE 25-MARKER ANCHOR TABLE
# ============================================================

anchor <- unique_recovered[
  ,
  .(
    MarkerID,

    anchor_MOESM6_MarkerID =
      MarkerID_SEQREC,

    anchor_chr = sub(
      "^chr",
      "",
      MOESM6_Chr_original_SEQREC
    ),

    anchor_position_original =
      as.numeric(
        MOESM6_Position_original_SEQREC
      )
  )
]


# ============================================================
# 3. PARSE THE SNP POSITION FROM THE MATCHED
#    MOESM6 MARKER ID
#
# Example:
#
# 1000432|F|0--26:G>C
#
# gives:
# 26 = zero-based tag SNP position
# 27 = one-based query position
# ============================================================

anchor[
  ,
  anchor_position_parse_ok :=
    grepl(
      "--[0-9]+:",
      anchor_MOESM6_MarkerID
    )
]

anchor[
  ,
  anchor_snp_pos0 := fifelse(
    anchor_position_parse_ok,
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

anchor[
  ,
  anchor_snp_qpos :=
    anchor_snp_pos0 + 1L
]


# ============================================================
# 4. NORMALIZED PUBLISHED PHYSICAL COORDINATE
#
# Our 10-marker validation established:
#
# IWGSC FASTA 1-based coordinate
# =
# MOESM6 Position + 1
# ============================================================

anchor[
  ,
  anchor_expected_bp_1based :=
    anchor_position_original + 1
]


# ============================================================
# 5. ADD BEST BLAST ALIGNMENT
# ============================================================

anchor <- merge(
  anchor,
  query_summary[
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

      best_bitscore,
      second_bitscore,
      bitscore_gap,

      best_strand,
      best_btop
    )
  ],
  by = "MarkerID",
  all.x = TRUE
)


# ============================================================
# 6. BTOP POSITION-MAPPING FUNCTION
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
    is.na(btop)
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

    # Consecutive matches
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

      q_adv <- qbase != "-"
      s_adv <- sbase != "-"

      if (
        q_adv &&
        qcur == target_qpos
      ) {

        if (!s_adv) {
          return(NA_integer_)
        }

        return(
          as.integer(scur)
        )
      }

      if (q_adv) {
        qcur <- qcur + 1L
      }

      if (s_adv) {
        scur <- scur + step
      }
    }
  }

  NA_integer_
}


# ============================================================
# 7. MAP THE MOESM6 ANCHOR SNP THROUGH BLAST
# ============================================================

anchor[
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
# 8. TRUE VALIDATION COMPARISONS
# ============================================================

anchor[
  ,
  chromosome_match :=
    anchor_chr == best_chr
]

anchor[
  ,
  coordinate_difference :=
    anchor_BLAST_bp -
    anchor_expected_bp_1based
]

anchor[
  ,
  coordinate_exact_match :=
    coordinate_difference == 0
]

anchor[
  ,
  full_locus_validation :=
    chromosome_match &
    coordinate_exact_match
]


# ============================================================
# 9. MAIN SUMMARY
# ============================================================

cat("\n========================================\n")
cat("COORDINATE VALIDATION OF 25 MARKERS\n")
cat("========================================\n")

cat(
  "Total anchors:",
  nrow(anchor),
  "\n"
)

cat(
  "MOESM6 SNP positions successfully parsed:",
  sum(anchor$anchor_position_parse_ok),
  "/",
  nrow(anchor),
  "\n"
)

cat(
  "Chromosome matches:",
  sum(
    anchor$chromosome_match,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor),
  "\n"
)

cat(
  "Exact coordinate matches:",
  sum(
    anchor$coordinate_exact_match,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor),
  "\n"
)

cat(
  "Full chromosome + coordinate validation:",
  sum(
    anchor$full_locus_validation,
    na.rm = TRUE
  ),
  "/",
  nrow(anchor),
  "\n"
)


# ============================================================
# 10. RESULTS BY BLAST CLASS
# ============================================================

cat("\n========================================\n")
cat("VALIDATION BY BLAST CLASS\n")
cat("========================================\n\n")

print(
  table(
    anchor$mapping_class_initial,
    anchor$full_locus_validation,
    useNA = "ifany"
  )
)


# ============================================================
# 11. SHOW ALL 25 MARKERS
# ============================================================

cat("\n========================================\n")
cat("25-MARKER VALIDATION DETAILS\n")
cat("========================================\n\n")

print(
  anchor[
    ,
    .(
      MarkerID,
      anchor_MOESM6_MarkerID,

      mapping_class_initial,

      anchor_chr,
      best_chr,

      anchor_snp_pos0,

      anchor_expected_bp_1based,
      anchor_BLAST_bp,

      coordinate_difference,

      best_pident,
      best_qcovhsp,
      best_bitscore,
      bitscore_gap,

      chromosome_match,
      coordinate_exact_match,
      full_locus_validation
    )
  ]
)


# ============================================================
# 12. FOCUS ON THE SIX NON-EXACT MARKERS
# ============================================================

cat("\n========================================\n")
cat("SIX NON-EXACT CALIBRATION MARKERS\n")
cat("========================================\n\n")

print(
  anchor[
    mapping_class_initial ==
      "NONEXACT_REQUIRES_CONFIDENCE_REVIEW",
    .(
      MarkerID,
      anchor_MOESM6_MarkerID,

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

      full_locus_validation
    )
  ]
)


# ============================================================
# 13. SAVE
# ============================================================

output_file <- file.path(
  reference_dir,
  "STEP7_25_SEQUENCE_ANCHOR_COORDINATE_VALIDATION.csv"
)

fwrite(
  anchor,
  output_file
)

cat("\nSaved:\n")
cat(output_file, "\n")


cat("\n========================================\n")
cat("STEP 7 FINISHED\n")
cat("========================================\n")
