# ============================================================
# STEP 6B — UNIQUE EXACT-SEQUENCE MATCHING TO MOESM6
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 6B — EXACT SEQUENCE RECOVERY\n")
cat("========================================\n")


# ============================================================
# 1. TARGET ONLY MARKERS WITH RAW SEQUENCE
#    BUT NO EXACT MOESM6 ID
# ============================================================

seq_targets <- master[
  mapping_status == "RAW_SEQUENCE_AVAILABLE_NEEDS_MAPPING"
]

cat(
  "Markers entering sequence matching:",
  nrow(seq_targets),
  "\n"
)


# ============================================================
# 2. PREPARE CLEAN MOESM6 SEQUENCES
# ============================================================

moesm6_seq_lookup <- copy(moesm6_small)

moesm6_seq_lookup[
  ,
  MOESM6_Sequence := toupper(
    gsub("\\s+", "", MOESM6_Sequence)
  )
]

# remove missing/empty sequences
moesm6_seq_lookup <- moesm6_seq_lookup[
  !is.na(MOESM6_Sequence) &
    MOESM6_Sequence != ""
]


# ============================================================
# 3. COUNT HOW MANY TIMES EACH SEQUENCE OCCURS IN MOESM6
# ============================================================

sequence_counts <- moesm6_seq_lookup[
  ,
  .N,
  by = MOESM6_Sequence
]

setnames(
  sequence_counts,
  "N",
  "MOESM6_sequence_occurrences"
)


# ============================================================
# 4. ATTACH OCCURRENCE COUNT TO TARGET MARKERS
# ============================================================

seq_targets <- merge(
  seq_targets,
  sequence_counts,
  by.x = "DArT_AlleleSequence",
  by.y = "MOESM6_Sequence",
  all.x = TRUE,
  sort = FALSE
)

seq_targets[
  is.na(MOESM6_sequence_occurrences),
  MOESM6_sequence_occurrences := 0L
]


# ============================================================
# 5. UNIQUE EXACT-SEQUENCE MATCHES
# ============================================================

unique_targets <- seq_targets[
  MOESM6_sequence_occurrences == 1L
]

cat(
  "Unique exact sequence matches:",
  nrow(unique_targets),
  "\n"
)


# ============================================================
# 6. GET MOESM6 ANNOTATION FOR UNIQUE MATCHES
# ============================================================

unique_lookup <- moesm6_seq_lookup[
  MOESM6_Sequence %in% unique_targets$DArT_AlleleSequence
]

unique_recovered <- merge(
  unique_targets,
  unique_lookup,
  by.x = "DArT_AlleleSequence",
  by.y = "MOESM6_Sequence",
  all.x = TRUE,
  sort = FALSE,
  suffixes = c("", "_SEQREC")
)


# ============================================================
# 7. AMBIGUOUS AND UNMATCHED GROUPS
# ============================================================

ambiguous_targets <- seq_targets[
  MOESM6_sequence_occurrences > 1L
]

no_sequence_match <- seq_targets[
  MOESM6_sequence_occurrences == 0L
]


# ============================================================
# 8. SUMMARY
# ============================================================

cat("\n========================================\n")
cat("SEQUENCE-MATCH SUMMARY\n")
cat("========================================\n")

cat(
  "Input markers:",
  nrow(seq_targets),
  "\n"
)

cat(
  "Unique exact MOESM6 sequence:",
  nrow(unique_targets),
  "\n"
)

cat(
  "Ambiguous repeated MOESM6 sequence:",
  nrow(ambiguous_targets),
  "\n"
)

cat(
  "No exact MOESM6 sequence match:",
  nrow(no_sequence_match),
  "\n"
)

cat(
  "Check total:",
  nrow(unique_targets) +
    nrow(ambiguous_targets) +
    nrow(no_sequence_match),
  "\n"
)


# ============================================================
# 9. SHOW FIRST UNIQUE RECOVERIES
# ============================================================

if (nrow(unique_recovered) > 0) {
  
  cat("\n========================================\n")
  cat("FIRST UNIQUE SEQUENCE RECOVERIES\n")
  cat("========================================\n\n")
  
  cols_show <- intersect(
    c(
      "MarkerID",
      "DArT_SNP",
      "DArT_SnpPosition",
      "MOESM6_Chr_original_SEQREC",
      "MOESM6_Position_original_SEQREC",
      "MOESM6_GeneId_SEQREC",
      "MOESM6_Annotation_SEQREC",
      "MOESM6_VariantImpact_SEQREC"
    ),
    names(unique_recovered)
  )
  
  print(
    unique_recovered[
      1:min(20, .N),
      ..cols_show
    ]
  )
}


# ============================================================
# 10. SAVE AUDIT TABLES
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

fwrite(
  unique_recovered,
  file.path(
    reference_dir,
    "STEP6B_UNIQUE_MOESM6_SEQUENCE_RECOVERIES.csv"
  )
)

fwrite(
  ambiguous_targets,
  file.path(
    reference_dir,
    "STEP6B_AMBIGUOUS_MOESM6_SEQUENCE.csv"
  )
)

fwrite(
  no_sequence_match,
  file.path(
    reference_dir,
    "STEP6B_NO_EXACT_MOESM6_SEQUENCE_MATCH.csv"
  )
)


cat("\n========================================\n")
cat("STEP 6B FINISHED\n")
cat("========================================\n")s

