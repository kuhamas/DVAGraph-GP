# ============================================================
# STEP 8 — INTEGRATE DArT WHEAT CONSENSUS MAP
#           WITH ALL 17,694 MODEL MARKERS
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 8 — DArT CONSENSUS MAP INTEGRATION\n")
cat("========================================\n")


# ============================================================
# 1. FILE PATH
# ============================================================

consensus_file <- file.path(
  root,
  "Chromosome_and_Position_Information.csv"
)

cat(
  "Consensus-map file exists:",
  file.exists(consensus_file),
  "\n"
)

if (!file.exists(consensus_file)) {
  stop("Chromosome_and_Position_Information.csv was not found.")
}


# ============================================================
# 2. READ CONSENSUS MAP
# ============================================================

dart_map <- fread(
  consensus_file,
  showProgress = TRUE
)

cat("\nRows in DArT consensus map:", nrow(dart_map), "\n")
cat("\nColumn names:\n")
print(names(dart_map))


# ============================================================
# 3. CHECK REQUIRED COLUMNS
# ============================================================

required_cols <- c(
  "MarkerName",
  "Chromosome",
  "Position",
  "Sequence"
)

missing_cols <- setdiff(
  required_cols,
  names(dart_map)
)

if (length(missing_cols) > 0) {
  stop(
    paste(
      "Missing required columns:",
      paste(missing_cols, collapse = ", ")
    )
  )
}


# ============================================================
# 4. CLEAN FIELDS
# ============================================================

dart_map[
  ,
  MarkerName := trimws(
    as.character(MarkerName)
  )
]

dart_map[
  ,
  DArT_map_chr := trimws(
    as.character(Chromosome)
  )
]

dart_map[
  ,
  DArT_position_cM :=
    suppressWarnings(
      as.numeric(Position)
    )
]

dart_map[
  ,
  DArT_map_sequence := toupper(
    gsub(
      "\\s+",
      "",
      as.character(Sequence)
    )
  )
]


# ============================================================
# 5. DNA SEQUENCE AVAILABILITY
# ============================================================

dart_map[
  ,
  DArT_map_has_sequence :=
    !is.na(DArT_map_sequence) &
    DArT_map_sequence != "" &
    grepl(
      "^[ACGTN]+$",
      DArT_map_sequence
    )
]


# ============================================================
# 6. CHECK DUPLICATE MARKER NAMES
# ============================================================

map_name_counts <- dart_map[
  MarkerName != "" &
    !is.na(MarkerName),
  .N,
  by = MarkerName
]

duplicate_map_names <- map_name_counts[
  N > 1
]

cat(
  "\nDuplicate MarkerName values:",
  nrow(duplicate_map_names),
  "\n"
)


# ============================================================
# 7. CREATE EXACT-NAME LOOKUP
#
# Do NOT extract clone IDs or truncate model MarkerIDs here.
# This step uses exact MarkerName only.
# ============================================================

dart_map_small <- dart_map[
  ,
  .(
    MarkerID = MarkerName,
    DArT_map_chr,
    DArT_position_cM,
    DArT_map_sequence,
    DArT_map_has_sequence
  )
]


# ============================================================
# 8. IF DUPLICATES EXIST, KEEP THEM OUT OF AUTOMATIC
#    EXACT-NAME ASSIGNMENT UNTIL REVIEW
# ============================================================

duplicate_names <- duplicate_map_names$MarkerName

dart_map_unique_name <- dart_map_small[
  !MarkerID %in% duplicate_names
]


# ============================================================
# 9. MERGE WITH ALL 17,694 MODEL MARKERS
# ============================================================

master_step8 <- merge(
  master,
  dart_map_unique_name,
  by = "MarkerID",
  all.x = TRUE,
  sort = FALSE
)

setorder(
  master_step8,
  model_order
)


# ============================================================
# 10. EXACT DArT CONSENSUS-MAP NAME MATCH FLAG
# ============================================================

master_step8[
  ,
  has_exact_DArT_map_name :=
    !is.na(DArT_map_chr) |
    !is.na(DArT_map_sequence)
]


# ============================================================
# 11. SUMMARY FOR ALL MODEL MARKERS
# ============================================================

cat("\n========================================\n")
cat("ALL 17,694 MODEL MARKERS\n")
cat("========================================\n")

cat(
  "Total model markers:",
  nrow(master_step8),
  "\n"
)

cat(
  "Exact DArT consensus-map MarkerName matches:",
  sum(master_step8$has_exact_DArT_map_name),
  "\n"
)

cat(
  "Exact DArT-map matches with usable sequence:",
  sum(
    master_step8$has_exact_DArT_map_name &
      master_step8$DArT_map_has_sequence,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 12. IMPORTANT: LOOK ONLY AT THE 12,662 MARKERS
#     WITHOUT EXACT MOESM6 FULL-ID MAPPING
# ============================================================

unmapped_moesm6 <- master_step8[
  has_exact_MOESM6 == FALSE
]

cat("\n========================================\n")
cat("MARKERS WITHOUT EXACT MOESM6 MAPPING\n")
cat("========================================\n")

cat(
  "Total without exact MOESM6:",
  nrow(unmapped_moesm6),
  "\n"
)

cat(
  "Exact DArT consensus-map name matches:",
  sum(
    unmapped_moesm6$has_exact_DArT_map_name
  ),
  "\n"
)

cat(
  "Those with usable DArT-map sequence:",
  sum(
    unmapped_moesm6$has_exact_DArT_map_name &
      unmapped_moesm6$DArT_map_has_sequence,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 13. NEW SEQUENCE RECOVERY
#
# These are especially important:
# no exact MOESM6 mapping
# no raw DArTseq sequence
# BUT sequence recovered from consensus map
# ============================================================

new_sequence_recovery <- master_step8[
  has_exact_MOESM6 == FALSE &
    has_raw_DArTseq == FALSE &
    has_exact_DArT_map_name == TRUE &
    DArT_map_has_sequence == TRUE
]


cat("\n========================================\n")
cat("NEW SEQUENCE RECOVERY\n")
cat("========================================\n")

cat(
  "Markers newly gaining a sequence:",
  nrow(new_sequence_recovery),
  "\n"
)


# ============================================================
# 14. INDEPENDENT CHROMOSOME EVIDENCE FOR THE 503
#     PREVIOUSLY BLASTED MARKERS
# ============================================================

blast_503_with_map <- master_step8[
  has_raw_DArTseq == TRUE &
    has_exact_MOESM6 == FALSE
]

cat("\n========================================\n")
cat("DArT MAP SUPPORT FOR PREVIOUS 503 BLAST MARKERS\n")
cat("========================================\n")

cat(
  "Previous BLAST group:",
  nrow(blast_503_with_map),
  "\n"
)

cat(
  "Have exact consensus-map name match:",
  sum(
    blast_503_with_map$has_exact_DArT_map_name
  ),
  "\n"
)

cat(
  "Have consensus-map chromosome:",
  sum(
    !is.na(blast_503_with_map$DArT_map_chr) &
      blast_503_with_map$DArT_map_chr != ""
  ),
  "\n"
)


# ============================================================
# 15. CONSENSUS-MAP CHROMOSOME DISTRIBUTION
# ============================================================

cat("\nDArT-map chromosome distribution among exact matches:\n")

print(
  table(
    master_step8[
      has_exact_DArT_map_name == TRUE,
      DArT_map_chr
    ],
    useNA = "ifany"
  )
)


# ============================================================
# 16. SAVE UPDATED MASTER TABLE
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

master_file_step8 <- file.path(
  reference_dir,
  "STEP8_MODEL_MARKER_MASTER_WITH_DArT_CONSENSUS_MAP.csv"
)

fwrite(
  master_step8,
  master_file_step8
)


# ============================================================
# 17. SAVE NEWLY RECOVERED SEQUENCE MARKERS
# ============================================================

new_sequence_file <- file.path(
  reference_dir,
  "STEP8_NEW_SEQUENCE_RECOVERY_FROM_DArT_MAP.csv"
)

fwrite(
  new_sequence_recovery,
  new_sequence_file
)


# ============================================================
# 18. SAVE DUPLICATE-NAME AUDIT
# ============================================================

duplicate_file <- file.path(
  reference_dir,
  "STEP8_DArT_MAP_DUPLICATE_MARKERNAMES.csv"
)

fwrite(
  duplicate_map_names,
  duplicate_file
)


cat("\n========================================\n")
cat("FILES SAVED\n")
cat("========================================\n")

cat(master_file_step8, "\n")
cat(new_sequence_file, "\n")
cat(duplicate_file, "\n")


cat("\n========================================\n")
cat("STEP 8 FINISHED\n")
cat("========================================\n")
