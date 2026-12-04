# ============================================================
# STEP 15 — AUDIT 3,228 COMPOSITE MODEL MARKERS
#            USING DArT CONSENSUS-MAP COMPONENT SEQUENCES
# ============================================================
#
# Purpose:
# Decompose composite model MarkerIDs into constituent DArT
# clone IDs, recover component sequences from the DArT consensus
# map, and examine sequence and chromosome relationships.
#
# Scientific safeguards:
# - Composite features are not treated as individual SNPs.
# - Consensus-map positions are genetic coordinates (cM), not bp.
# - Same-tag sequence evidence does not establish a unique SNP bp.
# - No automatic single-coordinate assignment is performed.
#
# Replace "yourpath" with the local project directory.
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 15 — COMPOSITE MARKER AUDIT\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT PATHS AND INPUT FILES
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

# Keep this filename consistent with the Step 9 output and Step 14.
COMPOSITE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP9_COMPOSITE_MARKERS_DO_NOT_AUTOMAP.csv"
)

CONSENSUS_FILE <- file.path(
  PROJECT_ROOT,
  "Chromosome_and_Position_Information.csv"
)

EXPECTED_COMPOSITE_COUNT <- 3228L


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

if (!dir.exists(REFERENCE_DIR)) {
  stop("Reference directory was not found: ", REFERENCE_DIR)
}

if (!file.exists(COMPOSITE_FILE)) {
  stop(
    "Composite-marker input was not found. ",
    "Check the Step 9 output filename and path."
  )
}

if (!file.exists(CONSENSUS_FILE)) {
  stop("DArT consensus-map file was not found.")
}

cat("Composite-marker file exists:", file.exists(COMPOSITE_FILE), "\n")
cat("DArT consensus-map file exists:", file.exists(CONSENSUS_FILE), "\n")


# ============================================================
# 3. READ AND VALIDATE INPUT FILES
# ============================================================

composite <- fread(COMPOSITE_FILE, showProgress = TRUE)
dart_comp <- fread(CONSENSUS_FILE, showProgress = TRUE)

required_composite_columns <- c("MarkerID", "model_order")
missing_composite_columns <- setdiff(
  required_composite_columns,
  names(composite)
)

if (length(missing_composite_columns) > 0L) {
  stop(
    "Composite-marker file is missing: ",
    paste(missing_composite_columns, collapse = ", ")
  )
}

required_map_columns <- c(
  "MarkerName", "Chromosome", "Position", "Sequence"
)

missing_map_columns <- setdiff(
  required_map_columns,
  names(dart_comp)
)

if (length(missing_map_columns) > 0L) {
  stop(
    "DArT consensus map is missing: ",
    paste(missing_map_columns, collapse = ", ")
  )
}

composite[, MarkerID := trimws(as.character(MarkerID))]

if (anyNA(composite$MarkerID) ||
    any(composite$MarkerID == "")) {
  stop("Composite-marker input contains missing or empty MarkerIDs.")
}

if (anyDuplicated(composite$MarkerID)) {
  stop("Composite-marker input contains duplicated MarkerIDs.")
}

if (nrow(composite) != EXPECTED_COMPOSITE_COUNT) {
  stop(
    "Expected ", EXPECTED_COMPOSITE_COUNT,
    " composite markers but found ", nrow(composite), "."
  )
}

cat("\nComposite model markers:", nrow(composite), "\n")


# ============================================================
# 4. EXTRACT CONSTITUENT DArT CLONE IDs
#
# Extract numeric clone IDs immediately followed by |F| or |R|.
# ============================================================

extract_clone_ids <- function(x) {

  if (is.na(x) || x == "") {
    return(character(0))
  }

  hits <- regmatches(
    x,
    gregexpr("[0-9]+(?=\\|[FR]\\|)", x, perl = TRUE)
  )[[1]]

  if (length(hits) == 1L && hits[1] == "") {
    return(character(0))
  }

  unique(hits)
}


# ============================================================
# 5. PARSE COMPOSITE FEATURES AND CHECK COMPONENT COUNTS
# ============================================================

component_lists <- lapply(
  composite$MarkerID,
  extract_clone_ids
)

component_count <- lengths(component_lists)

cat("\n========================================\n")
cat("COMPOSITE ID STRUCTURE\n")
cat("========================================\n")

cat("Composite features:", length(component_lists), "\n")
cat("\nNumber of components per feature:\n")
print(table(component_count))

# The pairwise analysis below compares component 1 with
# component 2. Stop rather than silently ignoring extra
# components or proceeding with incomplete features.
if (any(component_count != 2L)) {
  stop(
    paste0(
      "The pairwise audit requires exactly two unique clone IDs ",
      "per composite feature. Review the component-count ",
      "distribution printed above before continuing."
    )
  )
}


# ============================================================
# 6. CREATE ONE ROW PER FEATURE-COMPONENT
# ============================================================

component_long <- rbindlist(
  lapply(
    seq_len(nrow(composite)),
    function(i) {

      ids <- component_lists[[i]]

      data.table(
        MarkerID = composite$MarkerID[i],
        model_order = composite$model_order[i],
        component_index = seq_along(ids),
        component_clone_id = ids
      )
    }
  ),
  use.names = TRUE,
  fill = TRUE
)

setorder(component_long, model_order, component_index)

cat("\nTotal feature-component rows:", nrow(component_long), "\n")
cat(
  "Unique component clone IDs:",
  uniqueN(component_long$component_clone_id),
  "\n"
)


# ============================================================
# 7. PREPARE DArT CONSENSUS MAP
#
# Position is a genetic map coordinate (cM), not a physical bp.
# ============================================================

dart_comp[, map_clone_id := trimws(as.character(MarkerName))]
dart_comp[, map_chr := trimws(as.character(Chromosome))]

dart_comp[
  ,
  map_chr_norm := gsub(
    "\\s+",
    "",
    sub("^chr", "", map_chr, ignore.case = TRUE)
  )
]

dart_comp[
  is.na(map_chr_norm) | map_chr_norm == "",
  map_chr_norm := NA_character_
]

dart_comp[
  ,
  map_position_cM := suppressWarnings(as.numeric(Position))
]

dart_comp[
  ,
  map_sequence := toupper(
    gsub("\\s+", "", as.character(Sequence))
  )
]

dart_comp[
  is.na(map_sequence) | map_sequence == "",
  map_sequence := NA_character_
]

dart_comp[
  ,
  map_sequence_valid :=
    !is.na(map_sequence) &
    grepl("^[ACGTN]+$", map_sequence)
]


# ============================================================
# 8. VERIFY CONSENSUS-MAP CLONE ID UNIQUENESS
# ============================================================

valid_clone_rows <- dart_comp[
  !is.na(map_clone_id) & map_clone_id != ""
]

dart_clone_counts <- valid_clone_rows[
  ,
  .N,
  by = map_clone_id
]

duplicate_map_clones <- dart_clone_counts[N > 1L]

cat(
  "\nDuplicate DArT consensus clone IDs:",
  nrow(duplicate_map_clones),
  "\n"
)

if (nrow(duplicate_map_clones) > 0L) {
  stop(
    paste0(
      "Duplicate DArT consensus-map clone IDs detected. ",
      "Review them before automatic component assignment."
    )
  )
}


# ============================================================
# 9. JOIN COMPONENTS TO THE DArT CONSENSUS MAP
# ============================================================

dart_comp_small <- valid_clone_rows[
  ,
  .(
    map_clone_id,
    map_chr_norm,
    map_position_cM,
    map_sequence,
    map_sequence_valid
  )
]

component_long <- merge(
  component_long,
  dart_comp_small,
  by.x = "component_clone_id",
  by.y = "map_clone_id",
  all.x = TRUE,
  sort = FALSE
)

setorder(component_long, model_order, component_index)

if (nrow(component_long) != 2L * nrow(composite)) {
  stop(
    "The component-to-map join changed the expected row count. ",
    "Check clone-ID uniqueness and the join."
  )
}

component_long[
  ,
  component_found_in_DArT_map :=
    !is.na(map_chr_norm) | !is.na(map_sequence)
]


# ============================================================
# 10. COMPONENT-LEVEL ACCOUNTING
# ============================================================

cat("\n========================================\n")
cat("COMPONENT-LEVEL RECOVERY\n")
cat("========================================\n")

cat("Total component rows:", nrow(component_long), "\n")

cat(
  "Components found in DArT map:",
  sum(component_long$component_found_in_DArT_map, na.rm = TRUE),
  "\n"
)

cat(
  "Components with usable DNA sequence:",
  sum(component_long$map_sequence_valid, na.rm = TRUE),
  "\n"
)

cat(
  "Components with chromosome information:",
  sum(!is.na(component_long$map_chr_norm), na.rm = TRUE),
  "\n"
)


# ============================================================
# 11. REVERSE-COMPLEMENT FUNCTION
# ============================================================

reverse_complement <- function(seq) {

  if (length(seq) != 1L || is.na(seq) || seq == "") {
    return(NA_character_)
  }

  comp <- chartr("ACGTN", "TGCAN", seq)

  paste(
    rev(strsplit(comp, "", fixed = TRUE)[[1]]),
    collapse = ""
  )
}


# ============================================================
# 12. CONVERT TWO COMPONENTS TO WIDE FORMAT
#
# Pairwise sequence comparison only; no assumption that both
# components represent one physical locus.
# ============================================================

component_pair <- dcast(
  component_long,
  MarkerID + model_order ~ component_index,
  value.var = c(
    "component_clone_id",
    "map_chr_norm",
    "map_position_cM",
    "map_sequence",
    "map_sequence_valid",
    "component_found_in_DArT_map"
  )
)

required_pair_columns <- c(
  "map_sequence_1",
  "map_sequence_2",
  "map_sequence_valid_1",
  "map_sequence_valid_2"
)

if (!all(required_pair_columns %in% names(component_pair))) {
  stop(
    "Expected two component columns were not generated. ",
    "Review parsing and wide-format conversion."
  )
}


# ============================================================
# 13. COMPARE COMPONENT SEQUENCES
# ============================================================

component_pair[
  ,
  both_sequences_available :=
    map_sequence_valid_1 %in% TRUE &
    map_sequence_valid_2 %in% TRUE
]

component_pair[
  ,
  sequence2_revcomp :=
    vapply(map_sequence_2, reverse_complement, character(1))
]

component_pair[
  ,
  components_same_tag :=
    both_sequences_available &
    (
      map_sequence_1 == map_sequence_2 |
      map_sequence_1 == sequence2_revcomp
    )
]

component_pair[
  ,
  components_different_tags :=
    both_sequences_available & !components_same_tag
]


# ============================================================
# 14. EXAMINE CHROMOSOME RELATIONSHIP
#
# Supporting genetic-map information only. Same chromosome
# does not establish physical co-localization.
# ============================================================

component_pair[
  ,
  both_chromosomes_available :=
    !is.na(map_chr_norm_1) &
    map_chr_norm_1 != "" &
    !is.na(map_chr_norm_2) &
    map_chr_norm_2 != ""
]

component_pair[
  ,
  same_DArT_chromosome :=
    both_chromosomes_available &
    map_chr_norm_1 == map_chr_norm_2
]


# ============================================================
# 15. FEATURE-LEVEL CLASSIFICATION
# ============================================================

component_pair[
  ,
  composite_sequence_class :=
    fifelse(
      both_sequences_available & components_same_tag,
      "BOTH_COMPONENTS_SAME_TAG",
      fifelse(
        both_sequences_available & components_different_tags,
        "BOTH_COMPONENTS_DIFFERENT_TAGS",
        fifelse(
          xor(
            map_sequence_valid_1 %in% TRUE,
            map_sequence_valid_2 %in% TRUE
          ),
          "ONE_COMPONENT_SEQUENCE_ONLY",
          "NO_COMPONENT_SEQUENCE"
        )
      )
    )
]


# ============================================================
# 16. MAIN SUMMARY
# ============================================================

cat("\n========================================\n")
cat("COMPOSITE FEATURE SUMMARY\n")
cat("========================================\n")

cat("Composite features:", nrow(component_pair), "\n")

cat("\nComposite sequence classes:\n")
print(table(component_pair$composite_sequence_class, useNA = "ifany"))

cat("\nAmong features where both chromosomes are available:\n")

cat(
  "Both chromosomes available:",
  sum(component_pair$both_chromosomes_available, na.rm = TRUE),
  "\n"
)

cat(
  "Same DArT chromosome:",
  sum(component_pair$same_DArT_chromosome, na.rm = TRUE),
  "\n"
)

cat(
  "Different DArT chromosomes:",
  sum(
    component_pair$both_chromosomes_available &
      !component_pair$same_DArT_chromosome,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 17. SAME-TAG SUBGROUP
# ============================================================

same_tag_features <- component_pair[
  composite_sequence_class == "BOTH_COMPONENTS_SAME_TAG"
]

cat("\n========================================\n")
cat("SAME-TAG COMPOSITE FEATURES\n")
cat("========================================\n")

cat(
  "Features where both clone IDs recover the same DNA tag:",
  nrow(same_tag_features),
  "\n"
)


# ============================================================
# 18. DIFFERENT-TAG SUBGROUP
# ============================================================

different_tag_features <- component_pair[
  composite_sequence_class == "BOTH_COMPONENTS_DIFFERENT_TAGS"
]

cat("\n========================================\n")
cat("DIFFERENT-TAG COMPOSITE FEATURES\n")
cat("========================================\n")

cat(
  "Features where component clones recover different DNA tags:",
  nrow(different_tag_features),
  "\n"
)

if (nrow(different_tag_features) > 0L) {

  cat("\nFirst 20 different-tag examples:\n")

  print(
    different_tag_features[
      1:min(20L, .N),
      .(
        MarkerID,
        component_clone_id_1,
        component_clone_id_2,
        map_chr_norm_1,
        map_chr_norm_2,
        map_position_cM_1,
        map_position_cM_2
      )
    ]
  )
}


# ============================================================
# 19. SAVE AUDIT TABLES
# ============================================================

component_long_file <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv"
)

feature_file <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_FEATURE_CLASSIFICATION.csv"
)

same_tag_file <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_SAME_TAG_FEATURES.csv"
)

different_tag_file <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_DIFFERENT_TAG_FEATURES.csv"
)

fwrite(component_long, component_long_file)
fwrite(component_pair, feature_file)
fwrite(same_tag_features, same_tag_file)
fwrite(different_tag_features, different_tag_file)


# ============================================================
# 20. FINAL OUTPUT CHECK
# ============================================================

output_files <- c(
  component_long_file,
  feature_file,
  same_tag_file,
  different_tag_file
)

if (!all(file.exists(output_files))) {
  stop("One or more Step 15 output files were not created.")
}

cat("\n========================================\n")
cat("STEP 15 FILES SAVED\n")
cat("========================================\n")

cat(component_long_file, "\n")
cat(feature_file, "\n")
cat(same_tag_file, "\n")
cat(different_tag_file, "\n")

cat("\n========================================\n")
cat("STEP 15 FINISHED\n")
cat("========================================\n")
