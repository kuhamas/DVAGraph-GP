# ============================================================
# STEP 16 — RECOVER COMPOSITE-MARKER COMPONENT SEQUENCES
#            FROM RAW DArTseq AND MOESM6
# ============================================================
#
# PURPOSE
# For the 3,228 composite model features (expected 6,456
# component occurrences):
#
# 1. Search each component clone ID in raw DArTseq metadata.
# 2. Search each component clone ID in the MOESM6 Hexaploid table.
# 3. Count marker rows, SNP positions, and distinct DNA sequences.
# 4. Identify clone IDs with one unambiguous recovered sequence.
# 5. Detect conflicting and multiple-sequence cases.
#
# IMPORTANT
# This step recovers DNA TAG information.
# It does NOT assign a physical SNP locus or physical coordinate.
# Genetic/map information is not used to infer a physical bp here.
#
# INPUT
# - Step 15 component-level audit.
# - Raw DArTseq marker metadata CSV.
# - MOESM6 supplementary Excel workbook.
#
# OUTPUT
# - Unique-clone resource audit.
# - Full component-occurrence resource audit.
# - Safe recovered component sequences.
# - Conflicting sequence cases.
# - Multiple-sequence cases.
#
# Replace "yourpath" with the local project directory.
# ============================================================

library(data.table)
library(readxl)

cat("\n========================================\n")
cat("STEP 16 — COMPOSITE COMPONENT RECOVERY\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT ROOT AND FILE PATHS
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

# This is the component-level output created by Step 15.
COMPONENT_FILE <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv"
)

RAW_DART_FILE <- file.path(
  PROJECT_ROOT,
  "SEQ_SNPs_Extract_iranian_2440samples_102474markers.csv"
)

MOESM6_FILE <- file.path(
  PROJECT_ROOT,
  "41467_2020_18404_MOESM6_ESM.xlsx"
)

EXPECTED_COMPONENT_ROWS <- 6456L


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

if (!dir.exists(REFERENCE_DIR)) {
  stop(
    "Reference directory was not found: ",
    REFERENCE_DIR
  )
}

cat(
  "Step 15 component audit exists:",
  file.exists(COMPONENT_FILE),
  "\n"
)

cat(
  "Raw DArTseq file exists:",
  file.exists(RAW_DART_FILE),
  "\n"
)

cat(
  "MOESM6 workbook exists:",
  file.exists(MOESM6_FILE),
  "\n"
)

if (!file.exists(COMPONENT_FILE)) {
  stop(
    "Step 15 component-level audit was not found. ",
    "Run Step 15 first or verify the input filename."
  )
}

if (!file.exists(RAW_DART_FILE)) {
  stop("Raw DArTseq file was not found.")
}

if (!file.exists(MOESM6_FILE)) {
  stop("MOESM6 workbook was not found.")
}


# ============================================================
# 3. READ AND VALIDATE STEP 15 COMPONENT AUDIT
# ============================================================

components <- fread(
  COMPONENT_FILE,
  showProgress = TRUE
)

required_component_columns <- c(
  "MarkerID",
  "model_order",
  "component_index",
  "component_clone_id"
)

missing_component_columns <- setdiff(
  required_component_columns,
  names(components)
)

if (length(missing_component_columns) > 0L) {
  stop(
    "Step 15 component audit is missing required columns: ",
    paste(missing_component_columns, collapse = ", ")
  )
}

# Clone IDs must remain character strings; never coerce them
# to numeric because identifiers are labels, not quantities.
components[
  ,
  component_clone_id := trimws(
    as.character(component_clone_id)
  )
]

if (anyNA(components$component_clone_id) ||
    any(components$component_clone_id == "")) {
  stop(
    "Step 15 component audit contains missing or empty clone IDs."
  )
}

if (nrow(components) != EXPECTED_COMPONENT_ROWS) {
  stop(
    "Expected ",
    EXPECTED_COMPONENT_ROWS,
    " component occurrences but found ",
    nrow(components),
    ". Confirm that the Step 15 audit is the correct input."
  )
}

cat("\n========================================\n")
cat("COMPOSITE COMPONENT INPUT\n")
cat("========================================\n")

cat(
  "Component occurrences:",
  nrow(components),
  "\n"
)

cat(
  "Unique component clone IDs:",
  uniqueN(components$component_clone_id),
  "\n"
)


# ============================================================
# 4. READ RAW DArTseq MARKER METADATA ONLY
#
# Do not load the 2,440 sample genotype columns.
# The skip string identifies the metadata header row.
# ============================================================

cat("\nReading raw DArTseq marker metadata...\n")

raw_dart <- fread(
  RAW_DART_FILE,
  skip = "MarkerID,AlleleSequence,SNP,SnpPosition",
  select = c(
    "MarkerID",
    "AlleleSequence",
    "SNP",
    "SnpPosition"
  ),
  showProgress = TRUE
)

required_raw_columns <- c(
  "MarkerID",
  "AlleleSequence",
  "SNP",
  "SnpPosition"
)

missing_raw_columns <- setdiff(
  required_raw_columns,
  names(raw_dart)
)

if (length(missing_raw_columns) > 0L) {
  stop(
    "Raw DArTseq metadata is missing required columns: ",
    paste(missing_raw_columns, collapse = ", ")
  )
}

cat(
  "Raw DArTseq marker rows:",
  nrow(raw_dart),
  "\n"
)


# ============================================================
# 5. CLEAN RAW DArTseq INFORMATION
# ============================================================

raw_dart[
  ,
  Raw_MarkerID := trimws(
    as.character(MarkerID)
  )
]

raw_dart[
  ,
  Raw_clone_id := trimws(
    sub("\\|.*$", "", Raw_MarkerID)
  )
]

raw_dart[
  ,
  Raw_clone_id := as.character(Raw_clone_id)
]

raw_dart[
  ,
  Raw_sequence := toupper(
    gsub(
      "\\s+",
      "",
      as.character(AlleleSequence)
    )
  )
]

raw_dart[
  is.na(Raw_sequence) | Raw_sequence == "",
  Raw_sequence := NA_character_
]

raw_dart[
  ,
  Raw_sequence_valid :=
    !is.na(Raw_sequence) &
    grepl("^[ACGTN]+$", Raw_sequence)
]

raw_dart[
  ,
  Raw_SnpPosition := suppressWarnings(
    as.integer(SnpPosition)
  )
]

# Remove rows that cannot be assigned to a clone ID.
raw_dart[
  is.na(Raw_clone_id) | Raw_clone_id == "",
  Raw_clone_id := NA_character_
]


# ============================================================
# 6. RAW DArTseq CLONE-LEVEL SUMMARY
# ============================================================

raw_marker_counts <- raw_dart[
  !is.na(Raw_clone_id),
  .(
    raw_marker_rows = .N,

    raw_unique_snp_positions = uniqueN(
      Raw_SnpPosition[!is.na(Raw_SnpPosition)]
    )
  ),
  by = Raw_clone_id
]

# One row per distinct valid clone-sequence combination.
raw_sequences_unique <- unique(
  raw_dart[
    Raw_sequence_valid == TRUE &
      !is.na(Raw_clone_id),
    .(
      Raw_clone_id,
      Raw_sequence
    )
  ]
)

raw_sequence_summary <- raw_sequences_unique[
  ,
  .(
    raw_unique_sequences = .N,

    raw_single_sequence = if (.N == 1L) {
      Raw_sequence[1]
    } else {
      NA_character_
    }
  ),
  by = Raw_clone_id
]

raw_clone_summary <- merge(
  raw_marker_counts,
  raw_sequence_summary,
  by = "Raw_clone_id",
  all.x = TRUE,
  sort = FALSE
)

raw_clone_summary[
  is.na(raw_unique_sequences),
  raw_unique_sequences := 0L
]


# ============================================================
# 7. READ MOESM6 HEXAPLOID TABLE
# ============================================================

cat("\nReading MOESM6 Hexaploid table...\n")

moesm6 <- as.data.table(
  read_excel(
    MOESM6_FILE,
    sheet = "Hexaploid"
  )
)

cat(
  "MOESM6 marker rows:",
  nrow(moesm6),
  "\n"
)

# The supplementary workbook has used the spelling
# "Chromossome" in the source code supplied for this workflow.
# Accept "Chromosome" as an alternative if that is the actual
# column heading in the downloaded workbook.
if ("Chromossome" %in% names(moesm6)) {
  MOESM6_CHROMOSOME_COLUMN <- "Chromossome"
} else if ("Chromosome" %in% names(moesm6)) {
  MOESM6_CHROMOSOME_COLUMN <- "Chromosome"
} else {
  stop(
    "MOESM6 Hexaploid table has neither 'Chromossome' ",
    "nor 'Chromosome' column. Inspect the workbook headers."
  )
}

required_moesm6_columns <- c(
  "Marker ID",
  "Sequence",
  "Position",
  MOESM6_CHROMOSOME_COLUMN
)

missing_moesm6_columns <- setdiff(
  required_moesm6_columns,
  names(moesm6)
)

if (length(missing_moesm6_columns) > 0L) {
  stop(
    "MOESM6 Hexaploid table is missing required columns: ",
    paste(missing_moesm6_columns, collapse = ", ")
  )
}


# ============================================================
# 8. CLEAN MOESM6
# ============================================================

moesm6[
  ,
  MOESM6_MarkerID := trimws(
    as.character(`Marker ID`)
  )
]

moesm6[
  ,
  MOESM6_clone_id := trimws(
    sub("\\|.*$", "", MOESM6_MarkerID)
  )
]

moesm6[
  ,
  MOESM6_clone_id := as.character(MOESM6_clone_id)
]

moesm6[
  ,
  MOESM6_sequence := toupper(
    gsub(
      "\\s+",
      "",
      as.character(Sequence)
    )
  )
]

moesm6[
  is.na(MOESM6_sequence) | MOESM6_sequence == "",
  MOESM6_sequence := NA_character_
]

moesm6[
  ,
  MOESM6_sequence_valid :=
    !is.na(MOESM6_sequence) &
    grepl("^[ACGTN]+$", MOESM6_sequence)
]

moesm6[
  ,
  MOESM6_chr := gsub(
    "\\s+",
    "",
    sub(
      "^chr",
      "",
      trimws(
        as.character(
          moesm6[[MOESM6_CHROMOSOME_COLUMN]]
        )
      ),
      ignore.case = TRUE
    )
  )
]

moesm6[
  is.na(MOESM6_chr) | MOESM6_chr == "",
  MOESM6_chr := NA_character_
]

moesm6[
  ,
  MOESM6_position_original := suppressWarnings(
    as.numeric(Position)
  )
]

moesm6[
  is.na(MOESM6_clone_id) | MOESM6_clone_id == "",
  MOESM6_clone_id := NA_character_
]


# ============================================================
# 9. MOESM6 CLONE-LEVEL SUMMARY
# ============================================================

moesm6_marker_counts <- moesm6[
  !is.na(MOESM6_clone_id),
  .(
    moesm6_marker_rows = .N,

    moesm6_unique_chromosomes = uniqueN(
      MOESM6_chr[
        !is.na(MOESM6_chr) &
          MOESM6_chr != ""
      ]
    )
  ),
  by = MOESM6_clone_id
]

moesm6_sequences_unique <- unique(
  moesm6[
    MOESM6_sequence_valid == TRUE &
      !is.na(MOESM6_clone_id),
    .(
      MOESM6_clone_id,
      MOESM6_sequence
    )
  ]
)

moesm6_sequence_summary <- moesm6_sequences_unique[
  ,
  .(
    moesm6_unique_sequences = .N,

    moesm6_single_sequence = if (.N == 1L) {
      MOESM6_sequence[1]
    } else {
      NA_character_
    }
  ),
  by = MOESM6_clone_id
]

moesm6_clone_summary <- merge(
  moesm6_marker_counts,
  moesm6_sequence_summary,
  by = "MOESM6_clone_id",
  all.x = TRUE,
  sort = FALSE
)

moesm6_clone_summary[
  is.na(moesm6_unique_sequences),
  moesm6_unique_sequences := 0L
]


# ============================================================
# 10. FINAL CLONE-ID TYPE CHECK
# ============================================================

cat("\n========================================\n")
cat("CLONE-ID TYPE CHECK\n")
cat("========================================\n")

cat(
  "component_clone_id:",
  class(components$component_clone_id),
  "\n"
)

cat(
  "Raw_clone_id:",
  class(raw_clone_summary$Raw_clone_id),
  "\n"
)

cat(
  "MOESM6_clone_id:",
  class(moesm6_clone_summary$MOESM6_clone_id),
  "\n"
)

if (
  !is.character(components$component_clone_id) ||
  !is.character(raw_clone_summary$Raw_clone_id) ||
  !is.character(moesm6_clone_summary$MOESM6_clone_id)
) {
  stop("Clone-ID datatype standardization failed.")
}


# ============================================================
# 11. BUILD ONE ROW PER UNIQUE COMPOSITE COMPONENT CLONE
# ============================================================

component_clones <- unique(
  components[
    ,
    .(component_clone_id)
  ]
)

component_clones[
  ,
  component_clone_id := as.character(component_clone_id)
]

cat(
  "\nUnique composite clone IDs entering audit:",
  nrow(component_clones),
  "\n"
)


# ============================================================
# 12. ATTACH RAW DArTseq SUMMARY
# ============================================================

component_clones <- merge(
  component_clones,
  raw_clone_summary,
  by.x = "component_clone_id",
  by.y = "Raw_clone_id",
  all.x = TRUE,
  sort = FALSE
)

cat("Raw DArTseq join completed successfully.\n")


# ============================================================
# 13. ATTACH MOESM6 SUMMARY
# ============================================================

component_clones <- merge(
  component_clones,
  moesm6_clone_summary,
  by.x = "component_clone_id",
  by.y = "MOESM6_clone_id",
  all.x = TRUE,
  sort = FALSE
)

cat("MOESM6 join completed successfully.\n")


# ============================================================
# 14. ZERO-FILL COUNT COLUMNS
# ============================================================

count_cols <- c(
  "raw_marker_rows",
  "raw_unique_sequences",
  "raw_unique_snp_positions",
  "moesm6_marker_rows",
  "moesm6_unique_sequences",
  "moesm6_unique_chromosomes"
)

for (cc in count_cols) {

  if (!cc %in% names(component_clones)) {
    stop("Expected count column was not created: ", cc)
  }

  component_clones[
    is.na(get(cc)),
    (cc) := 0L
  ]
}


# ============================================================
# 15. RESOURCE-PRESENCE FLAGS
# ============================================================

component_clones[
  ,
  found_raw_DArTseq := raw_marker_rows > 0L
]

component_clones[
  ,
  found_MOESM6 := moesm6_marker_rows > 0L
]

component_clones[
  ,
  raw_has_usable_sequence := raw_unique_sequences > 0L
]

component_clones[
  ,
  moesm6_has_usable_sequence := moesm6_unique_sequences > 0L
]


# ============================================================
# 16. REVERSE-COMPLEMENT FUNCTION
# ============================================================

reverse_complement <- function(seq) {

  if (
    length(seq) != 1L ||
    is.na(seq) ||
    seq == ""
  ) {
    return(NA_character_)
  }

  comp <- chartr(
    "ACGTN",
    "TGCAN",
    seq
  )

  paste(
    rev(
      strsplit(
        comp,
        "",
        fixed = TRUE
      )[[1]]
    ),
    collapse = ""
  )
}


# ============================================================
# 17. CHECK RAW DArTseq vs MOESM6 SINGLE-SEQUENCE CONSISTENCY
# ============================================================

component_clones[
  ,
  moesm6_single_sequence_revcomp :=
    vapply(
      moesm6_single_sequence,
      reverse_complement,
      character(1)
    )
]

component_clones[
  ,
  raw_moesm6_sequence_consistent :=
    raw_unique_sequences == 1L &
    moesm6_unique_sequences == 1L &
    (
      raw_single_sequence == moesm6_single_sequence |
      raw_single_sequence == moesm6_single_sequence_revcomp
    )
]


# ============================================================
# 18. CONSERVATIVE RECOVERY CLASSIFICATION
#
# CONSISTENT_SINGLE_SEQUENCE_BOTH:
#   Both resources contain exactly one sequence and they agree
#   directly or as reverse complements.
#
# CONFLICTING_SINGLE_SEQUENCE_BOTH:
#   Both resources contain one sequence, but they disagree.
#
# RAW_SINGLE_SEQUENCE_ONLY:
#   Only raw DArTseq provides exactly one sequence.
#
# MOESM6_SINGLE_SEQUENCE_ONLY:
#   Only MOESM6 provides exactly one sequence.
#
# MULTIPLE_SEQUENCE_CANDIDATES:
#   At least one resource contains more than one distinct sequence.
#
# NO_SEQUENCE_IN_RAW_OR_MOESM6:
#   Neither resource contains a usable sequence.
# ============================================================

component_clones[
  ,
  clone_recovery_class :=
    fifelse(
      raw_unique_sequences > 1L |
        moesm6_unique_sequences > 1L,

      "MULTIPLE_SEQUENCE_CANDIDATES",

      fifelse(
        raw_unique_sequences == 1L &
          moesm6_unique_sequences == 1L &
          raw_moesm6_sequence_consistent == TRUE,

        "CONSISTENT_SINGLE_SEQUENCE_BOTH",

        fifelse(
          raw_unique_sequences == 1L &
            moesm6_unique_sequences == 1L &
            raw_moesm6_sequence_consistent == FALSE,

          "CONFLICTING_SINGLE_SEQUENCE_BOTH",

          fifelse(
            raw_unique_sequences == 1L &
              moesm6_unique_sequences == 0L,

            "RAW_SINGLE_SEQUENCE_ONLY",

            fifelse(
              raw_unique_sequences == 0L &
                moesm6_unique_sequences == 1L,

              "MOESM6_SINGLE_SEQUENCE_ONLY",

              "NO_SEQUENCE_IN_RAW_OR_MOESM6"
            )
          )
        )
      )
    )
]


# ============================================================
# 19. DEFINE SAFE RECOVERED TAG SEQUENCE
#
# Populated only when recovery is unambiguous under the
# classification rules above. This is a DNA tag sequence,
# NOT a physical SNP coordinate or locus assignment.
# ============================================================

component_clones[
  ,
  recovered_tag_sequence :=
    fifelse(
      clone_recovery_class ==
        "CONSISTENT_SINGLE_SEQUENCE_BOTH",

      raw_single_sequence,

      fifelse(
        clone_recovery_class ==
          "RAW_SINGLE_SEQUENCE_ONLY",

        raw_single_sequence,

        fifelse(
          clone_recovery_class ==
            "MOESM6_SINGLE_SEQUENCE_ONLY",

          moesm6_single_sequence,

          NA_character_
        )
      )
    )
]

component_clones[
  ,
  has_safe_recovered_tag :=
    !is.na(recovered_tag_sequence) &
    recovered_tag_sequence != ""
]


# ============================================================
# 20. MAIN RESOURCE-RECOVERY SUMMARY
# ============================================================

cat("\n========================================\n")
cat("COMPOSITE CLONE RESOURCE RECOVERY\n")
cat("========================================\n")

cat(
  "Unique component clone IDs:",
  nrow(component_clones),
  "\n"
)

cat(
  "Found in raw DArTseq:",
  sum(component_clones$found_raw_DArTseq),
  "\n"
)

cat(
  "Found in MOESM6:",
  sum(component_clones$found_MOESM6),
  "\n"
)

cat(
  "Found in either raw DArTseq or MOESM6:",
  sum(
    component_clones$found_raw_DArTseq |
      component_clones$found_MOESM6
  ),
  "\n"
)

cat(
  "Have usable sequence in raw DArTseq:",
  sum(component_clones$raw_has_usable_sequence),
  "\n"
)

cat(
  "Have usable sequence in MOESM6:",
  sum(component_clones$moesm6_has_usable_sequence),
  "\n"
)

cat(
  "Have safe recovered tag sequence:",
  sum(component_clones$has_safe_recovered_tag),
  "\n"
)

cat("\nRecovery classes:\n")

print(
  table(
    component_clones$clone_recovery_class,
    useNA = "ifany"
  )
)


# ============================================================
# 21. RAW DArTseq MULTIPLICITY
# ============================================================

cat("\n========================================\n")
cat("RAW DArTseq CLONE MULTIPLICITY\n")
cat("========================================\n")

cat("\nMarker rows per matched clone:\n")

print(
  table(
    component_clones[
      raw_marker_rows > 0L,
      raw_marker_rows
    ]
  )
)

cat("\nUnique sequences per matched clone:\n")

print(
  table(
    component_clones[
      raw_marker_rows > 0L,
      raw_unique_sequences
    ]
  )
)


# ============================================================
# 22. MOESM6 MULTIPLICITY
# ============================================================

cat("\n========================================\n")
cat("MOESM6 CLONE MULTIPLICITY\n")
cat("========================================\n")

cat("\nMarker rows per matched clone:\n")

print(
  table(
    component_clones[
      moesm6_marker_rows > 0L,
      moesm6_marker_rows
    ]
  )
)

cat("\nUnique sequences per matched clone:\n")

print(
  table(
    component_clones[
      moesm6_marker_rows > 0L,
      moesm6_unique_sequences
    ]
  )
)


# ============================================================
# 23. ATTACH RESULTS TO ALL COMPONENT OCCURRENCES
# ============================================================

component_recovery_full <- merge(
  components,
  component_clones,
  by = "component_clone_id",
  all.x = TRUE,
  sort = FALSE
)

if (nrow(component_recovery_full) != EXPECTED_COMPONENT_ROWS) {
  stop(
    "Unexpected full component-table row count: ",
    nrow(component_recovery_full),
    ". Expected ",
    EXPECTED_COMPONENT_ROWS,
    "."
  )
}

cat("\n========================================\n")
cat("FULL COMPONENT TABLE CHECK\n")
cat("========================================\n")

cat(
  "Expected component occurrences:",
  EXPECTED_COMPONENT_ROWS,
  "\n"
)

cat(
  "Recovered component-table rows:",
  nrow(component_recovery_full),
  "\n"
)


# ============================================================
# 24. CREATE REVIEW SUBSETS
# ============================================================

safe_component_sequences <- component_clones[
  has_safe_recovered_tag == TRUE
]

conflicting_components <- component_clones[
  clone_recovery_class ==
    "CONFLICTING_SINGLE_SEQUENCE_BOTH"
]

multiple_sequence_components <- component_clones[
  clone_recovery_class ==
    "MULTIPLE_SEQUENCE_CANDIDATES"
]


# ============================================================
# 25. SAVE STEP 16 OUTPUTS
# ============================================================

clone_audit_file <- file.path(
  REFERENCE_DIR,
  "STEP16_COMPOSITE_UNIQUE_CLONE_RESOURCE_AUDIT.csv"
)

component_full_file <- file.path(
  REFERENCE_DIR,
  "STEP16_COMPOSITE_COMPONENT_FULL_RESOURCE_AUDIT.csv"
)

safe_sequence_file <- file.path(
  REFERENCE_DIR,
  "STEP16_SAFE_RECOVERED_COMPONENT_SEQUENCES.csv"
)

conflict_file <- file.path(
  REFERENCE_DIR,
  "STEP16_CONFLICTING_COMPONENT_SEQUENCES.csv"
)

multiple_file <- file.path(
  REFERENCE_DIR,
  "STEP16_MULTIPLE_SEQUENCE_COMPONENTS.csv"
)

fwrite(
  component_clones,
  clone_audit_file
)

fwrite(
  component_recovery_full,
  component_full_file
)

fwrite(
  safe_component_sequences,
  safe_sequence_file
)

fwrite(
  conflicting_components,
  conflict_file
)

fwrite(
  multiple_sequence_components,
  multiple_file
)


# ============================================================
# 26. VERIFY OUTPUT FILES
# ============================================================

output_files <- c(
  clone_audit_file,
  component_full_file,
  safe_sequence_file,
  conflict_file,
  multiple_file
)

if (!all(file.exists(output_files))) {
  stop("One or more Step 16 output files were not created.")
}


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 16 FINAL SUMMARY\n")
cat("========================================\n")

cat(
  "Unique component clone IDs:",
  nrow(component_clones),
  "\n"
)

cat(
  "Safe recovered component sequences:",
  nrow(safe_component_sequences),
  "\n"
)

cat(
  "Conflicting single-sequence components:",
  nrow(conflicting_components),
  "\n"
)

cat(
  "Multiple-sequence components:",
  nrow(multiple_sequence_components),
  "\n"
)

cat("\nFiles saved:\n")
cat(clone_audit_file, "\n")
cat(component_full_file, "\n")
cat(safe_sequence_file, "\n")
cat(conflict_file, "\n")
cat(multiple_file, "\n")

cat("\n========================================\n")
cat("STEP 16 FINISHED SUCCESSFULLY\n")
cat("========================================\n")
