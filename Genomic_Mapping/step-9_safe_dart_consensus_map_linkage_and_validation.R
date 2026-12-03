# ============================================================
# STEP 9 — SAFE DArT CONSENSUS-MAP LINKAGE
#           + SEQUENCE/CHROMOSOME VALIDATION
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 9 — SAFE CLONE-ID LINKAGE\n")
cat("========================================\n")


# ============================================================
# 1. LOAD INPUTS FROM PREVIOUS WORKFLOW STEPS
# ============================================================

if (!exists("root")) {
  stop(
    "Project root is not defined. Define 'root' in your project configuration before running this script."
  )
}

reference_dir <- file.path(
  root,
  "reference"
)

step8_master_file <- file.path(
  reference_dir,
  "STEP8_MODEL_MARKER_MASTER_WITH_DArT_CONSENSUS_MAP.csv"
)

consensus_file <- file.path(
  root,
  "Chromosome_and_Position_Information.csv"
)

step5_summary_file <- file.path(
  reference_dir,
  "STEP5_503_BLAST_QUERY_SUMMARY.csv"
)

if (!file.exists(step8_master_file)) {
  stop(
    "Step 8 master table not found: ",
    step8_master_file
  )
}

if (!file.exists(consensus_file)) {
  stop(
    "DArT consensus-map input not found: ",
    consensus_file
  )
}

# Load the saved Step 8 master table.
master <- fread(
  step8_master_file,
  showProgress = TRUE
)

# Load the consensus map used in Step 8.
dart_map <- fread(
  consensus_file,
  showProgress = TRUE
)

# Load the Step 5 BLAST summary when available.
if (file.exists(step5_summary_file)) {
  query_summary <- fread(
    step5_summary_file,
    showProgress = TRUE
  )
} else if (!exists("query_summary")) {
  query_summary <- NULL
  message(
    "Step 5 query summary was not found. ",
    "RefSeq chromosome validation will be skipped."
  )
}

# Check required columns in the Step 8 master table.
required_master_cols <- c(
  "MarkerID",
  "model_order",
  "has_exact_MOESM6",
  "MOESM6_Chr",
  "has_raw_DArTseq",
  "DArT_AlleleSequence",
  "DArT_SnpPosition"
)

missing_master_cols <- setdiff(
  required_master_cols,
  names(master)
)

if (length(missing_master_cols) > 0) {
  stop(
    "Required columns missing from Step 8 master table: ",
    paste(missing_master_cols, collapse = ", ")
  )
}

# Check required columns in the consensus map.
required_map_cols <- c(
  "MarkerName",
  "Chromosome",
  "Position",
  "Sequence"
)

missing_map_cols <- setdiff(
  required_map_cols,
  names(dart_map)
)

if (length(missing_map_cols) > 0) {
  stop(
    "Required columns missing from DArT consensus map: ",
    paste(missing_map_cols, collapse = ", ")
  )
}


# ============================================================
# 2. FUNCTION: EXTRACT ALL DArT CLONE IDs FROM MODEL MarkerID
#
# Examples:
#
# 1000432|F|0--26:G>C
#     -> 1000432
#
# 1094469|F|0--1127014|F|0--65:A>C
#     -> 1094469 ; 1127014
#
# We deliberately do NOT automatically choose one from a
# composite marker.
# ============================================================

extract_clone_ids <- function(x) {

  if (is.na(x) || !nzchar(trimws(x))) {
    return(character(0))
  }

  hits <- regmatches(
    x,
    gregexpr(
      "[0-9]+(?=\\|[FR]\\|)",
      x,
      perl = TRUE
    )
  )[[1]]

  if (
    length(hits) == 1 &&
    hits[1] == ""
  ) {
    return(character(0))
  }

  unique(hits)
}


# ============================================================
# 3. PARSE ALL MODEL MARKERS
# ============================================================

parsed_list <- lapply(
  master$MarkerID,
  extract_clone_ids
)

model_clone_audit <- data.table(
  MarkerID = master$MarkerID,
  model_order = master$model_order
)

model_clone_audit[
  ,
  n_clone_candidates :=
    lengths(parsed_list)
]

model_clone_audit[
  ,
  clone_candidates :=
    vapply(
      parsed_list,
      function(x) {
        if (length(x) == 0) {
          NA_character_
        } else {
          paste(x, collapse = ";")
        }
      },
      character(1)
    )
]

model_clone_audit[
  ,
  safe_single_clone_id :=
    vapply(
      parsed_list,
      function(x) {
        if (length(x) == 1) {
          x[1]
        } else {
          NA_character_
        }
      },
      character(1)
    )
]


cat("\n========================================\n")
cat("MODEL ID STRUCTURE\n")
cat("========================================\n")

cat(
  "Total model markers:",
  nrow(model_clone_audit),
  "\n"
)

cat(
  "Safe single-clone markers:",
  sum(model_clone_audit$n_clone_candidates == 1),
  "\n"
)

cat(
  "Composite markers (>1 clone candidate):",
  sum(model_clone_audit$n_clone_candidates > 1),
  "\n"
)

cat(
  "Markers with no parsable clone ID:",
  sum(model_clone_audit$n_clone_candidates == 0),
  "\n"
)

cat("\nClone-candidate-count distribution:\n")

print(
  table(
    model_clone_audit$n_clone_candidates
  )
)


# ============================================================
# 4. PREPARE DArT CONSENSUS MAP
# ============================================================

dart_safe <- copy(dart_map)

dart_safe[
  ,
  map_clone_id :=
    trimws(
      as.character(MarkerName)
    )
]

dart_safe[
  ,
  map_chr :=
    trimws(
      as.character(Chromosome)
    )
]

dart_safe[
  ,
  map_chr_norm :=
    gsub(
      "\\s+",
      "",
      sub(
        "^chr",
        "",
        map_chr,
        ignore.case = TRUE
      )
    )
]

dart_safe[
  ,
  map_position_cM :=
    suppressWarnings(
      as.numeric(Position)
    )
]

dart_safe[
  ,
  map_sequence :=
    toupper(
      gsub(
        "\\s+",
        "",
        as.character(Sequence)
      )
    )
]

dart_safe[
  ,
  map_sequence_valid :=
    !is.na(map_sequence) &
    map_sequence != "" &
    grepl(
      "^[ACGTN]+$",
      map_sequence
    )
]


# ============================================================
# 5. VERIFY DArT MAP MarkerName UNIQUENESS
# ============================================================

dart_name_counts <- dart_safe[
  !is.na(map_clone_id) &
    map_clone_id != "",
  .N,
  by = map_clone_id
]

duplicate_dart_ids <- dart_name_counts[
  N > 1
]

cat(
  "\nDuplicate consensus-map clone IDs:",
  nrow(duplicate_dart_ids),
  "\n"
)

# Exclude duplicated and blank clone IDs from automatic
# one-to-one linkage. They remain documented in the audit.
duplicate_clone_ids <- duplicate_dart_ids$map_clone_id

dart_safe_unique <- dart_safe[
  !is.na(map_clone_id) &
    map_clone_id != "" &
    !map_clone_id %in% duplicate_clone_ids
]


# ============================================================
# 6. AUTOMATIC JOIN ONLY FOR SAFE SINGLE-CLONE MODEL MARKERS
# ============================================================

safe_model <- model_clone_audit[
  n_clone_candidates == 1
]

safe_link <- merge(
  safe_model,
  dart_safe_unique[
    ,
    .(
      map_clone_id,
      map_chr,
      map_chr_norm,
      map_position_cM,
      map_sequence,
      map_sequence_valid
    )
  ],
  by.x = "safe_single_clone_id",
  by.y = "map_clone_id",
  all.x = TRUE,
  sort = FALSE
)

safe_link[
  ,
  has_DArT_map_match :=
    (
      !is.na(map_chr) &
      map_chr != ""
    ) |
    (
      !is.na(map_sequence_valid) &
      map_sequence_valid
    )
]

setorder(
  safe_link,
  model_order
)


cat("\n========================================\n")
cat("SAFE SINGLE-CLONE LINKAGE\n")
cat("========================================\n")

cat(
  "Safe single-clone markers:",
  nrow(safe_link),
  "\n"
)

cat(
  "Safe markers found in DArT map:",
  sum(safe_link$has_DArT_map_match, na.rm = TRUE),
  "\n"
)

cat(
  "Safe matches with usable sequence:",
  sum(
    safe_link$has_DArT_map_match &
      safe_link$map_sequence_valid,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 7. ATTACH EXISTING MODEL INFORMATION
# ============================================================

safe_link <- merge(
  safe_link,
  master[
    ,
    .(
      MarkerID,
      has_exact_MOESM6,
      MOESM6_Chr,
      has_raw_DArTseq,
      DArT_AlleleSequence,
      DArT_SnpPosition
    )
  ],
  by = "MarkerID",
  all.x = TRUE,
  sort = FALSE
)

setorder(
  safe_link,
  model_order
)


# ============================================================
# 8. CLEAN RAW DArTSEQ SEQUENCE
# ============================================================

safe_link[
  ,
  raw_sequence :=
    toupper(
      gsub(
        "\\s+",
        "",
        as.character(DArT_AlleleSequence)
      )
    )
]


# ============================================================
# 9. REVERSE-COMPLEMENT FUNCTION
# ============================================================

reverse_complement <- function(seq) {

  if (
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
        ""
      )[[1]]
    ),
    collapse = ""
  )
}


# ============================================================
# 10. HAMMING-DISTANCE FUNCTION
# ============================================================

hamming_distance <- function(a, b) {

  if (
    is.na(a) ||
    is.na(b) ||
    nchar(a) != nchar(b)
  ) {
    return(NA_integer_)
  }

  aa <- strsplit(a, "")[[1]]
  bb <- strsplit(b, "")[[1]]

  sum(aa != bb)
}


# ============================================================
# 11. SEQUENCE VALIDATION WHERE BOTH SOURCES HAVE SEQUENCE
# ============================================================

sequence_validation <- safe_link[
  has_raw_DArTseq == TRUE &
    map_sequence_valid == TRUE
]

sequence_validation[
  ,
  map_sequence_revcomp :=
    vapply(
      map_sequence,
      reverse_complement,
      character(1)
    )
]

sequence_validation[
  ,
  mismatch_direct :=
    mapply(
      hamming_distance,
      raw_sequence,
      map_sequence
    )
]

sequence_validation[
  ,
  mismatch_revcomp :=
    mapply(
      hamming_distance,
      raw_sequence,
      map_sequence_revcomp
    )
]

sequence_validation[
  ,
  minimum_mismatch :=
    pmin(
      mismatch_direct,
      mismatch_revcomp,
      na.rm = TRUE
    )
]

# pmin(..., na.rm = TRUE) returns Inf when both comparisons
# are NA (for example, when both sequence lengths differ).
# Convert that result to NA rather than misclassifying it.
sequence_validation[
  !is.finite(minimum_mismatch),
  minimum_mismatch := NA_integer_
]

sequence_validation[
  ,
  sequence_orientation :=
    fifelse(
      is.na(mismatch_direct) & is.na(mismatch_revcomp),
      NA_character_,
      fifelse(
        is.na(mismatch_revcomp) |
          (
            !is.na(mismatch_direct) &
            mismatch_direct <= mismatch_revcomp
          ),
        "DIRECT",
        "REVERSE_COMPLEMENT"
      )
    )
]

sequence_validation[
  ,
  sequence_relation :=
    fifelse(
      is.na(minimum_mismatch),
      NA_character_,
      fifelse(
        minimum_mismatch == 0,
        "EXACT_TAG_MATCH",
        fifelse(
          minimum_mismatch == 1,
          "ONE_BASE_DIFFERENCE",
          "OTHER_SEQUENCE_DIFFERENCE"
        )
      )
    )
]


cat("\n========================================\n")
cat("RAW DArTSEQ vs CONSENSUS-MAP SEQUENCE\n")
cat("========================================\n")

cat(
  "Markers with sequences in both resources:",
  nrow(sequence_validation),
  "\n"
)

cat("\nSequence relationship:\n")

print(
  table(
    sequence_validation$sequence_relation,
    useNA = "ifany"
  )
)

cat("\nOrientation:\n")

print(
  table(
    sequence_validation$sequence_orientation,
    useNA = "ifany"
  )
)


# ============================================================
# 12. CHROMOSOME VALIDATION AGAINST EXACT MOESM6
# ============================================================

chr_validation_moesm6 <- safe_link[
  has_exact_MOESM6 == TRUE &
    has_DArT_map_match == TRUE &
    !is.na(MOESM6_Chr) &
    MOESM6_Chr != "" &
    !is.na(map_chr_norm) &
    map_chr_norm != ""
]

chr_validation_moesm6[
  ,
  chromosome_match :=
    MOESM6_Chr == map_chr_norm
]


cat("\n========================================\n")
cat("DArT MAP vs EXACT MOESM6 CHROMOSOME\n")
cat("========================================\n")

cat(
  "Comparable markers:",
  nrow(chr_validation_moesm6),
  "\n"
)

cat(
  "Chromosome agreement:",
  sum(
    chr_validation_moesm6$chromosome_match,
    na.rm = TRUE
  ),
  "/",
  nrow(chr_validation_moesm6),
  "\n"
)

if (nrow(chr_validation_moesm6) > 0) {

  cat(
    "Agreement percentage:",
    round(
      100 *
        mean(
          chr_validation_moesm6$chromosome_match,
          na.rm = TRUE
        ),
      2
    ),
    "%\n"
  )
}


# ============================================================
# 13. VALIDATE AGAINST EXACT-UNIQUE REFSEQ BLAST GROUP
# ============================================================

chr_validation_refseq <- NULL

if (!is.null(query_summary)) {

  refseq_exact <- query_summary[
    mapping_class_initial ==
      "EXACT_UNIQUE_REFSEQ_MATCH",
    .(
      MarkerID,
      RefSeq_chr = best_chr
    )
  ]

  chr_validation_refseq <- merge(
    safe_link[
      has_DArT_map_match == TRUE
    ],
    refseq_exact,
    by = "MarkerID"
  )

  chr_validation_refseq[
    ,
    chromosome_match :=
      map_chr_norm == RefSeq_chr
  ]

  cat("\n========================================\n")
  cat("DArT MAP vs EXACT-UNIQUE REFSEQ\n")
  cat("========================================\n")

  cat(
    "Comparable markers:",
    nrow(chr_validation_refseq),
    "\n"
  )

  cat(
    "Chromosome agreement:",
    sum(
      chr_validation_refseq$chromosome_match,
      na.rm = TRUE
    ),
    "/",
    nrow(chr_validation_refseq),
    "\n"
  )
}


# ============================================================
# 14. NEW SEQUENCE-RECOVERY CANDIDATES
#
# These have:
#   no raw DArTseq sequence
#   but safe one-to-one consensus-map clone link
#   and usable consensus-map DNA sequence.
#
# These are candidates for later BLAST.
# ============================================================

new_map_sequence_candidates <- safe_link[
  has_raw_DArTseq == FALSE &
    has_DArT_map_match == TRUE &
    map_sequence_valid == TRUE
]


cat("\n========================================\n")
cat("NEW CONSENSUS-MAP SEQUENCE CANDIDATES\n")
cat("========================================\n")

cat(
  "Markers newly gaining candidate sequence:",
  nrow(new_map_sequence_candidates),
  "\n"
)

cat(
  "Among them, no exact MOESM6 mapping:",
  sum(
    new_map_sequence_candidates$has_exact_MOESM6 == FALSE,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 15. COMPOSITE MARKER AUDIT
#
# DO NOT automatically map these.
# ============================================================

composite_markers <- model_clone_audit[
  n_clone_candidates > 1
]

cat("\n========================================\n")
cat("COMPOSITE MARKERS\n")
cat("========================================\n")

cat(
  "Composite model markers:",
  nrow(composite_markers),
  "\n"
)

if (nrow(composite_markers) > 0) {

  cat("\nFirst 20 composite examples:\n")

  print(
    composite_markers[
      1:min(20, .N),
      .(
        MarkerID,
        n_clone_candidates,
        clone_candidates
      )
    ]
  )
}


# ============================================================
# 16. SAVE AUDIT TABLES
# ============================================================

fwrite(
  model_clone_audit,
  file.path(
    reference_dir,
    "STEP9_MODEL_MARKER_CLONE_PARSE_AUDIT.csv"
  )
)

fwrite(
  safe_link,
  file.path(
    reference_dir,
    "STEP9_SAFE_SINGLE_CLONE_DArT_MAP_LINKS.csv"
  )
)

fwrite(
  sequence_validation,
  file.path(
    reference_dir,
    "STEP9_RAW_vs_CONSENSUS_SEQUENCE_VALIDATION.csv"
  )
)

fwrite(
  chr_validation_moesm6,
  file.path(
    reference_dir,
    "STEP9_DArT_vs_MOESM6_CHROMOSOME_VALIDATION.csv"
  )
)

if (!is.null(chr_validation_refseq)) {
  fwrite(
    chr_validation_refseq,
    file.path(
      reference_dir,
      "STEP9_DArT_vs_REFSEQ_CHROMOSOME_VALIDATION.csv"
    )
  )
}

fwrite(
  new_map_sequence_candidates,
  file.path(
    reference_dir,
    "STEP9_NEW_MAP_SEQUENCE_CANDIDATES.csv"
  )
)

fwrite(
  composite_markers,
  file.path(
    reference_dir,
    "STEP9_COMPOSITE_MARKERS_DO_NOT_AUTOMAP.csv"
  )
)

fwrite(
  duplicate_dart_ids,
  file.path(
    reference_dir,
    "STEP9_DUPLICATE_DART_MAP_CLONE_IDS.csv"
  )
)


cat("\n========================================\n")
cat("STEP 9 FINISHED — FILES SAVED\n")
cat("========================================\n")
