# ============================================================
# STEP 17 — THREE-SOURCE COMPOSITE-TAG RECONCILIATION
#            AND UNIQUE TAG PREPARATION FOR BLAST
# ============================================================
#
# PROCESS NAME
# Composite-component DNA-tag reconciliation across the
# DArT consensus map, raw DArTseq, and MOESM6.
#
# PURPOSE
# 1. Integrate consensus-map sequence evidence from Step 15
#    with raw-DArTseq/MOESM6 clone-level evidence from Step 16.
# 2. Retain only component tags supported by the predefined
#    conservative cross-resource rules.
# 3. Keep unresolved conflicts and multiple-sequence cases
#    unresolved rather than selecting an arbitrary sequence.
# 4. Canonicalize reverse-complement-equivalent sequences.
# 5. Create one FASTA query per unique canonical DNA tag.
#
# IMPORTANT
# These are composite COMPONENT TAG sequences/loci.
# This step does NOT assign a model SNP base-pair coordinate
# to a composite model feature.
#
# INPUTS
# - STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv
# - STEP16_COMPOSITE_UNIQUE_CLONE_RESOURCE_AUDIT.csv
#
# OUTPUTS
# - Three-source component-clone reconciliation table.
# - Safe component-to-query manifest.
# - Unique BLAST query manifest.
# - FASTA containing one query per unique canonical tag.
#
# Replace "yourpath" with the local project directory.
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 17 — THREE-SOURCE TAG RECONCILIATION\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT ROOT AND INPUT PATHS
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

STEP15_COMPONENT_FILE <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv"
)

STEP16_CLONE_AUDIT_FILE <- file.path(
  REFERENCE_DIR,
  "STEP16_COMPOSITE_UNIQUE_CLONE_RESOURCE_AUDIT.csv"
)

if (!dir.exists(REFERENCE_DIR)) {
  stop(
    "Reference directory was not found: ",
    REFERENCE_DIR
  )
}

cat(
  "Step 15 component audit exists:",
  file.exists(STEP15_COMPONENT_FILE),
  "\n"
)

cat(
  "Step 16 clone resource audit exists:",
  file.exists(STEP16_CLONE_AUDIT_FILE),
  "\n"
)

if (!file.exists(STEP15_COMPONENT_FILE)) {
  stop(
    "Step 15 component audit was not found. ",
    "Run Step 15 first or verify the filename."
  )
}

if (!file.exists(STEP16_CLONE_AUDIT_FILE)) {
  stop(
    "Step 16 clone resource audit was not found. ",
    "Run Step 16 first or verify the filename."
  )
}


# ============================================================
# 2. READ AND VALIDATE INPUT TABLES
# ============================================================

comp15 <- fread(
  STEP15_COMPONENT_FILE,
  showProgress = TRUE
)

clone16 <- fread(
  STEP16_CLONE_AUDIT_FILE,
  showProgress = TRUE
)

required_step15_columns <- c(
  "component_clone_id",
  "map_sequence",
  "map_chr_norm"
)

required_step16_columns <- c(
  "component_clone_id",
  "clone_recovery_class",
  "recovered_tag_sequence",
  "has_safe_recovered_tag"
)

missing_step15_columns <- setdiff(
  required_step15_columns,
  names(comp15)
)

missing_step16_columns <- setdiff(
  required_step16_columns,
  names(clone16)
)

if (length(missing_step15_columns) > 0L) {
  stop(
    "Step 15 file is missing required columns: ",
    paste(missing_step15_columns, collapse = ", ")
  )
}

if (length(missing_step16_columns) > 0L) {
  stop(
    "Step 16 file is missing required columns: ",
    paste(missing_step16_columns, collapse = ", ")
  )
}

# Clone identifiers are labels, not numeric measurements.
comp15[
  ,
  component_clone_id := trimws(
    as.character(component_clone_id)
  )
]

clone16[
  ,
  component_clone_id := trimws(
    as.character(component_clone_id)
  )
]

if (
  anyNA(comp15$component_clone_id) ||
  any(comp15$component_clone_id == "")
) {
  stop("Step 15 contains missing or empty component clone IDs.")
}

if (
  anyNA(clone16$component_clone_id) ||
  any(clone16$component_clone_id == "")
) {
  stop("Step 16 contains missing or empty component clone IDs.")
}

# Step 16 is intended to contain one row per unique clone ID.
if (anyDuplicated(clone16$component_clone_id)) {
  stop(
    "Step 16 clone audit contains duplicate component_clone_id values. ",
    "Resolve this before reconciliation to avoid row multiplication."
  )
}

cat("\n========================================\n")
cat("INPUT SUMMARY\n")
cat("========================================\n")

cat(
  "Step 15 component occurrences:",
  nrow(comp15),
  "\n"
)

cat(
  "Unique clone IDs in Step 15:",
  uniqueN(comp15$component_clone_id),
  "\n"
)

cat(
  "Step 16 unique clone rows:",
  nrow(clone16),
  "\n"
)


# ============================================================
# 3. CLEAN CONSENSUS-MAP DNA SEQUENCES
# ============================================================

comp15[
  ,
  consensus_sequence := toupper(
    gsub(
      "\\s+",
      "",
      as.character(map_sequence)
    )
  )
]

comp15[
  is.na(consensus_sequence) | consensus_sequence == "",
  consensus_sequence := NA_character_
]

comp15[
  ,
  consensus_sequence_valid :=
    !is.na(consensus_sequence) &
    grepl("^[ACGTN]+$", consensus_sequence)
]


# ============================================================
# 4. BUILD UNIQUE CLONE-SEQUENCE PAIRS
# ============================================================

consensus_unique_pairs <- unique(
  comp15[
    consensus_sequence_valid == TRUE,
    .(
      component_clone_id,
      consensus_sequence
    )
  ]
)


# ============================================================
# 5. SUMMARIZE CONSENSUS SEQUENCES PER CLONE
# ============================================================

consensus_summary <- consensus_unique_pairs[
  ,
  .(
    consensus_unique_sequences = .N,

    consensus_single_sequence = if (.N == 1L) {
      consensus_sequence[1]
    } else {
      NA_character_
    }
  ),
  by = component_clone_id
]


# ============================================================
# 6. SUMMARIZE CONSENSUS CHROMOSOME SUPPORT
#
# Chromosome information is supporting evidence only.
# Genetic-map positions are NOT treated as physical bp.
# ============================================================

comp15[
  ,
  consensus_chr_clean := trimws(
    as.character(map_chr_norm)
  )
]

comp15[
  is.na(consensus_chr_clean) | consensus_chr_clean == "",
  consensus_chr_clean := NA_character_
]

consensus_chr <- unique(
  comp15[
    !is.na(consensus_chr_clean),
    .(
      component_clone_id,
      consensus_chr = consensus_chr_clean
    )
  ]
)

consensus_chr_summary <- consensus_chr[
  ,
  .(
    consensus_unique_chromosomes = uniqueN(consensus_chr),

    consensus_single_chr = if (uniqueN(consensus_chr) == 1L) {
      unique(consensus_chr)[1]
    } else {
      NA_character_
    }
  ),
  by = component_clone_id
]


# ============================================================
# 7. MERGE CONSENSUS EVIDENCE WITH STEP 16
# ============================================================

final_tags <- merge(
  clone16,
  consensus_summary,
  by = "component_clone_id",
  all.x = TRUE,
  sort = FALSE
)

final_tags <- merge(
  final_tags,
  consensus_chr_summary,
  by = "component_clone_id",
  all.x = TRUE,
  sort = FALSE
)

final_tags[
  is.na(consensus_unique_sequences),
  consensus_unique_sequences := 0L
]

final_tags[
  is.na(consensus_unique_chromosomes),
  consensus_unique_chromosomes := 0L
]

# Recalculate the safe-sequence flag from the actual sequence
# field so that the sequence itself, rather than a stale flag,
# determines whether a tag is available.
final_tags[
  ,
  has_safe_recovered_tag :=
    !is.na(recovered_tag_sequence) &
    recovered_tag_sequence != "" &
    grepl("^[ACGTN]+$", recovered_tag_sequence)
]


# ============================================================
# 8. REVERSE-COMPLEMENT FUNCTION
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
# 9. TEST ORIENTATION-INDEPENDENT SEQUENCE EQUIVALENCE
# ============================================================

sequence_equivalent <- function(a, b) {

  if (
    length(a) != 1L ||
    length(b) != 1L ||
    is.na(a) ||
    is.na(b) ||
    a == "" ||
    b == ""
  ) {
    return(NA)
  }

  identical(a, b) ||
    identical(a, reverse_complement(b))
}


# ============================================================
# 10. COMPARE STEP 16 SAFE TAG WITH CONSENSUS SEQUENCE
# ============================================================

final_tags[
  ,
  step16_vs_consensus_match := vapply(
    seq_len(.N),
    function(i) {
      sequence_equivalent(
        recovered_tag_sequence[i],
        consensus_single_sequence[i]
      )
    },
    logical(1)
  )
]


# ============================================================
# 11. CONSERVATIVE THREE-SOURCE CLASSIFICATION
#
# Do NOT resolve:
# - Raw-DArTseq/MOESM6 sequence conflicts.
# - Multiple raw-DArTseq/MOESM6 sequences.
# - Multiple consensus-map sequences.
# - Disagreement between a safe Step 16 tag and consensus tag.
#
# A consensus-only tag is retained only when Step 16 did not
# identify a raw/MOESM6 conflict or multiple-sequence case.
# ============================================================

final_tags[
  ,
  final_tag_class := fcase(

    clone_recovery_class %chin% c(
      "CONFLICTING_SINGLE_SEQUENCE_BOTH",
      "MULTIPLE_SEQUENCE_CANDIDATES"
    ),
    "UNRESOLVED_RAW_MOESM6_CONFLICT_OR_MULTIPLE",

    consensus_unique_sequences > 1L,
    "UNRESOLVED_MULTIPLE_CONSENSUS_SEQUENCES",

    has_safe_recovered_tag == TRUE &
      consensus_unique_sequences == 1L &
      step16_vs_consensus_match == TRUE,
    "SAFE_SUPPORTED_BY_CONSENSUS_AND_RAW_OR_MOESM6",

    has_safe_recovered_tag == TRUE &
      consensus_unique_sequences == 1L &
      step16_vs_consensus_match == FALSE,
    "UNRESOLVED_CROSS_SOURCE_SEQUENCE_CONFLICT",

    has_safe_recovered_tag == TRUE &
      consensus_unique_sequences == 0L,
    "SAFE_RAW_OR_MOESM6_ONLY",

    has_safe_recovered_tag == FALSE &
      consensus_unique_sequences == 1L,
    "SAFE_CONSENSUS_ONLY",

    default = "NO_SAFE_SEQUENCE"
  )
]


# ============================================================
# 12. SELECT FINAL SAFE TAG SEQUENCE
# ============================================================

final_tags[
  ,
  final_tag_sequence := fcase(

    final_tag_class %chin% c(
      "SAFE_SUPPORTED_BY_CONSENSUS_AND_RAW_OR_MOESM6",
      "SAFE_RAW_OR_MOESM6_ONLY"
    ),
    recovered_tag_sequence,

    final_tag_class == "SAFE_CONSENSUS_ONLY",
    consensus_single_sequence,

    default = NA_character_
  )
]


# ============================================================
# 13. FINAL SAFE FLAG AND DNA VALIDITY
# ============================================================

final_tags[
  ,
  final_safe_tag :=
    !is.na(final_tag_sequence) &
    final_tag_sequence != ""
]

final_tags[
  ,
  final_tag_length := fifelse(
    final_safe_tag,
    nchar(final_tag_sequence),
    NA_integer_
  )
]

final_tags[
  ,
  final_tag_valid_DNA :=
    final_safe_tag &
    grepl("^[ACGTN]+$", final_tag_sequence)
]


# ============================================================
# 14. THREE-SOURCE RECONCILIATION SUMMARY
# ============================================================

cat("\n========================================\n")
cat("THREE-SOURCE RECONCILIATION SUMMARY\n")
cat("========================================\n")

cat(
  "Unique component clone IDs:",
  nrow(final_tags),
  "\n"
)

cat(
  "Clones with consensus-map sequence:",
  sum(final_tags$consensus_unique_sequences > 0L),
  "\n"
)

cat(
  "Clones with a final safe tag:",
  sum(final_tags$final_safe_tag),
  "\n"
)

cat("\nFinal tag classes:\n")

print(
  table(
    final_tags$final_tag_class,
    useNA = "ifany"
  )
)

cat("\nFinal safe-tag length distribution:\n")

print(
  table(
    final_tags[
      final_tag_valid_DNA == TRUE,
      final_tag_length
    ],
    useNA = "ifany"
  )
)


# ============================================================
# 15. CREATE SAFE COMPONENT-TAG TABLE
# ============================================================

safe_tags <- final_tags[
  final_tag_valid_DNA == TRUE
]

if (nrow(safe_tags) > 0L) {

  # Reverse-complement-equivalent sequences are represented
  # by one deterministic canonical sequence.
  safe_tags[
    ,
    reverse_tag := vapply(
      final_tag_sequence,
      reverse_complement,
      character(1)
    )
  ]

  safe_tags[
    ,
    canonical_tag := ifelse(
      final_tag_sequence <= reverse_tag,
      final_tag_sequence,
      reverse_tag
    )
  ]

} else {

  safe_tags[
    ,
    `:=`(
      reverse_tag = character(),
      canonical_tag = character()
    )
  ]
}


# ============================================================
# 16. COUNT COMPONENT CLONES SHARING EACH CANONICAL TAG
# ============================================================

if (nrow(safe_tags) > 0L) {

  tag_multiplicity <- safe_tags[
    ,
    .(
      component_clones_using_tag =
        uniqueN(component_clone_id)
    ),
    by = canonical_tag
  ]

  safe_tags <- merge(
    safe_tags,
    tag_multiplicity,
    by = "canonical_tag",
    all.x = TRUE,
    sort = FALSE
  )

} else {

  tag_multiplicity <- data.table(
    canonical_tag = character(),
    component_clones_using_tag = integer()
  )

  safe_tags[
    ,
    component_clones_using_tag := integer()
  ]
}


# ============================================================
# 17. CREATE ONE BLAST QUERY PER UNIQUE CANONICAL TAG
# ============================================================

blast_tags <- unique(
  safe_tags[
    ,
    .(canonical_tag)
  ]
)

if (nrow(blast_tags) > 0L) {

  setorder(
    blast_tags,
    canonical_tag
  )

  blast_tags[
    ,
    QueryID := sprintf(
      "COMP%04d",
      seq_len(.N)
    )
  ]

  blast_tags[
    ,
    tag_length := nchar(canonical_tag)
  ]

  blast_tags <- merge(
    blast_tags,
    tag_multiplicity,
    by = "canonical_tag",
    all.x = TRUE,
    sort = FALSE
  )

  setcolorder(
    blast_tags,
    c(
      "QueryID",
      "canonical_tag",
      "tag_length",
      "component_clones_using_tag"
    )
  )

  safe_tags <- merge(
    safe_tags,
    blast_tags[
      ,
      .(
        canonical_tag,
        QueryID
      )
    ],
    by = "canonical_tag",
    all.x = TRUE,
    sort = FALSE
  )

} else {

  blast_tags <- data.table(
    QueryID = character(),
    canonical_tag = character(),
    tag_length = integer(),
    component_clones_using_tag = integer()
  )

  safe_tags[
    ,
    QueryID := character()
  ]
}


# ============================================================
# 18. PRE-BLAST SUMMARY
# ============================================================

cat("\n========================================\n")
cat("COMPOSITE TAG BLAST PREPARATION\n")
cat("========================================\n")

cat(
  "Safe component clone IDs:",
  uniqueN(safe_tags$component_clone_id),
  "\n"
)

cat(
  "Unique DNA tags to BLAST:",
  nrow(blast_tags),
  "\n"
)

cat(
  "Tags shared by more than one component clone:",
  sum(
    blast_tags$component_clones_using_tag > 1L,
    na.rm = TRUE
  ),
  "\n"
)


# ============================================================
# 19. BUILD FASTA
# ============================================================

FASTA_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_UNIQUE_TAGS_FOR_BLAST.fa"
)

if (nrow(blast_tags) > 0L) {

  fasta_lines <- unlist(
    lapply(
      seq_len(nrow(blast_tags)),
      function(i) {
        c(
          paste0(">", blast_tags$QueryID[i]),
          blast_tags$canonical_tag[i]
        )
      }
    ),
    use.names = FALSE
  )

  writeLines(
    fasta_lines,
    FASTA_FILE
  )

} else {

  # Create an empty FASTA explicitly and report that no safe
  # queries were available. Do not fabricate a query sequence.
  writeLines(
    character(),
    FASTA_FILE
  )

  warning(
    "No safe composite-component tags were available for BLAST. ",
    "The FASTA file is empty; inspect the reconciliation audit."
  )
}


# ============================================================
# 20. SAVE MANIFESTS AND RECONCILIATION AUDIT
# ============================================================

QUERY_MANIFEST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_TAG_BLAST_QUERY_MANIFEST.csv"
)

COMPONENT_MANIFEST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_COMPONENT_TO_QUERY_MANIFEST.csv"
)

RECONCILIATION_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_ALL_COMPONENT_CLONE_RECONCILIATION.csv"
)

fwrite(
  blast_tags,
  QUERY_MANIFEST_FILE
)

fwrite(
  safe_tags,
  COMPONENT_MANIFEST_FILE
)

fwrite(
  final_tags,
  RECONCILIATION_FILE
)


# ============================================================
# 21. VERIFY OUTPUT FILES
# ============================================================

output_files <- c(
  FASTA_FILE,
  QUERY_MANIFEST_FILE,
  COMPONENT_MANIFEST_FILE,
  RECONCILIATION_FILE
)

if (!all(file.exists(output_files))) {
  stop("One or more Step 17 output files were not created.")
}


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 17 FINAL SUMMARY\n")
cat("========================================\n")

cat(
  "Total component clone IDs:",
  nrow(final_tags),
  "\n"
)

cat(
  "Final safe component clone IDs:",
  uniqueN(safe_tags$component_clone_id),
  "\n"
)

cat(
  "Unique canonical tag sequences for BLAST:",
  nrow(blast_tags),
  "\n"
)

cat(
  "FASTA exists:",
  file.exists(FASTA_FILE),
  "\n"
)

cat(
  "Query manifest exists:",
  file.exists(QUERY_MANIFEST_FILE),
  "\n"
)

cat(
  "Component manifest exists:",
  file.exists(COMPONENT_MANIFEST_FILE),
  "\n"
)

cat(
  "Reconciliation audit exists:",
  file.exists(RECONCILIATION_FILE),
  "\n"
)

cat("\nFASTA:\n")
cat(FASTA_FILE, "\n")

cat("\nQuery manifest:\n")
cat(QUERY_MANIFEST_FILE, "\n")

cat("\nComponent manifest:\n")
cat(COMPONENT_MANIFEST_FILE, "\n")

cat("\nReconciliation audit:\n")
cat(RECONCILIATION_FILE, "\n")

cat("\n========================================\n")
cat("STEP 17 FINISHED\n")
cat("========================================\n")
