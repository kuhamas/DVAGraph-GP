# ============================================================
# STEP 18 — PARSE COMPOSITE-TAG BLAST RESULTS AND MAP
#            COMPONENT CLONES TO COMPOSITE MODEL FEATURES
# ============================================================
#
# PROCESS NAME
# Composite-tag BLAST result parsing, physical tag-locus
# classification, and feature-level mapping.
#
# PURPOSE
# 1. Parse BLAST alignments for the unique composite-component
#    DNA-tag queries prepared in Step 17.
# 2. Identify unique perfect full-length tag loci on the
#    IWGSC RefSeq v1.0 reference.
# 3. Retain exact multiple-locus matches as ambiguous.
# 4. Retain nonexact mappings as unresolved for subsequent
#    confidence review.
# 5. Attach query-level mapping results to component clone IDs.
# 6. Propagate component-locus information to all composite
#    model features represented in the Step 15 occurrence audit.
#
# IMPORTANT
# These coordinates represent COMPONENT TAG LOCI.
# They are not automatically the physical coordinates of the
# model SNPs in composite model features.
#
# INPUTS
# - STEP17_COMPOSITE_UNIQUE_TAGS_BLAST_RESULTS.txt
# - STEP17_COMPOSITE_TAG_BLAST_QUERY_MANIFEST.csv
# - STEP17_COMPOSITE_COMPONENT_TO_QUERY_MANIFEST.csv
# - STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv
#
# REQUIRED BLAST TABULAR FIELDS (16 columns, in this order)
# qseqid sseqid pident length mismatch gapopen qstart qend
# sstart send evalue bitscore qlen qcovhsp sstrand btop
#
# Example BLAST+ output format:
# -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen qcovhsp sstrand btop"
#
# Replace PROJECT_ROOT with the local project directory.
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 18 — COMPOSITE-TAG BLAST PARSING\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT ROOT, INPUT PATHS, AND EXPECTED COUNTS
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

BLAST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_UNIQUE_TAGS_BLAST_RESULTS.txt"
)

QUERY_MANIFEST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_TAG_BLAST_QUERY_MANIFEST.csv"
)

COMPONENT_MANIFEST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP17_COMPOSITE_COMPONENT_TO_QUERY_MANIFEST.csv"
)

COMPONENT_OCCURRENCE_FILE <- file.path(
  REFERENCE_DIR,
  "STEP15_COMPOSITE_COMPONENT_LEVEL_AUDIT.csv"
)

EXPECTED_QUERY_COUNT <- 991L
EXPECTED_COMPONENT_OCCURRENCES <- 6456L
EXPECTED_COMPOSITE_FEATURES <- 3228L

if (!dir.exists(REFERENCE_DIR)) {
  stop(
    "Reference directory was not found: ",
    REFERENCE_DIR
  )
}

input_files <- c(
  BLAST_FILE,
  QUERY_MANIFEST_FILE,
  COMPONENT_MANIFEST_FILE,
  COMPONENT_OCCURRENCE_FILE
)

cat("\nInput-file checks:\n")

for (f in input_files) {
  cat(basename(f), ":", file.exists(f), "\n")
}

if (!all(file.exists(input_files))) {
  stop(
    "One or more required Step 15/17/BLAST input files are missing. ",
    "Check the filenames and run the preceding steps first."
  )
}


# ============================================================
# 2. READ MANIFESTS AND VALIDATE REQUIRED FIELDS
# ============================================================

query_manifest <- fread(
  QUERY_MANIFEST_FILE,
  showProgress = TRUE
)

component_manifest <- fread(
  COMPONENT_MANIFEST_FILE,
  showProgress = TRUE
)

component_occurrences <- fread(
  COMPONENT_OCCURRENCE_FILE,
  showProgress = TRUE
)

required_query_columns <- c(
  "QueryID",
  "canonical_tag"
)

required_component_columns <- c(
  "QueryID",
  "component_clone_id",
  "final_tag_class",
  "consensus_single_chr"
)

required_occurrence_columns <- c(
  "MarkerID",
  "model_order",
  "component_clone_id"
)

missing_query_columns <- setdiff(
  required_query_columns,
  names(query_manifest)
)

missing_component_columns <- setdiff(
  required_component_columns,
  names(component_manifest)
)

missing_occurrence_columns <- setdiff(
  required_occurrence_columns,
  names(component_occurrences)
)

if (length(missing_query_columns) > 0L) {
  stop(
    "Step 17 query manifest is missing columns: ",
    paste(missing_query_columns, collapse = ", ")
  )
}

if (length(missing_component_columns) > 0L) {
  stop(
    "Step 17 component manifest is missing columns: ",
    paste(missing_component_columns, collapse = ", ")
  )
}

if (length(missing_occurrence_columns) > 0L) {
  stop(
    "Step 15 component occurrence audit is missing columns: ",
    paste(missing_occurrence_columns, collapse = ", ")
  )
}

# Query IDs and clone IDs are identifiers, not numeric values.
query_manifest[
  ,
  QueryID := trimws(as.character(QueryID))
]

component_manifest[
  ,
  QueryID := trimws(as.character(QueryID))
]

component_manifest[
  ,
  component_clone_id := trimws(
    as.character(component_clone_id)
  )
]

component_occurrences[
  ,
  component_clone_id := trimws(
    as.character(component_clone_id)
  )
]

if (
  anyNA(query_manifest$QueryID) ||
  any(query_manifest$QueryID == "")
) {
  stop("Query manifest contains missing or empty QueryID values.")
}

if (anyDuplicated(query_manifest$QueryID)) {
  stop("Query manifest contains duplicated QueryID values.")
}

if (
  anyNA(component_manifest$component_clone_id) ||
  any(component_manifest$component_clone_id == "")
) {
  stop("Component manifest contains missing clone IDs.")
}

if (anyDuplicated(component_manifest$component_clone_id)) {
  stop(
    "Step 17 component manifest contains duplicated component clone IDs. ",
    "Resolve this before mapping to avoid row multiplication."
  )
}

if (
  anyNA(component_manifest$QueryID) ||
  any(component_manifest$QueryID == "")
) {
  stop("Step 17 component manifest contains missing QueryID values.")
}

if (
  anyNA(component_occurrences$component_clone_id) ||
  any(component_occurrences$component_clone_id == "")
) {
  stop("Step 15 occurrence audit contains missing component clone IDs.")
}

if (nrow(query_manifest) != EXPECTED_QUERY_COUNT) {
  stop(
    "Expected ",
    EXPECTED_QUERY_COUNT,
    " unique BLAST queries but found ",
    nrow(query_manifest),
    "."
  )
}

if (
  uniqueN(component_manifest$QueryID) !=
    nrow(query_manifest)
) {
  stop(
    "The number of QueryIDs represented in the component manifest ",
    "does not match the number of unique Step 17 BLAST queries."
  )
}

unmatched_component_queries <- setdiff(
  unique(component_manifest$QueryID),
  query_manifest$QueryID
)

if (length(unmatched_component_queries) > 0L) {
  stop(
    "Some component-manifest QueryIDs are absent from the query manifest."
  )
}

if (
  nrow(component_occurrences) !=
    EXPECTED_COMPONENT_OCCURRENCES
) {
  stop(
    "Expected ",
    EXPECTED_COMPONENT_OCCURRENCES,
    " composite component occurrences but found ",
    nrow(component_occurrences),
    "."
  )
}

cat("\n========================================\n")
cat("INPUT SUMMARY\n")
cat("========================================\n")

cat(
  "Unique BLAST query sequences:",
  nrow(query_manifest),
  "\n"
)

cat(
  "Component clone IDs represented:",
  uniqueN(component_manifest$component_clone_id),
  "\n"
)

cat(
  "Distinct QueryIDs represented by component clones:",
  uniqueN(component_manifest$QueryID),
  "\n"
)

cat(
  "Composite component occurrences:",
  nrow(component_occurrences),
  "\n"
)

# IMPORTANT:
# The number of component clone IDs is not required to equal
# the number of unique BLAST queries. Multiple component clones
# may share the same canonical DNA tag and therefore the same
# QueryID. Step 17 records this multiplicity.


# ============================================================
# 3. READ AND PARSE BLAST TABULAR RESULTS
# ============================================================

blast_lines <- readLines(
  BLAST_FILE,
  warn = FALSE
)

data_lines <- blast_lines[
  !grepl("^#", blast_lines) &
    nzchar(trimws(blast_lines))
]

if (length(data_lines) == 0L) {
  stop(
    "No BLAST alignment rows were found. ",
    "Check that the BLAST output contains tabular alignment results ",
    "and uses the required 16-column outfmt specification."
  )
}

blastQ <- fread(
  text = paste(
    data_lines,
    collapse = "\n"
  ),
  sep = "\t",
  header = FALSE,
  showProgress = FALSE
)

expected_blast_columns <- 16L

if (ncol(blastQ) != expected_blast_columns) {
  stop(
    "Expected ",
    expected_blast_columns,
    " BLAST columns but found ",
    ncol(blastQ),
    ". Check the BLAST -outfmt field order documented at the top."
  )
}

setnames(
  blastQ,
  c(
    "QueryID",
    "blast_chr",
    "pident",
    "alignment_length",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "sstart",
    "send",
    "evalue",
    "bitscore",
    "qlen",
    "qcovhsp",
    "strand",
    "btop"
  )
)

blastQ[
  ,
  QueryID := trimws(as.character(QueryID))
]

if (any(!blastQ$QueryID %in% query_manifest$QueryID)) {
  stop(
    "BLAST results contain QueryIDs absent from the Step 17 query manifest."
  )
}

cat("\nTotal BLAST alignment rows:", nrow(blastQ), "\n")

cat(
  "Queries with at least one BLAST hit:",
  uniqueN(blastQ$QueryID),
  "\n"
)


# ============================================================
# 4. ATTACH QUERY SEQUENCE AND QUERY METADATA
# ============================================================

blastQ <- merge(
  blastQ,
  query_manifest,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

if (anyNA(blastQ$canonical_tag)) {
  stop(
    "At least one BLAST alignment could not be linked to its ",
    "canonical query sequence."
  )
}


# ============================================================
# 5. NORMALIZE PHYSICAL TAG INTERVAL
#
# The query can align on either reference strand.
# Therefore, the physical interval is:
# min(sstart, send) ... max(sstart, send)
#
# These are reference TAG coordinates, not model-SNP
# coordinates for composite features.
# ============================================================

blastQ[
  ,
  tag_start_bp := pmin(
    as.integer(sstart),
    as.integer(send)
  )
]

blastQ[
  ,
  tag_end_bp := pmax(
    as.integer(sstart),
    as.integer(send)
  )
]


# ============================================================
# 6. IDENTIFY PERFECT FULL-LENGTH ALIGNMENTS
# ============================================================

blastQ[
  ,
  exact_full_length :=
    pident == 100 &
    qcovhsp == 100 &
    qstart == 1 &
    qend == qlen &
    alignment_length == qlen &
    mismatch == 0 &
    gapopen == 0
]


# ============================================================
# 7. DEFINE PHYSICAL TAG LOCUS IDENTIFIER
# ============================================================

blastQ[
  ,
  tag_locus_key := paste0(
    blast_chr,
    ":",
    tag_start_bp,
    "-",
    tag_end_bp
  )
]

if (
  anyNA(blastQ$tag_locus_key) ||
  any(blastQ$tag_locus_key == "")
) {
  stop("Some BLAST rows have incomplete reference tag-locus identifiers.")
}


# ============================================================
# 8. COLLAPSE DUPLICATE HSPs AT THE SAME QUERY-LOCUS
# ============================================================

setorder(
  blastQ,
  QueryID,
  tag_locus_key,
  -bitscore,
  evalue,
  -qcovhsp,
  -pident,
  -alignment_length
)

blastQ_loci <- blastQ[
  ,
  .SD[1],
  by = .(
    QueryID,
    tag_locus_key
  )
]

cat(
  "Distinct query-locus mappings:",
  nrow(blastQ_loci),
  "\n"
)


# ============================================================
# 9. RANK DISTINCT LOCI WITHIN EACH QUERY
# ============================================================

setorder(
  blastQ_loci,
  QueryID,
  -bitscore,
  evalue,
  -qcovhsp,
  -pident,
  -alignment_length,
  tag_locus_key
)

blastQ_loci[
  ,
  locus_rank := seq_len(.N),
  by = QueryID
]


# ============================================================
# 10. COUNT TOTAL AND PERFECT FULL-LENGTH LOCI
# ============================================================

query_counts <- blastQ_loci[
  ,
  .(
    number_of_BLAST_loci = .N,

    exact_full_length_loci = sum(
      exact_full_length,
      na.rm = TRUE
    )
  ),
  by = QueryID
]


# ============================================================
# 11. IDENTIFY BEST OVERALL LOCUS
# ============================================================

bestQ <- blastQ_loci[
  locus_rank == 1,
  .(
    QueryID,

    best_chr = blast_chr,
    best_tag_start_bp = tag_start_bp,
    best_tag_end_bp = tag_end_bp,
    best_tag_locus_key = tag_locus_key,

    best_pident = pident,
    best_qcovhsp = qcovhsp,
    best_alignment_length = alignment_length,
    best_mismatch = mismatch,
    best_gapopen = gapopen,

    best_bitscore = bitscore,
    best_evalue = evalue,
    best_strand = strand,
    best_exact_full_length = exact_full_length
  )
]


# ============================================================
# 12. IDENTIFY SECOND-BEST DISTINCT LOCUS
# ============================================================

secondQ <- blastQ_loci[
  locus_rank == 2,
  .(
    QueryID,
    second_chr = blast_chr,
    second_bitscore = bitscore,
    second_pident = pident,
    second_qcovhsp = qcovhsp
  )
]


# ============================================================
# 13. IDENTIFY UNIQUE PERFECT FULL-LENGTH LOCUS
#
# The accepted locus is taken from the exact-alignment subset.
# It is not assumed that the best overall row is necessarily
# the accepted exact row.
#
# One exact locus  -> retain its physical interval.
# More than one    -> leave accepted locus unresolved.
# ============================================================

exactQ <- blastQ_loci[
  exact_full_length == TRUE
]

exact_uniqueQ <- exactQ[
  ,
  if (.N == 1L) {

    .(
      accepted_tag_chr = blast_chr[1],
      accepted_tag_start_bp = tag_start_bp[1],
      accepted_tag_end_bp = tag_end_bp[1],
      accepted_tag_locus_key = tag_locus_key[1],
      accepted_tag_strand = strand[1]
    )

  } else {

    .(
      accepted_tag_chr = NA_character_,
      accepted_tag_start_bp = NA_integer_,
      accepted_tag_end_bp = NA_integer_,
      accepted_tag_locus_key = NA_character_,
      accepted_tag_strand = NA_character_
    )
  },
  by = QueryID
]


# ============================================================
# 14. BUILD QUERY-LEVEL SUMMARY FOR ALL 991 QUERIES
# ============================================================

query_summaryQ <- merge(
  query_manifest,
  query_counts,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summaryQ <- merge(
  query_summaryQ,
  bestQ,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summaryQ <- merge(
  query_summaryQ,
  secondQ,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summaryQ <- merge(
  query_summaryQ,
  exact_uniqueQ,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summaryQ[
  is.na(number_of_BLAST_loci),
  number_of_BLAST_loci := 0L
]

query_summaryQ[
  is.na(exact_full_length_loci),
  exact_full_length_loci := 0L
]

setorder(
  query_summaryQ,
  QueryID
)


# ============================================================
# 15. BEST-VERSUS-SECOND-BEST BIT-SCORE SEPARATION
# ============================================================

query_summaryQ[
  ,
  bitscore_gap := best_bitscore - second_bitscore
]


# ============================================================
# 16. CONSERVATIVE TAG-MAPPING CLASSIFICATION
#
# EXACT_UNIQUE_TAG_LOCUS
#   Exactly one perfect full-length physical tag locus.
#
# EXACT_MULTIPLE_TAG_LOCI
#   More than one perfect full-length physical tag locus.
#
# NONEXACT_TAG_MAPPING_REVIEW
#   At least one BLAST locus, but no perfect full-length locus.
#
# NO_BLAST_HIT
#   No BLAST alignment was returned for the query.
# ============================================================

query_summaryQ[
  ,
  tag_mapping_class := fifelse(
    number_of_BLAST_loci == 0L,
    "NO_BLAST_HIT",

    fifelse(
      exact_full_length_loci == 1L,
      "EXACT_UNIQUE_TAG_LOCUS",

      fifelse(
        exact_full_length_loci > 1L,
        "EXACT_MULTIPLE_TAG_LOCI",
        "NONEXACT_TAG_MAPPING_REVIEW"
      )
    )
  )
]


# ============================================================
# 17. SAFETY CHECK — ONLY EXACT-UNIQUE LOCI ARE ACCEPTED
# ============================================================

query_summaryQ[
  tag_mapping_class != "EXACT_UNIQUE_TAG_LOCUS",
  `:=`(
    accepted_tag_chr = NA_character_,
    accepted_tag_start_bp = NA_integer_,
    accepted_tag_end_bp = NA_integer_,
    accepted_tag_locus_key = NA_character_,
    accepted_tag_strand = NA_character_
  )
]


# ============================================================
# 18. QUERY-LEVEL MAPPING SUMMARY
# ============================================================

cat("\n========================================\n")
cat("991-TAG BLAST SUMMARY\n")
cat("========================================\n")

cat(
  "Total tag queries:",
  nrow(query_summaryQ),
  "\n"
)

cat(
  "Queries with at least one BLAST locus:",
  sum(query_summaryQ$number_of_BLAST_loci > 0L),
  "\n"
)

cat(
  "Queries with no BLAST hit:",
  sum(query_summaryQ$number_of_BLAST_loci == 0L),
  "\n"
)

cat("\nTag mapping classes:\n")

print(
  table(
    query_summaryQ$tag_mapping_class,
    useNA = "ifany"
  )
)


# ============================================================
# 19. BEST-HIT QUALITY SUMMARY
# ============================================================

cat("\n========================================\n")
cat("BEST-HIT QUALITY\n")
cat("========================================\n")

cat("\nIdentity (%):\n")
print(summary(query_summaryQ$best_pident))

cat("\nQuery coverage (%):\n")
print(summary(query_summaryQ$best_qcovhsp))

cat("\nBit score:\n")
print(summary(query_summaryQ$best_bitscore))


# ============================================================
# 20. ATTACH QUERY RESULTS TO COMPONENT CLONE IDS
# ============================================================

component_tag_mapping <- merge(
  component_manifest,

  query_summaryQ[
    ,
    .(
      QueryID,

      tag_mapping_class,

      number_of_BLAST_loci,
      exact_full_length_loci,

      accepted_tag_chr,
      accepted_tag_start_bp,
      accepted_tag_end_bp,
      accepted_tag_locus_key,
      accepted_tag_strand,

      best_chr,
      best_pident,
      best_qcovhsp,
      best_bitscore,
      bitscore_gap
    )
  ],

  by = "QueryID",

  all.x = TRUE,
  sort = FALSE
)

if (
  uniqueN(component_tag_mapping$component_clone_id) !=
    uniqueN(component_manifest$component_clone_id)
) {
  stop(
    "Component clone IDs were lost or duplicated during query-result attachment."
  )
}


# ============================================================
# 21. COMPARE CONSENSUS CHROMOSOME WITH REFSEQ TAG CHROMOSOME
#
# Consensus-map chromosome is supporting evidence only.
# It never overwrites the RefSeq BLAST result.
# ============================================================

normalize_chr_label <- function(x) {

  x <- trimws(as.character(x))

  x[
    is.na(x) | x == ""
  ] <- NA_character_

  sub(
    "^chr",
    "",
    x,
    ignore.case = TRUE
  )
}

component_tag_mapping[
  ,
  consensus_chr_normalized :=
    normalize_chr_label(consensus_single_chr)
]

component_tag_mapping[
  ,
  accepted_tag_chr_normalized :=
    normalize_chr_label(accepted_tag_chr)
]

component_tag_mapping[
  ,
  consensus_vs_refseq_chr_match :=
    !is.na(consensus_chr_normalized) &
    !is.na(accepted_tag_chr_normalized) &
    consensus_chr_normalized ==
      accepted_tag_chr_normalized
]

comparable_chr_Q <- component_tag_mapping[
  !is.na(consensus_chr_normalized) &
    !is.na(accepted_tag_chr_normalized)
]

cat("\n========================================\n")
cat("CONSENSUS CHROMOSOME SUPPORT\n")
cat("========================================\n")

cat(
  "Comparable exact-unique component tags:",
  nrow(comparable_chr_Q),
  "\n"
)

if (nrow(comparable_chr_Q) > 0L) {

  agreement_n <- sum(
    comparable_chr_Q$consensus_vs_refseq_chr_match,
    na.rm = TRUE
  )

  agreement_pct <- round(
    100 * mean(
      comparable_chr_Q$consensus_vs_refseq_chr_match,
      na.rm = TRUE
    ),
    2
  )

  cat(
    "Chromosome agreement:",
    agreement_n,
    "/",
    nrow(comparable_chr_Q),
    "\n"
  )

  cat(
    "Agreement percentage:",
    agreement_pct,
    "%\n"
  )
}


# ============================================================
# 22. ATTACH COMPONENT MAPPING TO ALL 6,456 OCCURRENCES
# ============================================================

component_occurrence_mapping <- merge(
  component_occurrences,

  component_tag_mapping[
    ,
    .(
      component_clone_id,

      QueryID,

      final_tag_class,

      tag_mapping_class,

      accepted_tag_chr,
      accepted_tag_start_bp,
      accepted_tag_end_bp,
      accepted_tag_locus_key,

      consensus_vs_refseq_chr_match
    )
  ],

  by = "component_clone_id",

  all.x = TRUE,
  sort = FALSE
)

cat("\n========================================\n")
cat("COMPONENT OCCURRENCE CHECK\n")
cat("========================================\n")

cat(
  "Component occurrence rows:",
  nrow(component_occurrence_mapping),
  "\n"
)

if (
  nrow(component_occurrence_mapping) !=
    EXPECTED_COMPONENT_OCCURRENCES
) {
  stop(
    "Expected ",
    EXPECTED_COMPONENT_OCCURRENCES,
    " component occurrence rows after mapping, but found ",
    nrow(component_occurrence_mapping),
    ". This may indicate duplicated clone IDs or a many-to-many merge."
  )
}


# ============================================================
# 23. HIGH-CONFIDENCE COMPONENT-TAG LOCUS FLAG
# ============================================================

component_occurrence_mapping[
  ,
  high_confidence_tag_locus :=
    tag_mapping_class == "EXACT_UNIQUE_TAG_LOCUS"
]

component_occurrence_mapping[
  is.na(high_confidence_tag_locus),
  high_confidence_tag_locus := FALSE
]


# ============================================================
# 24. BUILD FEATURE-LEVEL SUMMARY FOR COMPOSITE FEATURES
# ============================================================

feature_tag_summary <- component_occurrence_mapping[
  ,
  .(
    component_count = .N,

    safe_tag_components = sum(
      !is.na(QueryID)
    ),

    high_confidence_tag_components = sum(
      high_confidence_tag_locus
    ),

    high_confidence_chromosomes = paste(
      unique(
        accepted_tag_chr[
          high_confidence_tag_locus &
            !is.na(accepted_tag_chr)
        ]
      ),
      collapse = ";"
    ),

    high_confidence_tag_loci = paste(
      unique(
        accepted_tag_locus_key[
          high_confidence_tag_locus &
            !is.na(accepted_tag_locus_key)
        ]
      ),
      collapse = ";"
    )
  ),

  by = .(
    MarkerID,
    model_order
  )
]

if (
  uniqueN(feature_tag_summary$MarkerID) !=
    EXPECTED_COMPOSITE_FEATURES
) {
  stop(
    "Expected ",
    EXPECTED_COMPOSITE_FEATURES,
    " composite model features but found ",
    uniqueN(feature_tag_summary$MarkerID),
    "."
  )
}


# ============================================================
# 25. FEATURE-LEVEL MAPPING CLASSIFICATION
# ============================================================

feature_tag_summary[
  ,
  composite_tag_mapping_status := fifelse(
    high_confidence_tag_components >= 2L,
    "TWO_OR_MORE_COMPONENTS_HIGH_CONFIDENCE_TAG_LOCI",

    fifelse(
      high_confidence_tag_components == 1L,
      "ONE_COMPONENT_HIGH_CONFIDENCE_TAG_LOCUS",

      fifelse(
        safe_tag_components > 0L,
        "SAFE_TAG_AVAILABLE_BUT_NO_HIGH_CONFIDENCE_LOCUS",
        "NO_SAFE_COMPONENT_TAG"
      )
    )
  )
]


# ============================================================
# 26. FEATURE-LEVEL SUMMARY
# ============================================================

cat("\n========================================\n")
cat("3,228 COMPOSITE FEATURE SUMMARY\n")
cat("========================================\n")

cat(
  "Composite features:",
  uniqueN(feature_tag_summary$MarkerID),
  "\n"
)

cat("\nComposite tag-mapping statuses:\n")

print(
  table(
    feature_tag_summary$composite_tag_mapping_status,
    useNA = "ifany"
  )
)


# ============================================================
# 27. SAVE OUTPUT TABLES
# ============================================================

ALL_HITS_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_991_TAG_BLAST_ALL_HITS.csv"
)

DISTINCT_LOCI_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_991_TAG_BLAST_DISTINCT_LOCI.csv"
)

QUERY_SUMMARY_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_991_TAG_QUERY_SUMMARY.csv"
)

COMPONENT_MAPPING_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_COMPONENT_CLONE_TAG_MAPPING.csv"
)

OCCURRENCE_MAPPING_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_COMPOSITE_COMPONENT_OCCURRENCE_MAPPING.csv"
)

FEATURE_SUMMARY_FILE <- file.path(
  REFERENCE_DIR,
  "STEP18_3228_COMPOSITE_FEATURE_TAG_LOCUS_SUMMARY.csv"
)

fwrite(
  blastQ,
  ALL_HITS_FILE
)

fwrite(
  blastQ_loci,
  DISTINCT_LOCI_FILE
)

fwrite(
  query_summaryQ,
  QUERY_SUMMARY_FILE
)

fwrite(
  component_tag_mapping,
  COMPONENT_MAPPING_FILE
)

fwrite(
  component_occurrence_mapping,
  OCCURRENCE_MAPPING_FILE
)

fwrite(
  feature_tag_summary,
  FEATURE_SUMMARY_FILE
)


# ============================================================
# 28. VERIFY OUTPUT FILES
# ============================================================

output_files <- c(
  ALL_HITS_FILE,
  DISTINCT_LOCI_FILE,
  QUERY_SUMMARY_FILE,
  COMPONENT_MAPPING_FILE,
  OCCURRENCE_MAPPING_FILE,
  FEATURE_SUMMARY_FILE
)

if (!all(file.exists(output_files))) {
  stop("One or more Step 18 output files were not created.")
}


# ============================================================
# 29. FINAL SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 18 FINAL SUMMARY\n")
cat("========================================\n")

cat(
  "Total BLAST queries:",
  nrow(query_summaryQ),
  "\n"
)

cat(
  "Exact unique tag loci:",
  sum(
    query_summaryQ$tag_mapping_class ==
      "EXACT_UNIQUE_TAG_LOCUS"
  ),
  "\n"
)

cat(
  "Exact multiple tag loci:",
  sum(
    query_summaryQ$tag_mapping_class ==
      "EXACT_MULTIPLE_TAG_LOCI"
  ),
  "\n"
)

cat(
  "Nonexact tag mappings:",
  sum(
    query_summaryQ$tag_mapping_class ==
      "NONEXACT_TAG_MAPPING_REVIEW"
  ),
  "\n"
)

cat(
  "No BLAST hit:",
  sum(
    query_summaryQ$tag_mapping_class ==
      "NO_BLAST_HIT"
  ),
  "\n"
)

cat(
  "Component occurrence rows mapped:",
  nrow(component_occurrence_mapping),
  "\n"
)

cat(
  "Composite features summarized:",
  uniqueN(feature_tag_summary$MarkerID),
  "\n"
)

cat("\nOutput files:\n")

for (f in output_files) {
  cat(basename(f), ":", file.exists(f), "\n")
}

cat("\n========================================\n")
cat("STEP 18 FINISHED\n")
cat("========================================\n")
