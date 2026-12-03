# ============================================================
# STEP 12 — PARSE AND CLASSIFY BLAST RESULTS
#             FOR 2,085 CONSENSUS-MAP-RECOVERED MARKERS
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 12 — PARSE 2,085 BLAST RESULTS\n")
cat("========================================\n")


# ============================================================
# 1. PROJECT PATHS AND INPUT FILES
#
# Replace "yourpath" with the local project directory.
# Step 11 must generate the BLAST output file specified below.
# ============================================================

PROJECT_ROOT <- "yourpath"

REFERENCE_DIR <- file.path(
  PROJECT_ROOT,
  "reference"
)

BLAST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP11_2085_markers_BLAST_results.txt"
)

MANIFEST_FILE <- file.path(
  REFERENCE_DIR,
  "STEP10_NEW_SEQUENCE_BLAST_MANIFEST.csv"
)

EXPECTED_QUERY_COUNT <- 2085L

if (!dir.exists(REFERENCE_DIR)) {
  stop(
    "Reference directory not found: ",
    REFERENCE_DIR
  )
}

if (!file.exists(BLAST_FILE)) {
  stop(
    "Step 11 BLAST output was not found: ",
    BLAST_FILE
  )
}

if (!file.exists(MANIFEST_FILE)) {
  stop(
    "Step 10 manifest was not found: ",
    MANIFEST_FILE
  )
}

cat(
  "BLAST file exists:",
  file.exists(BLAST_FILE),
  "\n"
)

cat(
  "Manifest exists:",
  file.exists(MANIFEST_FILE),
  "\n"
)


# ============================================================
# 2. READ AND VALIDATE MANIFEST
# ============================================================

manifest2 <- fread(
  MANIFEST_FILE,
  showProgress = TRUE
)

required_manifest_cols <- c(
  "QueryID",
  "MarkerID",
  "safe_single_clone_id",
  "Model_SnpPosition0",
  "Model_SnpPosition1",
  "sequence_length",
  "DArT_map_chr",
  "DArT_position_cM",
  "preBLAST_MOESM6_sequence_class",
  "MOESM6_sequence_occurrences"
)

missing_manifest_cols <- setdiff(
  required_manifest_cols,
  names(manifest2)
)

if (length(missing_manifest_cols) > 0) {
  stop(
    "Required manifest columns are missing: ",
    paste(missing_manifest_cols, collapse = ", ")
  )
}

if (nrow(manifest2) != EXPECTED_QUERY_COUNT) {
  stop(
    "Expected ",
    EXPECTED_QUERY_COUNT,
    " manifest queries, but found ",
    nrow(manifest2),
    ". Check the Step 10 manifest before proceeding."
  )
}

if (anyNA(manifest2$QueryID) ||
    any(trimws(manifest2$QueryID) == "")) {
  stop("Manifest contains missing or blank QueryID values.")
}

if (anyDuplicated(manifest2$QueryID)) {
  stop("Manifest contains duplicated QueryID values.")
}

cat(
  "\nManifest markers:",
  nrow(manifest2),
  "\n"
)


# ============================================================
# 3. READ BLAST TABULAR OUTPUT
#
# Required 16-column outfmt 6 order:
# qseqid sseqid pident length mismatch gapopen
# qstart qend sstart send evalue bitscore qlen
# qcovhsp sstrand btop
#
# The BLAST command in Step 11 must use this exact order.
# ============================================================

blast_lines <- readLines(
  BLAST_FILE,
  warn = FALSE
)

data_lines <- blast_lines[
  !grepl("^#", blast_lines) &
    nzchar(trimws(blast_lines))
]

blast_column_names <- c(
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

if (length(data_lines) == 0) {

  # A valid BLAST run can return no hit rows.
  # Preserve all manifest queries so they can be classified
  # as NO_BLAST_HIT in the query-level summary.
  blast2 <- data.table(
    QueryID = character(),
    blast_chr = character(),
    pident = numeric(),
    alignment_length = integer(),
    mismatch = integer(),
    gapopen = integer(),
    qstart = integer(),
    qend = integer(),
    sstart = integer(),
    send = integer(),
    evalue = numeric(),
    bitscore = numeric(),
    qlen = integer(),
    qcovhsp = numeric(),
    strand = character(),
    btop = character()
  )

} else {

  blast2 <- fread(
    text = paste(
      data_lines,
      collapse = "\n"
    ),
    sep = "\t",
    header = FALSE,
    showProgress = TRUE
  )

  if (ncol(blast2) != length(blast_column_names)) {
    stop(
      "BLAST output has ",
      ncol(blast2),
      " columns; expected ",
      length(blast_column_names),
      ". Check the Step 11 outfmt column order."
    )
  }

  setnames(
    blast2,
    blast_column_names
  )

  # Explicit numeric conversion protects downstream calculations
  # if any BLAST fields were imported as character.
  numeric_cols <- c(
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
    "qcovhsp"
  )

  for (column_name in numeric_cols) {
    set(
      blast2,
      j = column_name,
      value = suppressWarnings(
        as.numeric(blast2[[column_name]])
      )
    )
  }

  blast2[
    ,
    QueryID := as.character(QueryID)
  ]

  blast2[
    ,
    blast_chr := as.character(blast_chr)
  ]

  blast2[
    ,
    strand := as.character(strand)
  ]

  blast2[
    ,
    btop := as.character(btop)
  ]

  if (anyNA(blast2$QueryID) ||
      any(trimws(blast2$QueryID) == "")) {
    stop("BLAST output contains missing or blank QueryID values.")
  }

  unknown_queries <- setdiff(
    unique(blast2$QueryID),
    manifest2$QueryID
  )

  if (length(unknown_queries) > 0) {
    stop(
      "BLAST output contains QueryID values absent from the manifest. ",
      "Examples: ",
      paste(
        head(unknown_queries, 10),
        collapse = ", "
      )
    )
  }
}

cat(
  "Total BLAST hit rows:",
  nrow(blast2),
  "\n"
)

cat(
  "Queries with >=1 hit:",
  uniqueN(blast2$QueryID),
  "\n"
)


# ============================================================
# 4. BTOP QUERY-POSITION TO REFERENCE-POSITION FUNCTION
# ============================================================

map_query_position_btop <- function(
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

        q_end_block <-
          qcur + nmatch - 1L

        if (
          target_qpos >= qcur &&
          target_qpos <= q_end_block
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

      # BTOP operation:
      # first character  = query
      # second character = subject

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

        # The query SNP aligns to a subject gap.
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
# 5. ATTACH MANIFEST INFORMATION TO BLAST HITS
# ============================================================

if (nrow(blast2) > 0) {

  blast2 <- merge(
    blast2,
    manifest2[
      ,
      .(
        QueryID,
        MarkerID,
        safe_single_clone_id,
        Model_SnpPosition0,
        Model_SnpPosition1,
        sequence_length,
        DArT_map_chr,
        DArT_position_cM,
        preBLAST_MOESM6_sequence_class,
        MOESM6_sequence_occurrences
      )
    ],
    by = "QueryID",
    all.x = TRUE,
    sort = FALSE
  )

} else {

  # Retain the expected columns for an empty BLAST hit table.
  for (column_name in c(
    "MarkerID",
    "safe_single_clone_id",
    "Model_SnpPosition0",
    "Model_SnpPosition1",
    "sequence_length",
    "DArT_map_chr",
    "DArT_position_cM",
    "preBLAST_MOESM6_sequence_class",
    "MOESM6_sequence_occurrences"
  )) {
    blast2[
      ,
      (column_name) := logical()
    ]
  }
}


# ============================================================
# 6. CHECK WHETHER MODEL SNP IS INSIDE EACH HSP
# ============================================================

blast2[
  ,
  snp_inside_alignment :=
    !is.na(Model_SnpPosition1) &
    !is.na(qstart) &
    !is.na(qend) &
    Model_SnpPosition1 >= pmin(qstart, qend) &
    Model_SnpPosition1 <= pmax(qstart, qend)
]


# ============================================================
# 7. CALCULATE PHYSICAL SNP POSITION FROM BTOP
# ============================================================

if (nrow(blast2) > 0) {

  blast2[
    ,
    blast_snp_bp := mapply(
      map_query_position_btop,
      qstart,
      sstart,
      send,
      btop,
      Model_SnpPosition1
    )
  ]

} else {

  blast2[
    ,
    blast_snp_bp := integer()
  ]
}


# ============================================================
# 8. EXACT FULL-LENGTH PERFECT HIT FLAG
# ============================================================

blast2[
  ,
  exact_full_length :=
    !is.na(pident) &
    !is.na(qcovhsp) &
    !is.na(qstart) &
    !is.na(qend) &
    !is.na(qlen) &
    !is.na(alignment_length) &
    !is.na(mismatch) &
    !is.na(gapopen) &
    pident == 100 &
    qcovhsp == 100 &
    qstart == 1 &
    qend == qlen &
    alignment_length == qlen &
    mismatch == 0 &
    gapopen == 0
]


# ============================================================
# 9. DEFINE PHYSICAL LOCUS
# ============================================================

blast2[
  ,
  locus_key := fifelse(
    !is.na(blast_snp_bp),

    paste0(
      blast_chr,
      ":",
      blast_snp_bp
    ),

    paste0(
      blast_chr,
      ":ALIGNMENT:",
      pmin(sstart, send),
      "-",
      pmax(sstart, send)
    )
  )
]


# ============================================================
# 10. COLLAPSE DUPLICATE HSPs AT THE SAME LOCUS
# ============================================================

setorder(
  blast2,
  QueryID,
  locus_key,
  -bitscore,
  evalue,
  -qcovhsp,
  -pident,
  -alignment_length
)

blast2_loci <- blast2[
  ,
  .SD[1],
  by = .(
    QueryID,
    locus_key
  )
]

cat(
  "\nDistinct query-locus mappings:",
  nrow(blast2_loci),
  "\n"
)


# ============================================================
# 11. RANK LOCI WITHIN EACH QUERY
# ============================================================

setorder(
  blast2_loci,
  QueryID,
  -bitscore,
  evalue,
  -qcovhsp,
  -pident,
  -alignment_length
)

blast2_loci[
  ,
  locus_rank := seq_len(.N),
  by = QueryID
]


# ============================================================
# 12. NUMBER OF EXACT PERFECT LOCI PER QUERY
# ============================================================

exact_counts2 <- blast2_loci[
  ,
  .(
    exact_full_length_loci =
      sum(
        exact_full_length,
        na.rm = TRUE
      )
  ),
  by = QueryID
]


# ============================================================
# 13. TOTAL NUMBER OF DISTINCT LOCI
# ============================================================

locus_counts2 <- blast2_loci[
  ,
  .(
    number_of_BLAST_loci = .N
  ),
  by = QueryID
]


# ============================================================
# 14. BEST HIT
# ============================================================

best2 <- blast2_loci[
  locus_rank == 1
]

best2_small <- best2[
  ,
  .(
    QueryID,

    best_chr = blast_chr,
    best_snp_bp = blast_snp_bp,
    best_pident = pident,
    best_alignment_length = alignment_length,
    best_mismatch = mismatch,
    best_gapopen = gapopen,
    best_qstart = qstart,
    best_qend = qend,
    best_sstart = sstart,
    best_send = send,
    best_evalue = evalue,
    best_bitscore = bitscore,
    best_qcovhsp = qcovhsp,
    best_strand = strand,
    best_btop = btop,
    best_snp_inside_alignment = snp_inside_alignment,
    best_exact_full_length = exact_full_length
  )
]


# ============================================================
# 15. SECOND-BEST LOCUS
# ============================================================

second2 <- blast2_loci[
  locus_rank == 2,
  .(
    QueryID,
    second_chr = blast_chr,
    second_snp_bp = blast_snp_bp,
    second_pident = pident,
    second_qcovhsp = qcovhsp,
    second_bitscore = bitscore,
    second_evalue = evalue
  )
]


# ============================================================
# 16. BUILD QUERY-LEVEL SUMMARY FOR ALL 2,085 MARKERS
# ============================================================

query_summary2 <- merge(
  manifest2,
  exact_counts2,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summary2 <- merge(
  query_summary2,
  locus_counts2,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summary2 <- merge(
  query_summary2,
  best2_small,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)

query_summary2 <- merge(
  query_summary2,
  second2,
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)


# ============================================================
# 17. ZERO-FILL NO-HIT COUNTS
# ============================================================

query_summary2[
  is.na(exact_full_length_loci),
  exact_full_length_loci := 0L
]

query_summary2[
  is.na(number_of_BLAST_loci),
  number_of_BLAST_loci := 0L
]


# ============================================================
# 18. BEST-vs-SECOND SCORE SEPARATION
# ============================================================

query_summary2[
  ,
  bitscore_gap :=
    best_bitscore - second_bitscore
]

query_summary2[
  ,
  bitscore_ratio :=
    fifelse(
      !is.na(best_bitscore) &
        !is.na(second_bitscore) &
        second_bitscore != 0,
      best_bitscore / second_bitscore,
      NA_real_
    )
]


# ============================================================
# 19. CONSERVATIVE INITIAL MAPPING CLASS
#
# Non-exact alignments remain under review.
# No arbitrary confidence threshold is introduced here.
# ============================================================

query_summary2[
  ,
  mapping_class_initial :=
    fifelse(

      number_of_BLAST_loci == 0,

      "NO_BLAST_HIT",

      fifelse(

        is.na(best_snp_inside_alignment) |
          best_snp_inside_alignment == FALSE |
          is.na(best_snp_bp),

        "SNP_NOT_RELIABLY_ALIGNED",

        fifelse(

          exact_full_length_loci == 1 &
            best_exact_full_length == TRUE,

          "EXACT_UNIQUE_REFSEQ_MATCH",

          fifelse(

            exact_full_length_loci > 1,

            "EXACT_MULTIPLE_REFSEQ_MATCH",

            "NONEXACT_REQUIRES_CONFIDENCE_REVIEW"
          )
        )
      )
    )
]


# ============================================================
# 20. DArT CONSENSUS-MAP CHROMOSOME AGREEMENT
#
# Supporting evidence only.
# It does not overwrite BLAST chromosome assignments.
# ============================================================

query_summary2[
  ,
  DArT_BLAST_chr_match :=
    !is.na(DArT_map_chr) &
    DArT_map_chr != "" &
    !is.na(best_chr) &
    best_chr != "" &
    DArT_map_chr == best_chr
]


# ============================================================
# 21. RESTORE MANIFEST ORDER
# ============================================================

query_summary2[
  ,
  manifest_order :=
    match(
      QueryID,
      manifest2$QueryID
    )
]

setorder(
  query_summary2,
  manifest_order
)


# ============================================================
# 22. MAIN SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 12 SUMMARY\n")
cat("========================================\n")

cat(
  "Total markers:",
  nrow(query_summary2),
  "\n"
)

cat(
  "Markers with >=1 BLAST locus:",
  sum(
    query_summary2$number_of_BLAST_loci > 0
  ),
  "\n"
)

cat(
  "Markers with no BLAST hit:",
  sum(
    query_summary2$number_of_BLAST_loci == 0
  ),
  "\n"
)

cat(
  "Best hit contains model SNP:",
  sum(
    query_summary2$best_snp_inside_alignment,
    na.rm = TRUE
  ),
  "\n"
)

cat("\nInitial mapping classes:\n")

print(
  table(
    query_summary2$mapping_class_initial,
    useNA = "ifany"
  )
)


# ============================================================
# 23. BEST-HIT QUALITY
# ============================================================

cat("\n========================================\n")
cat("BEST-HIT QUALITY\n")
cat("========================================\n")

cat("\nIdentity (%):\n")
print(
  summary(
    query_summary2$best_pident
  )
)

cat("\nCoverage (%):\n")
print(
  summary(
    query_summary2$best_qcovhsp
  )
)

cat("\nBit score:\n")
print(
  summary(
    query_summary2$best_bitscore
  )
)

cat("\nBest-vs-second bit-score gap:\n")
print(
  summary(
    query_summary2$bitscore_gap
  )
)


# ============================================================
# 24. DArT CHROMOSOME SUPPORT
# ============================================================

cat("\n========================================\n")
cat("DArT CONSENSUS CHROMOSOME vs BLAST\n")
cat("========================================\n")

comparable_chr <- query_summary2[
  !is.na(DArT_map_chr) &
    DArT_map_chr != "" &
    !is.na(best_chr) &
    best_chr != ""
]

cat(
  "Comparable markers:",
  nrow(comparable_chr),
  "\n"
)

cat(
  "Chromosome agreement:",
  sum(
    comparable_chr$DArT_BLAST_chr_match,
    na.rm = TRUE
  ),
  "/",
  nrow(comparable_chr),
  "\n"
)

if (nrow(comparable_chr) > 0) {

  cat(
    "Agreement percentage:",
    round(
      100 *
        mean(
          comparable_chr$DArT_BLAST_chr_match,
          na.rm = TRUE
        ),
      2
    ),
    "%\n"
  )
}


# ============================================================
# 25. RESULT BY PRE-BLAST MOESM6 SEQUENCE CLASS
# ============================================================

cat("\n========================================\n")
cat("MOESM6 SEQUENCE CLASS vs BLAST CLASS\n")
cat("========================================\n\n")

print(
  table(
    query_summary2$preBLAST_MOESM6_sequence_class,
    query_summary2$mapping_class_initial,
    useNA = "ifany"
  )
)


# ============================================================
# 26. EXACT-MULTIPLE LOCUS COUNTS
# ============================================================

exact_multiple2 <- query_summary2[
  mapping_class_initial ==
    "EXACT_MULTIPLE_REFSEQ_MATCH"
]

cat("\n========================================\n")
cat("EXACT MULTIPLE-MAPPING GROUP\n")
cat("========================================\n")

cat(
  "Markers:",
  nrow(exact_multiple2),
  "\n"
)

if (nrow(exact_multiple2) > 0) {

  cat(
    "\nExact loci per marker:\n"
  )

  print(
    table(
      exact_multiple2$exact_full_length_loci
    )
  )
}


# ============================================================
# 27. SAVE RESULTS
# ============================================================

all_hits_file <- file.path(
  REFERENCE_DIR,
  "STEP12_2085_BLAST_ALL_HITS_WITH_SNP_COORDINATES.csv"
)

all_loci_file <- file.path(
  REFERENCE_DIR,
  "STEP12_2085_BLAST_DISTINCT_LOCI.csv"
)

summary_file <- file.path(
  REFERENCE_DIR,
  "STEP12_2085_BLAST_QUERY_SUMMARY.csv"
)

fwrite(
  blast2,
  all_hits_file
)

fwrite(
  blast2_loci,
  all_loci_file
)

fwrite(
  query_summary2,
  summary_file
)


cat("\nFiles saved:\n")
cat(all_hits_file, "\n")
cat(all_loci_file, "\n")
cat(summary_file, "\n")


cat("\n========================================\n")
cat("STEP 12 FINISHED\n")
cat("========================================\n")
