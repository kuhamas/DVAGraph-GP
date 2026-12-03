# ============================================================
# STEP 5 — PARSE AND AUDIT 503-MARKER BLAST RESULTS
# ============================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 5 — PARSE 503 BLAST RESULTS\n")
cat("========================================\n")


# ============================================================
# 1. FILES
# ============================================================

blast_file <- file.path(
  root,
  "reference",
  "STEP4_503_markers_BLAST_results.txt"
)

manifest_file <- file.path(
  root,
  "reference",
  "STEP3_503_markers_BLAST_manifest.csv"
)

cat("BLAST file exists   :", file.exists(blast_file), "\n")
cat("Manifest file exists:", file.exists(manifest_file), "\n")

if (!file.exists(blast_file)) {
  stop("BLAST result file not found.")
}

if (!file.exists(manifest_file)) {
  stop("BLAST manifest file not found.")
}


# ============================================================
# 2. READ BLAST TABULAR DATA
# ============================================================

blast_lines <- readLines(blast_file)

data_lines <- blast_lines[
  !grepl("^#", blast_lines) &
    nzchar(trimws(blast_lines))
]

if (length(data_lines) == 0) {
  stop("No BLAST hit rows found.")
}

blast <- fread(
  text = paste(data_lines, collapse = "\n"),
  sep = "\t",
  header = FALSE
)

setnames(
  blast,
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

cat("\nTotal BLAST hit rows:", nrow(blast), "\n")
cat(
  "Queries with at least one BLAST hit:",
  uniqueN(blast$QueryID),
  "\n"
)


# ============================================================
# 3. READ MANIFEST
# ============================================================

manifest <- fread(manifest_file)

cat(
  "Total queries in manifest:",
  nrow(manifest),
  "\n"
)

if (nrow(manifest) != 503) {
  stop("Manifest does not contain 503 markers.")
}

manifest[
  ,
  snp_query_position := DArT_SnpPosition + 1L
]


# ============================================================
# 4. BTOP FUNCTION
#
# Maps a query nucleotide position to the corresponding
# physical subject/reference coordinate.
#
# This handles:
#   - plus strand
#   - minus strand
#   - mismatches
#   - insertions/deletions
#
# If the SNP itself aligns to a gap in the reference,
# the function returns NA.
# ============================================================

map_query_position_btop <- function(
    qstart,
    sstart,
    send,
    btop,
    target_qpos
) {
  
  if (
    is.na(qstart) ||
    is.na(sstart) ||
    is.na(send) ||
    is.na(btop) ||
    is.na(target_qpos)
  ) {
    return(NA_integer_)
  }
  
  # Subject coordinate movement
  step <- ifelse(send >= sstart, 1L, -1L)
  
  # Current query and subject positions
  qcur <- as.integer(qstart)
  scur <- as.integer(sstart)
  
  # Split BTOP into:
  # numbers = consecutive matches
  # pairs   = mismatch/gap operations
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
    
    # --------------------------------------------------------
    # Consecutive matching bases
    # --------------------------------------------------------
    
    if (grepl("^[0-9]+$", tok)) {
      
      nmatch <- as.integer(tok)
      
      if (nmatch > 0) {
        
        q_end_block <- qcur + nmatch - 1L
        
        if (
          target_qpos >= qcur &&
          target_qpos <= q_end_block
        ) {
          
          offset <- target_qpos - qcur
          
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
      
      # ------------------------------------------------------
      # BTOP mismatch/gap pair
      #
      # first character  = query
      # second character = subject
      # ------------------------------------------------------
      
      pair <- strsplit(tok, "")[[1]]
      
      qbase <- pair[1]
      sbase <- pair[2]
      
      query_advances   <- qbase != "-"
      subject_advances <- sbase != "-"
      
      if (
        query_advances &&
        qcur == target_qpos
      ) {
        
        # Query SNP aligned to a subject gap
        if (!subject_advances) {
          return(NA_integer_)
        }
        
        return(as.integer(scur))
      }
      
      if (query_advances) {
        qcur <- qcur + 1L
      }
      
      if (subject_advances) {
        scur <- scur + step
      }
    }
  }
  
  return(NA_integer_)
}


# ============================================================
# 5. ATTACH SNP POSITION TO EVERY BLAST HIT
# ============================================================

blast <- merge(
  blast,
  manifest[
    ,
    .(
      QueryID,
      MarkerID,
      DArT_SNP,
      DArT_SnpPosition,
      snp_query_position,
      preBLAST_sequence_status
    )
  ],
  by = "QueryID",
  all.x = TRUE,
  sort = FALSE
)


# ============================================================
# 6. CHECK WHETHER SNP IS INSIDE EACH ALIGNMENT
# ============================================================

blast[
  ,
  snp_inside_alignment :=
    snp_query_position >= pmin(qstart, qend) &
    snp_query_position <= pmax(qstart, qend)
]


# ============================================================
# 7. CALCULATE PHYSICAL SNP COORDINATE USING BTOP
# ============================================================

blast[
  ,
  blast_snp_bp := mapply(
    map_query_position_btop,
    qstart,
    sstart,
    send,
    btop,
    snp_query_position
  )
]


# ============================================================
# 8. EXACT FULL-LENGTH HIT FLAG
# ============================================================

blast[
  ,
  exact_full_length :=
    pident == 100 &
    qcovhsp == 100 &
    qstart == 1 &
    qend == qlen &
    mismatch == 0 &
    gapopen == 0
]


# ============================================================
# 9. DEFINE PHYSICAL LOCUS
#
# We use chromosome + SNP coordinate.
# This avoids counting duplicate HSP rows at the same locus
# as separate genomic mappings.
# ============================================================

blast[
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
# 10. COLLAPSE DUPLICATE HITS TO THE SAME LOCUS
# ============================================================

setorder(
  blast,
  QueryID,
  locus_key,
  evalue,
  -bitscore,
  -qcovhsp,
  -pident,
  -alignment_length
)

blast_loci <- blast[
  ,
  .SD[1],
  by = .(
    QueryID,
    locus_key
  )
]


cat(
  "Distinct query-locus mappings:",
  nrow(blast_loci),
  "\n"
)


# ============================================================
# 11. ORDER LOCI WITHIN EACH QUERY
# ============================================================

setorder(
  blast_loci,
  QueryID,
  evalue,
  -bitscore,
  -qcovhsp,
  -pident,
  -alignment_length
)

blast_loci[
  ,
  locus_rank := seq_len(.N),
  by = QueryID
]


# ============================================================
# 12. NUMBER OF EXACT FULL-LENGTH LOCI PER QUERY
# ============================================================

exact_counts <- blast_loci[
  ,
  .(
    exact_full_length_loci =
      sum(exact_full_length, na.rm = TRUE)
  ),
  by = QueryID
]


# ============================================================
# 13. BEST LOCUS FOR EACH QUERY
# ============================================================

best <- blast_loci[
  locus_rank == 1
]


# ============================================================
# 14. SECOND-BEST LOCUS INFORMATION
# ============================================================

second <- blast_loci[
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
# 15. NUMBER OF LOCI/HITS PER QUERY
# ============================================================

locus_counts <- blast_loci[
  ,
  .(
    number_of_BLAST_loci = .N
  ),
  by = QueryID
]


# ============================================================
# 16. BUILD QUERY-LEVEL SUMMARY
# ============================================================

query_summary <- merge(
  manifest,
  exact_counts,
  by = "QueryID",
  all.x = TRUE
)

query_summary <- merge(
  query_summary,
  locus_counts,
  by = "QueryID",
  all.x = TRUE
)

best_small <- best[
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
    
    best_snp_inside_alignment =
      snp_inside_alignment,
    
    best_exact_full_length =
      exact_full_length
  )
]

query_summary <- merge(
  query_summary,
  best_small,
  by = "QueryID",
  all.x = TRUE
)

query_summary <- merge(
  query_summary,
  second,
  by = "QueryID",
  all.x = TRUE
)


# ============================================================
# 17. REPLACE MISSING COUNTS WITH ZERO
# ============================================================

query_summary[
  is.na(exact_full_length_loci),
  exact_full_length_loci := 0L
]

query_summary[
  is.na(number_of_BLAST_loci),
  number_of_BLAST_loci := 0L
]


# ============================================================
# 18. SCORE SEPARATION FROM SECOND-BEST LOCUS
# ============================================================

query_summary[
  ,
  bitscore_gap := best_bitscore - second_bitscore
]

query_summary[
  ,
  bitscore_ratio := best_bitscore / second_bitscore
]


# ============================================================
# 19. INITIAL CONSERVATIVE MAPPING CLASS
#
# IMPORTANT:
# We deliberately do NOT yet force non-exact hits into
# "unique" vs "ambiguous".
#
# First we inspect their score distribution.
# ============================================================

query_summary[
  ,
  mapping_class_initial := fifelse(
    
    number_of_BLAST_loci == 0,
    "NO_BLAST_HIT",
    
    fifelse(
      
      !best_snp_inside_alignment |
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
# 20. RESTORE MANIFEST ORDER
# ============================================================

query_summary[
  ,
  manifest_order := match(
    QueryID,
    manifest$QueryID
  )
]

setorder(
  query_summary,
  manifest_order
)


# ============================================================
# 21. SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 5 SUMMARY\n")
cat("========================================\n")

cat(
  "Total manifest markers:",
  nrow(query_summary),
  "\n"
)

cat(
  "Markers with >=1 BLAST locus:",
  sum(query_summary$number_of_BLAST_loci > 0),
  "\n"
)

cat(
  "Markers with no BLAST hit:",
  sum(query_summary$number_of_BLAST_loci == 0),
  "\n"
)

cat(
  "Best hit contains SNP:",
  sum(
    query_summary$best_snp_inside_alignment,
    na.rm = TRUE
  ),
  "\n"
)


cat("\nInitial mapping classes:\n")

print(
  table(
    query_summary$mapping_class_initial,
    useNA = "ifany"
  )
)


# ============================================================
# 22. BEST-HIT QUALITY DISTRIBUTIONS
# ============================================================

cat("\n========================================\n")
cat("BEST-HIT QUALITY\n")
cat("========================================\n")

cat("\nBest-hit identity (%):\n")

print(
  summary(
    query_summary$best_pident
  )
)

cat("\nBest-hit query coverage (%):\n")

print(
  summary(
    query_summary$best_qcovhsp
  )
)

cat("\nBest-hit bit score:\n")

print(
  summary(
    query_summary$best_bitscore
  )
)

cat("\nBest-vs-second bitscore gap:\n")

print(
  summary(
    query_summary$bitscore_gap
  )
)


# ============================================================
# 23. PRE-BLAST GROUP vs RESULT
# ============================================================

cat("\n========================================\n")
cat("PRE-BLAST STATUS vs BLAST CLASS\n")
cat("========================================\n\n")

print(
  table(
    query_summary$preBLAST_sequence_status,
    query_summary$mapping_class_initial,
    useNA = "ifany"
  )
)


# ============================================================
# 24. SAVE ALL-HIT / ALL-LOCUS / QUERY SUMMARY TABLES
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

all_hits_file <- file.path(
  reference_dir,
  "STEP5_503_BLAST_ALL_HITS_WITH_SNP_COORDINATES.csv"
)

all_loci_file <- file.path(
  reference_dir,
  "STEP5_503_BLAST_DISTINCT_LOCI.csv"
)

summary_file <- file.path(
  reference_dir,
  "STEP5_503_BLAST_QUERY_SUMMARY.csv"
)

fwrite(
  blast,
  all_hits_file
)

fwrite(
  blast_loci,
  all_loci_file
)

fwrite(
  query_summary,
  summary_file
)


cat("\nFiles saved:\n")
cat(all_hits_file, "\n")
cat(all_loci_file, "\n")
cat(summary_file, "\n")


cat("\n========================================\n")
cat("STEP 5 FINISHED\n")
cat("========================================\n")
