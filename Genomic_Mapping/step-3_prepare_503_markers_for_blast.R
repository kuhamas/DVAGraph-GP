===================================================

library(data.table)

cat("\n========================================\n")
cat("STEP 6C — PREPARE BLAST QUERY\n")
cat("========================================\n")


# ============================================================
# 1. TAKE ALL 503 MARKERS WITH RAW SEQUENCE
#    BUT WITHOUT EXACT MOESM6 FULL-ID MAPPING
# ============================================================

blast_targets <- master[
  has_raw_DArTseq == TRUE &
    has_exact_MOESM6 == FALSE
]

cat(
  "Markers selected for BLAST:",
  nrow(blast_targets),
  "\n"
)

if (nrow(blast_targets) != 503) {
  stop("Expected 503 BLAST targets.")
}


# ============================================================
# 2. CLEAN DNA SEQUENCES
# ============================================================

blast_targets[
  ,
  blast_sequence := toupper(
    gsub("\\s+", "", DArT_AlleleSequence)
  )
]

blast_targets[
  ,
  sequence_length := nchar(blast_sequence)
]

blast_targets[
  ,
  valid_DNA := grepl(
    "^[ACGTN]+$",
    blast_sequence
  )
]


cat(
  "Valid DNA sequences:",
  sum(blast_targets$valid_DNA),
  "/",
  nrow(blast_targets),
  "\n"
)

cat(
  "Sequence-length distribution:\n"
)

print(
  table(blast_targets$sequence_length)
)

if (!all(blast_targets$valid_DNA)) {
  stop("Some sequences contain unexpected characters.")
}


# ============================================================
# 3. CREATE SAFE QUERY IDs
# ============================================================

blast_targets[
  ,
  QueryID := sprintf(
    "MAP%04d",
    seq_len(.N)
  )
]


# ============================================================
# 4. CREATE FASTA
# ============================================================

reference_dir <- file.path(
  root,
  "reference"
)

query_fasta <- file.path(
  reference_dir,
  "STEP6C_503_markers_for_BLAST.fa"
)

fasta_lines <- unlist(
  lapply(
    seq_len(nrow(blast_targets)),
    function(i) {
      c(
        paste0(">", blast_targets$QueryID[i]),
        blast_targets$blast_sequence[i]
      )
    }
  )
)

writeLines(
  fasta_lines,
  query_fasta
)


# ============================================================
# 5. CREATE MANIFEST
# ============================================================

blast_manifest <- blast_targets[
  ,
  .(
    QueryID,
    MarkerID,
    DArT_SNP,
    DArT_SnpPosition,
    DArT_CallRate,
    sequence_length
  )
]

# Attach Step-6B sequence-match category
blast_manifest <- merge(
  blast_manifest,
  seq_targets[
    ,
    .(
      MarkerID,
      MOESM6_sequence_occurrences
    )
  ],
  by = "MarkerID",
  all.x = TRUE,
  sort = FALSE
)

blast_manifest[
  ,
  preBLAST_sequence_status := fifelse(
    MOESM6_sequence_occurrences == 1,
    "UNIQUE_MOESM6_SEQUENCE",
    fifelse(
      MOESM6_sequence_occurrences > 1,
      "AMBIGUOUS_MOESM6_SEQUENCE",
      "NO_EXACT_MOESM6_SEQUENCE"
    )
  )
]


manifest_file <- file.path(
  reference_dir,
  "STEP6C_503_markers_BLAST_manifest.csv"
)

fwrite(
  blast_manifest,
  manifest_file
)


# ============================================================
# 6. SUMMARY
# ============================================================

cat("\n========================================\n")
cat("503-MARKER BLAST MANIFEST SUMMARY\n")
cat("========================================\n")

cat(
  "Total queries:",
  nrow(blast_manifest),
  "\n"
)

print(
  table(
    blast_manifest$preBLAST_sequence_status
  )
)

cat("\nFASTA created:\n")
cat(query_fasta, "\n")

cat("\nManifest created:\n")
cat(manifest_file, "\n")

cat(
  "\nFASTA exists:",
  file.exists(query_fasta),
  "\n"
)

cat(
  "Manifest exists:",
  file.exists(manifest_file),
  "\n"
)

cat("\n========================================\n")
cat("STEP 6C FINISHED\n")
cat("========================================\n")

