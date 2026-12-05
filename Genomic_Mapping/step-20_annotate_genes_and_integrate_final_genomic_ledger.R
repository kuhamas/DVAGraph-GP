# ============================================================
# STEP 20 — FINAL CORRECTED COMPLETE GENE ANNOTATION
#
# DVAGraph-GP Wheat2000
#
# PURPOSE
# ------------------------------------------------------------
# A. Annotate 6,248 high-confidence physical SNP features.
#
# B. Annotate 429 unique high-confidence composite-component
#    tag intervals.
#
# C. Attach the 429 unique tag annotations back to:
#       - 440 component occurrences
#       - 437 composite model features
#
# D. Merge all annotation back into the frozen
#    17,694-feature Step 19 ledger.
#
# SCIENTIFIC RULES
# ------------------------------------------------------------
# 1. SNPs are annotated as single physical positions.
#
# 2. Composite component tags are annotated as genomic
#    intervals, NOT converted to artificial SNPs.
#
# 3. All overlapping genes are retained.
#
# 4. Intergenic loci receive nearest-gene information.
#
# 5. Equal nearest-gene ties are retained.
#
# 6. Strand is ignored for physical overlap/proximity.
#
# 7. Gene proximity/overlap does NOT establish causality.
# ============================================================


# ============================================================
# 0. REQUIRED PACKAGES
# ============================================================

required_packages <- c(
  "data.table",
  "rtracklayer",
  "GenomicRanges",
  "IRanges",
  "S4Vectors"
)


missing_packages <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    FUN.VALUE = logical(1),
    quietly = TRUE
  )
]


if (length(missing_packages) > 0) {
  
  stop(
    paste0(
      "\nMissing required packages:\n",
      paste(
        missing_packages,
        collapse = ", "
      ),
      "\n\nInstall them first, then rerun STEP 20."
    )
  )
}


library(data.table)
library(rtracklayer)
library(GenomicRanges)
library(IRanges)
library(S4Vectors)


cat("\n========================================\n")
cat("STEP 20 — FINAL IWGSC GENE ANNOTATION\n")
cat("========================================\n")


# ============================================================
# 1. PATHS
# ============================================================

root <- "yourpath"

reference_dir <- file.path(
  root,
  "reference"
)


ledger_file <- file.path(
  reference_dir,
  "STEP19_FINAL_17694_GENOMIC_MAPPING_LEDGER.csv"
)


composite_occurrence_file <- file.path(
  reference_dir,
  "STEP19_COMPOSITE_EXACT_UNIQUE_TAG_LOCUS_OCCURRENCES.csv"
)


composite_unique_file <- file.path(
  reference_dir,
  "STEP19_COMPOSITE_UNIQUE_HIGH_CONFIDENCE_TAG_LOCI.csv"
)


gff_file <- file.path(
  reference_dir,
  "Triticum_aestivum.IWGSC.63.gff3.gz"
)


output_dir <- file.path(
  reference_dir,
  "STEP20_GENE_ANNOTATION"
)


if (!dir.exists(output_dir)) {
  
  dir.create(
    output_dir,
    recursive = TRUE
  )
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

normalize_chr <- function(x) {
  
  x <- trimws(
    as.character(x)
  )
  
  x <- sub(
    "^chr",
    "",
    x,
    ignore.case = TRUE
  )
  
  x <- gsub(
    "\\s+",
    "",
    x
  )
  
  x[
    is.na(x) |
      x %in% c(
        "",
        "NA",
        "NaN",
        "NULL"
      )
  ] <- NA_character_
  
  x
}


clean_character <- function(x) {
  
  x <- trimws(
    as.character(x)
  )
  
  x[
    is.na(x) |
      x %in% c(
        "",
        "NA",
        "NaN",
        "NULL"
      )
  ] <- NA_character_
  
  x
}


to_logical_safe <- function(x) {
  
  if (is.logical(x)) {
    return(x)
  }
  
  if (is.numeric(x) || is.integer(x)) {
    return(
      !is.na(x) &
        x != 0
    )
  }
  
  xx <- toupper(
    trimws(
      as.character(x)
    )
  )
  
  xx %in% c(
    "TRUE",
    "T",
    "1",
    "YES",
    "Y"
  )
}


assert_columns <- function(
    dt,
    required,
    object_name
) {
  
  missing <- setdiff(
    required,
    names(dt)
  )
  
  if (length(missing) > 0) {
    
    stop(
      paste0(
        "\nMissing required column(s) in ",
        object_name,
        ":\n",
        paste(
          missing,
          collapse = ", "
        )
      )
    )
  }
}


collapse_unique_nonempty <- function(x) {
  
  x <- clean_character(x)
  
  x <- x[
    !is.na(x)
  ]
  
  if (length(x) == 0) {
    
    return(
      NA_character_
    )
  }
  
  paste(
    unique(x),
    collapse = ";"
  )
}


# ============================================================
# 3. INPUT FILE CHECK
# ============================================================

cat("\n========================================\n")
cat("INPUT FILE CHECK\n")
cat("========================================\n")


cat(
  "Step 19 ledger exists:",
  file.exists(ledger_file),
  "\n"
)

cat(
  "Composite occurrence table exists:",
  file.exists(composite_occurrence_file),
  "\n"
)

cat(
  "Composite unique-tag table exists:",
  file.exists(composite_unique_file),
  "\n"
)

cat(
  "IWGSC GFF3 exists:",
  file.exists(gff_file),
  "\n"
)


if (!file.exists(ledger_file)) {
  stop("Step 19 final ledger not found.")
}

if (!file.exists(composite_occurrence_file)) {
  stop("Step 19 composite occurrence table not found.")
}

if (!file.exists(composite_unique_file)) {
  stop("Step 19 unique composite-tag table not found.")
}

if (!file.exists(gff_file)) {
  stop("IWGSC GFF3 file not found.")
}


# ============================================================
# 4. READ STEP 19 OUTPUTS
# ============================================================

ledger <- fread(
  ledger_file
)


composite_occurrences <- fread(
  composite_occurrence_file
)


composite_unique <- fread(
  composite_unique_file
)


# ============================================================
# 5. REQUIRED COLUMN CHECK
# ============================================================

assert_columns(
  ledger,
  c(
    "MarkerID",
    "model_order",
    "Physical_chr",
    "Physical_bp_1based",
    "high_confidence_single_SNP",
    "high_confidence_composite_tag_locus",
    "is_composite_feature"
  ),
  "Step 19 final ledger"
)


assert_columns(
  composite_occurrences,
  c(
    "MarkerID",
    "model_order",
    "component_index",
    "component_clone_id",
    "QueryID",
    "accepted_tag_chr",
    "accepted_tag_start_bp",
    "accepted_tag_end_bp",
    "accepted_tag_locus_key",
    "consensus_vs_refseq_chr_match"
  ),
  "Step 19 composite occurrence table"
)


assert_columns(
  composite_unique,
  c(
    "component_clone_id",
    "QueryID",
    "accepted_tag_chr",
    "accepted_tag_start_bp",
    "accepted_tag_end_bp",
    "accepted_tag_locus_key"
  ),
  "Step 19 unique composite-tag table"
)


# ============================================================
# 6. STANDARDIZE IDENTIFIERS AND FLAGS
# ============================================================

ledger[
  ,
  MarkerID :=
    as.character(MarkerID)
]


composite_occurrences[
  ,
  MarkerID :=
    as.character(MarkerID)
]


composite_occurrences[
  ,
  component_clone_id :=
    as.character(component_clone_id)
]


composite_unique[
  ,
  component_clone_id :=
    as.character(component_clone_id)
]


ledger[
  ,
  high_confidence_single_SNP :=
    to_logical_safe(
      high_confidence_single_SNP
    )
]


ledger[
  ,
  high_confidence_composite_tag_locus :=
    to_logical_safe(
      high_confidence_composite_tag_locus
    )
]


ledger[
  ,
  is_composite_feature :=
    to_logical_safe(
      is_composite_feature
    )
]


# ============================================================
# 7. STEP 19 INPUT AUDIT
# ============================================================

cat("\n========================================\n")
cat("STEP 19 INPUT AUDIT\n")
cat("========================================\n")


cat(
  "Full ledger rows:",
  nrow(ledger),
  "\n"
)


cat(
  "Unique MarkerIDs:",
  uniqueN(
    ledger$MarkerID
  ),
  "\n"
)


cat(
  "High-confidence physical SNP features:",
  sum(
    ledger$high_confidence_single_SNP,
    na.rm = TRUE
  ),
  "\n"
)


cat(
  "Composite features with high-confidence tag locus:",
  sum(
    ledger$high_confidence_composite_tag_locus,
    na.rm = TRUE
  ),
  "\n"
)


cat(
  "Composite tag-locus occurrences:",
  nrow(composite_occurrences),
  "\n"
)


cat(
  "Unique composite tag loci:",
  nrow(composite_unique),
  "\n"
)


if (nrow(ledger) != 17694) {
  
  stop(
    paste(
      "Expected 17,694 ledger rows but found",
      nrow(ledger)
    )
  )
}


if (uniqueN(ledger$MarkerID) != 17694) {
  
  stop(
    "Expected 17,694 unique MarkerIDs."
  )
}


if (
  sum(
    ledger$high_confidence_single_SNP,
    na.rm = TRUE
  ) != 6248
) {
  
  stop(
    "Expected exactly 6,248 high-confidence SNP features."
  )
}


if (
  sum(
    ledger$high_confidence_composite_tag_locus,
    na.rm = TRUE
  ) != 437
) {
  
  stop(
    paste0(
      "Expected exactly 437 composite features ",
      "with high-confidence tag loci."
    )
  )
}


if (nrow(composite_occurrences) != 440) {
  
  stop(
    paste(
      "Expected 440 composite tag occurrences but found",
      nrow(composite_occurrences)
    )
  )
}


if (nrow(composite_unique) != 429) {
  
  stop(
    paste(
      "Expected 429 unique composite tag loci but found",
      nrow(composite_unique)
    )
  )
}


# ============================================================
# 8. CHECK COMPOSITE TABLE CONSISTENCY
# ============================================================

occurrence_clone_ids <- unique(
  composite_occurrences$component_clone_id
)


unique_clone_ids <- unique(
  composite_unique$component_clone_id
)


cat(
  "\nUnique component clones among 440 occurrences:",
  length(occurrence_clone_ids),
  "\n"
)


cat(
  "Unique component clones in 429-locus table:",
  length(unique_clone_ids),
  "\n"
)


missing_from_unique <- setdiff(
  occurrence_clone_ids,
  unique_clone_ids
)


extra_in_unique <- setdiff(
  unique_clone_ids,
  occurrence_clone_ids
)


cat(
  "Occurrence clones missing from unique table:",
  length(missing_from_unique),
  "\n"
)


cat(
  "Unique-table clones absent from occurrences:",
  length(extra_in_unique),
  "\n"
)


if (
  length(missing_from_unique) > 0 |
  length(extra_in_unique) > 0
) {
  
  stop(
    "Composite occurrence and unique-tag tables do not contain identical clone sets."
  )
}


# ============================================================
# 9. IMPORT IWGSC GFF3
# ============================================================

cat("\n========================================\n")
cat("IMPORTING IWGSC GFF3\n")
cat("========================================\n")


cat(
  "Importing:\n",
  gff_file,
  "\n"
)


gff <- rtracklayer::import(
  gff_file
)


cat(
  "Total GFF3 features imported:",
  length(gff),
  "\n"
)


if (length(gff) == 0) {
  
  stop(
    "GFF3 import returned zero features."
  )
}


# ============================================================
# 10. GFF3 METADATA AUDIT
# ============================================================

gff_metadata_columns <- names(
  mcols(gff)
)


cat("\nGFF3 metadata columns:\n")


print(
  gff_metadata_columns
)


if (!"type" %in% gff_metadata_columns) {
  
  stop(
    "Imported GFF3 has no 'type' metadata column."
  )
}


# ============================================================
# 11. EXTRACT GENE FEATURES ONLY
# ============================================================

gene_rows <- which(
  as.character(
    mcols(gff)$type
  ) == "gene"
)


genes_original <- gff[
  gene_rows
]


cat(
  "\nGene features extracted:",
  length(genes_original),
  "\n"
)


if (length(genes_original) == 0) {
  
  stop(
    "No type='gene' records found in GFF3."
  )
}


# GFF object is no longer required.
rm(gff)

invisible(
  gc()
)


# ============================================================
# 12. NORMALIZE GENE CHROMOSOME NAMES
# ============================================================

gene_chr <- normalize_chr(
  as.character(
    seqnames(
      genes_original
    )
  )
)


if (any(is.na(gene_chr))) {
  
  stop(
    "At least one gene feature has an unusable chromosome name."
  )
}


genes <- GRanges(
  
  seqnames =
    gene_chr,
  
  ranges =
    ranges(
      genes_original
    ),
  
  strand =
    strand(
      genes_original
    )
)


mcols(genes) <-
  mcols(
    genes_original
  )


rm(
  genes_original
)

invisible(
  gc()
)


# ============================================================
# 13. ROBUST GFF3 METADATA EXTRACTION
#
# Corrected:
# mcols(gr)[[field]]
#
# Also performs row-wise fallback:
# e.g. ID first, then gene_id, then Name.
# ============================================================

get_metadata_field <- function(
    gr,
    candidates
) {
  
  available <- candidates[
    candidates %in%
      names(
        mcols(gr)
      )
  ]
  
  
  result <- rep(
    NA_character_,
    length(gr)
  )
  
  
  if (length(available) == 0) {
    
    return(result)
  }
  
  
  for (field_name in available) {
    
    values <- as.character(
      mcols(gr)[[field_name]]
    )
    
    
    values <- clean_character(
      values
    )
    
    
    use_rows <- is.na(result) &
      !is.na(values)
    
    
    result[
      use_rows
    ] <- values[
      use_rows
    ]
  }
  
  
  result
}


# ------------------------------------------------------------
# Gene ID
# ------------------------------------------------------------

Gene_ID_raw <- get_metadata_field(
  genes,
  c(
    "ID",
    "gene_id",
    "Name"
  )
)


Gene_ID <- sub(
  "^gene:",
  "",
  Gene_ID_raw
)


# ------------------------------------------------------------
# Gene Name
# ------------------------------------------------------------

Gene_Name <- get_metadata_field(
  genes,
  c(
    "Name",
    "gene_id",
    "ID"
  )
)


Gene_Name <- sub(
  "^gene:",
  "",
  Gene_Name
)


# ------------------------------------------------------------
# Gene biotype
# ------------------------------------------------------------

Gene_Biotype <- get_metadata_field(
  genes,
  c(
    "biotype",
    "gene_biotype"
  )
)


# ------------------------------------------------------------
# Gene description
# ------------------------------------------------------------

Gene_Description <- get_metadata_field(
  genes,
  c(
    "description",
    "Description"
  )
)


cat("\n========================================\n")
cat("GENE METADATA EXTRACTION CHECK\n")
cat("========================================\n")


cat(
  "Gene records:",
  length(genes),
  "\n"
)


cat(
  "Non-missing Gene IDs:",
  sum(
    !is.na(Gene_ID)
  ),
  "\n"
)


cat(
  "Non-missing Gene names:",
  sum(
    !is.na(Gene_Name)
  ),
  "\n"
)


cat(
  "Non-missing Gene biotypes:",
  sum(
    !is.na(Gene_Biotype)
  ),
  "\n"
)


cat(
  "Non-missing Gene descriptions:",
  sum(
    !is.na(Gene_Description)
  ),
  "\n"
)


if (any(is.na(Gene_ID))) {
  
  stop(
    paste0(
      "At least one GFF3 gene feature lacks a usable gene ID. ",
      "Stop before annotation."
    )
  )
}


# ============================================================
# 14. ATTACH CLEAN METADATA TO GENE GRANGES
# ============================================================

mcols(genes)$STEP20_Gene_ID_raw <-
  Gene_ID_raw


mcols(genes)$STEP20_Gene_ID <-
  Gene_ID


mcols(genes)$STEP20_Gene_Name <-
  Gene_Name


mcols(genes)$STEP20_Gene_Biotype <-
  Gene_Biotype


mcols(genes)$STEP20_Gene_Description <-
  Gene_Description


# ============================================================
# 15. REMOVE ONLY EXACT DUPLICATE GENE FEATURES
#
# Different overlapping genes are preserved.
# ============================================================

gene_audit_dt <- data.table(
  
  gene_index =
    seq_along(genes),
  
  Gene_chr =
    as.character(
      seqnames(genes)
    ),
  
  Gene_start =
    start(genes),
  
  Gene_end =
    end(genes),
  
  Gene_strand =
    as.character(
      strand(genes)
    ),
  
  Gene_ID =
    mcols(genes)$STEP20_Gene_ID
)


duplicate_gene_rows <- duplicated(
  gene_audit_dt[
    ,
    .(
      Gene_chr,
      Gene_start,
      Gene_end,
      Gene_strand,
      Gene_ID
    )
  ]
)


cat(
  "\nExact duplicate gene features:",
  sum(duplicate_gene_rows),
  "\n"
)


if (any(duplicate_gene_rows)) {
  
  genes <- genes[
    !duplicate_gene_rows
  ]
}


# Sort for clean/reproducible genomic ordering.
genes <- sort(
  genes,
  ignore.strand = TRUE
)


# ============================================================
# 16. BUILD FINAL GENE REFERENCE TABLE
# ============================================================

gene_dt <- data.table(
  
  gene_index =
    seq_along(genes),
  
  Gene_chr =
    as.character(
      seqnames(genes)
    ),
  
  Gene_start =
    start(genes),
  
  Gene_end =
    end(genes),
  
  Gene_strand =
    as.character(
      strand(genes)
    ),
  
  Gene_ID_raw =
    as.character(
      mcols(genes)$STEP20_Gene_ID_raw
    ),
  
  Gene_ID =
    as.character(
      mcols(genes)$STEP20_Gene_ID
    ),
  
  Gene_Name =
    as.character(
      mcols(genes)$STEP20_Gene_Name
    ),
  
  Gene_Biotype =
    as.character(
      mcols(genes)$STEP20_Gene_Biotype
    ),
  
  Gene_Description =
    as.character(
      mcols(genes)$STEP20_Gene_Description
    )
)


# ============================================================
# 17. GENE REFERENCE AUDIT
# ============================================================

cat("\n========================================\n")
cat("GENE REFERENCE AUDIT\n")
cat("========================================\n")


cat(
  "Final gene features:",
  length(genes),
  "\n"
)


cat(
  "Unique Gene IDs:",
  uniqueN(
    gene_dt$Gene_ID
  ),
  "\n"
)


gene_chr_counts <- gene_dt[
  ,
  .N,
  by = Gene_chr
][
  order(Gene_chr)
]


print(
  gene_chr_counts
)


gene_reference_file <- file.path(
  output_dir,
  "STEP20_IWGSC_GENE_REFERENCE.csv"
)


gene_chr_count_file <- file.path(
  output_dir,
  "STEP20_IWGSC_GENE_COUNTS_BY_CHROMOSOME.csv"
)


fwrite(
  gene_dt,
  gene_reference_file
)


fwrite(
  gene_chr_counts,
  gene_chr_count_file
)


# ============================================================
# 18. PREPARE 6,248 SNP QUERIES
# ============================================================

snp_queries <- ledger[
  high_confidence_single_SNP == TRUE,
  .(
    MarkerID,
    model_order,
    
    SNP_chr =
      normalize_chr(
        Physical_chr
      ),
    
    SNP_bp =
      suppressWarnings(
        as.integer(
          Physical_bp_1based
        )
      )
  )
]


snp_queries[
  ,
  `:=`(
    SNP_start =
      SNP_bp,
    
    SNP_end =
      SNP_bp
  )
]


cat("\n========================================\n")
cat("SNP QUERY AUDIT\n")
cat("========================================\n")


cat(
  "SNP query rows:",
  nrow(snp_queries),
  "\n"
)


cat(
  "Unique SNP MarkerIDs:",
  uniqueN(
    snp_queries$MarkerID
  ),
  "\n"
)


cat(
  "Missing SNP chromosome:",
  sum(
    is.na(
      snp_queries$SNP_chr
    )
  ),
  "\n"
)


cat(
  "Missing SNP coordinate:",
  sum(
    is.na(
      snp_queries$SNP_bp
    )
  ),
  "\n"
)


cat(
  "Non-positive SNP coordinate:",
  sum(
    !is.na(
      snp_queries$SNP_bp
    ) &
      snp_queries$SNP_bp <= 0
  ),
  "\n"
)


if (nrow(snp_queries) != 6248) {
  
  stop(
    "Expected exactly 6,248 SNP query rows."
  )
}


if (
  uniqueN(
    snp_queries$MarkerID
  ) != 6248
) {
  
  stop(
    "6,248 SNP MarkerIDs are not unique."
  )
}


if (
  any(
    is.na(
      snp_queries$SNP_chr
    )
  )
) {
  
  stop(
    "At least one high-confidence SNP has missing chromosome."
  )
}


if (
  any(
    is.na(
      snp_queries$SNP_bp
    )
  )
) {
  
  stop(
    "At least one high-confidence SNP has missing coordinate."
  )
}


if (
  any(
    snp_queries$SNP_bp <= 0
  )
) {
  
  stop(
    "At least one SNP has a non-positive coordinate."
  )
}


# ============================================================
# 19. PREPARE 429 UNIQUE COMPOSITE TAG INTERVALS
# ============================================================

tag_queries <- composite_unique[
  ,
  .(
    component_clone_id,
    QueryID,
    
    Tag_chr =
      normalize_chr(
        accepted_tag_chr
      ),
    
    original_start =
      suppressWarnings(
        as.integer(
          accepted_tag_start_bp
        )
      ),
    
    original_end =
      suppressWarnings(
        as.integer(
          accepted_tag_end_bp
        )
      ),
    
    accepted_tag_locus_key
  )
]


tag_queries[
  ,
  `:=`(
    
    Tag_start =
      pmin(
        original_start,
        original_end
      ),
    
    Tag_end =
      pmax(
        original_start,
        original_end
      )
  )
]


cat("\n========================================\n")
cat("COMPOSITE TAG QUERY AUDIT\n")
cat("========================================\n")


cat(
  "Tag query rows:",
  nrow(tag_queries),
  "\n"
)


cat(
  "Unique component clone IDs:",
  uniqueN(
    tag_queries$component_clone_id
  ),
  "\n"
)


cat(
  "Missing tag chromosome:",
  sum(
    is.na(
      tag_queries$Tag_chr
    )
  ),
  "\n"
)


cat(
  "Missing tag start:",
  sum(
    is.na(
      tag_queries$Tag_start
    )
  ),
  "\n"
)


cat(
  "Missing tag end:",
  sum(
    is.na(
      tag_queries$Tag_end
    )
  ),
  "\n"
)


cat(
  "Invalid tag intervals:",
  sum(
    !is.na(
      tag_queries$Tag_start
    ) &
      !is.na(
        tag_queries$Tag_end
      ) &
      (
        tag_queries$Tag_start <= 0 |
          tag_queries$Tag_end <
          tag_queries$Tag_start
      )
  ),
  "\n"
)


if (nrow(tag_queries) != 429) {
  
  stop(
    "Expected exactly 429 unique tag queries."
  )
}


if (
  uniqueN(
    tag_queries$component_clone_id
  ) != 429
) {
  
  stop(
    "429 component clone IDs are not unique."
  )
}


if (
  any(
    is.na(
      tag_queries$Tag_chr
    )
  ) |
  any(
    is.na(
      tag_queries$Tag_start
    )
  ) |
  any(
    is.na(
      tag_queries$Tag_end
    )
  )
) {
  
  stop(
    "At least one accepted tag locus has missing coordinates."
  )
}


if (
  any(
    tag_queries$Tag_start <= 0 |
    tag_queries$Tag_end <
    tag_queries$Tag_start
  )
) {
  
  stop(
    "At least one composite tag interval is invalid."
  )
}


# ============================================================
# 20. CHROMOSOME COMPATIBILITY CHECK
# ============================================================

gene_chromosomes <- unique(
  as.character(
    seqnames(genes)
  )
)


snp_chromosomes <- unique(
  snp_queries$SNP_chr
)


tag_chromosomes <- unique(
  tag_queries$Tag_chr
)


missing_snp_chr <- setdiff(
  snp_chromosomes,
  gene_chromosomes
)


missing_tag_chr <- setdiff(
  tag_chromosomes,
  gene_chromosomes
)


cat("\n========================================\n")
cat("CHROMOSOME COMPATIBILITY CHECK\n")
cat("========================================\n")


cat(
  "SNP chromosomes absent from GFF3:",
  length(missing_snp_chr),
  "\n"
)


if (length(missing_snp_chr) > 0) {
  
  print(
    missing_snp_chr
  )
}


cat(
  "Tag chromosomes absent from GFF3:",
  length(missing_tag_chr),
  "\n"
)


if (length(missing_tag_chr) > 0) {
  
  print(
    missing_tag_chr
  )
}


if (
  length(missing_snp_chr) > 0 |
  length(missing_tag_chr) > 0
) {
  
  stop(
    paste0(
      "Step 19 chromosome names and GFF3 gene chromosome ",
      "names are not fully compatible."
    )
  )
}


cat(
  "Chromosome compatibility check: PASSED\n"
)


# ============================================================
# 21. GENERIC GENOMIC QUERY ANNOTATION FUNCTION
# ============================================================

annotate_queries <- function(
    query_dt,
    id_col,
    chr_col,
    start_col,
    end_col,
    query_label,
    genes,
    gene_dt
) {
  
  cat("\n----------------------------------------\n")
  cat(
    "ANNOTATING:",
    query_label,
    "\n"
  )
  cat("----------------------------------------\n")
  
  
  if (
    uniqueN(
      query_dt[[id_col]]
    ) != nrow(query_dt)
  ) {
    
    stop(
      paste0(
        query_label,
        ": query identifiers are not unique."
      )
    )
  }
  
  
  query_gr <- GRanges(
    
    seqnames =
      as.character(
        query_dt[[chr_col]]
      ),
    
    ranges =
      IRanges(
        start =
          as.integer(
            query_dt[[start_col]]
          ),
        
        end =
          as.integer(
            query_dt[[end_col]]
          )
      ),
    
    strand =
      "*"
  )
  
  
  # ----------------------------------------------------------
  # A. ALL OVERLAPPING GENES
  # ----------------------------------------------------------
  
  overlap_hits <- findOverlaps(
    query_gr,
    genes,
    ignore.strand = TRUE
  )
  
  
  overlapping_query_indices <- unique(
    queryHits(
      overlap_hits
    )
  )
  
  
  cat(
    "Queries with >=1 gene overlap:",
    length(
      overlapping_query_indices
    ),
    "\n"
  )
  
  
  if (length(overlap_hits) > 0) {
    
    q_idx <- queryHits(
      overlap_hits
    )
    
    g_idx <- subjectHits(
      overlap_hits
    )
    
    
    overlap_start <- pmax(
      start(
        query_gr[
          q_idx
        ]
      ),
      start(
        genes[
          g_idx
        ]
      )
    )
    
    
    overlap_end <- pmin(
      end(
        query_gr[
          q_idx
        ]
      ),
      end(
        genes[
          g_idx
        ]
      )
    )
    
    
    overlap_detail <- data.table(
      
      query_index =
        q_idx,
      
      Query_ID =
        as.character(
          query_dt[[id_col]][
            q_idx
          ]
        ),
      
      Query_chr =
        as.character(
          query_dt[[chr_col]][
            q_idx
          ]
        ),
      
      Query_start =
        as.integer(
          query_dt[[start_col]][
            q_idx
          ]
        ),
      
      Query_end =
        as.integer(
          query_dt[[end_col]][
            q_idx
          ]
        ),
      
      Gene_ID =
        gene_dt$Gene_ID[
          g_idx
        ],
      
      Gene_Name =
        gene_dt$Gene_Name[
          g_idx
        ],
      
      Gene_Biotype =
        gene_dt$Gene_Biotype[
          g_idx
        ],
      
      Gene_Description =
        gene_dt$Gene_Description[
          g_idx
        ],
      
      Gene_chr =
        gene_dt$Gene_chr[
          g_idx
        ],
      
      Gene_start =
        gene_dt$Gene_start[
          g_idx
        ],
      
      Gene_end =
        gene_dt$Gene_end[
          g_idx
        ],
      
      Gene_strand =
        gene_dt$Gene_strand[
          g_idx
        ],
      
      Overlap_start =
        overlap_start,
      
      Overlap_end =
        overlap_end,
      
      Overlap_width_bp =
        overlap_end -
        overlap_start +
        1L
    )
    
    
    overlap_detail <- unique(
      overlap_detail
    )
    
    
    overlap_summary <- overlap_detail[
      ,
      .(
        Overlapping_gene_count =
          uniqueN(
            Gene_ID
          ),
        
        Overlapping_gene_IDs =
          collapse_unique_nonempty(
            Gene_ID
          ),
        
        Overlapping_gene_names =
          collapse_unique_nonempty(
            Gene_Name
          ),
        
        Overlapping_gene_biotypes =
          collapse_unique_nonempty(
            Gene_Biotype
          ),
        
        Overlapping_gene_descriptions =
          collapse_unique_nonempty(
            Gene_Description
          )
      ),
      by =
        query_index
    ]
    
    
  } else {
    
    overlap_detail <- data.table(
      
      query_index =
        integer(),
      
      Query_ID =
        character(),
      
      Query_chr =
        character(),
      
      Query_start =
        integer(),
      
      Query_end =
        integer(),
      
      Gene_ID =
        character(),
      
      Gene_Name =
        character(),
      
      Gene_Biotype =
        character(),
      
      Gene_Description =
        character(),
      
      Gene_chr =
        character(),
      
      Gene_start =
        integer(),
      
      Gene_end =
        integer(),
      
      Gene_strand =
        character(),
      
      Overlap_start =
        integer(),
      
      Overlap_end =
        integer(),
      
      Overlap_width_bp =
        integer()
    )
    
    
    overlap_summary <- data.table(
      
      query_index =
        integer(),
      
      Overlapping_gene_count =
        integer(),
      
      Overlapping_gene_IDs =
        character(),
      
      Overlapping_gene_names =
        character(),
      
      Overlapping_gene_biotypes =
        character(),
      
      Overlapping_gene_descriptions =
        character()
    )
  }
  
  
  # ----------------------------------------------------------
  # B. INTERGENIC QUERIES
  # ----------------------------------------------------------
  
  nonoverlap_indices <- setdiff(
    seq_len(
      nrow(query_dt)
    ),
    overlapping_query_indices
  )
  
  
  cat(
    "Intergenic queries requiring nearest-gene search:",
    length(nonoverlap_indices),
    "\n"
  )
  
  
  # ----------------------------------------------------------
  # C. FIND ALL TIED NEAREST GENES
  # ----------------------------------------------------------
  
  if (length(nonoverlap_indices) > 0) {
    
    nearest_hits <- nearest(
      query_gr[
        nonoverlap_indices
      ],
      genes,
      select = "all",
      ignore.strand = TRUE
    )
    
    
    if (length(nearest_hits) > 0) {
      
      local_q_idx <- queryHits(
        nearest_hits
      )
      
      
      global_q_idx <- nonoverlap_indices[
        local_q_idx
      ]
      
      
      g_idx <- subjectHits(
        nearest_hits
      )
      
      
      q_start <- start(
        query_gr[
          global_q_idx
        ]
      )
      
      
      q_end <- end(
        query_gr[
          global_q_idx
        ]
      )
      
      
      g_start <- start(
        genes[
          g_idx
        ]
      )
      
      
      g_end <- end(
        genes[
          g_idx
        ]
      )
      
      
      nearest_side <- ifelse(
        g_end < q_start,
        "LEFT_OF_QUERY",
        ifelse(
          g_start > q_end,
          "RIGHT_OF_QUERY",
          "OVERLAP"
        )
      )
      
      
      nearest_distance <- ifelse(
        g_end < q_start,
        
        q_start -
          g_end,
        
        ifelse(
          g_start > q_end,
          
          g_start -
            q_end,
          
          0L
        )
      )
      
      
      nearest_detail <- data.table(
        
        query_index =
          global_q_idx,
        
        Query_ID =
          as.character(
            query_dt[[id_col]][
              global_q_idx
            ]
          ),
        
        Query_chr =
          as.character(
            query_dt[[chr_col]][
              global_q_idx
            ]
          ),
        
        Query_start =
          as.integer(
            query_dt[[start_col]][
              global_q_idx
            ]
          ),
        
        Query_end =
          as.integer(
            query_dt[[end_col]][
              global_q_idx
            ]
          ),
        
        Gene_ID =
          gene_dt$Gene_ID[
            g_idx
          ],
        
        Gene_Name =
          gene_dt$Gene_Name[
            g_idx
          ],
        
        Gene_Biotype =
          gene_dt$Gene_Biotype[
            g_idx
          ],
        
        Gene_Description =
          gene_dt$Gene_Description[
            g_idx
          ],
        
        Gene_chr =
          gene_dt$Gene_chr[
            g_idx
          ],
        
        Gene_start =
          gene_dt$Gene_start[
            g_idx
          ],
        
        Gene_end =
          gene_dt$Gene_end[
            g_idx
          ],
        
        Gene_strand =
          gene_dt$Gene_strand[
            g_idx
          ],
        
        Nearest_gene_side_genomic =
          nearest_side,
        
        Nearest_gene_distance_bp =
          as.integer(
            nearest_distance
          )
      )
      
      
      nearest_detail <- unique(
        nearest_detail
      )
      
      
      nearest_summary <- nearest_detail[
        ,
        .(
          Nearest_gene_count =
            uniqueN(
              Gene_ID
            ),
          
          Nearest_gene_IDs =
            collapse_unique_nonempty(
              Gene_ID
            ),
          
          Nearest_gene_names =
            collapse_unique_nonempty(
              Gene_Name
            ),
          
          Nearest_gene_biotypes =
            collapse_unique_nonempty(
              Gene_Biotype
            ),
          
          Nearest_gene_descriptions =
            collapse_unique_nonempty(
              Gene_Description
            ),
          
          Nearest_gene_sides_genomic =
            collapse_unique_nonempty(
              Nearest_gene_side_genomic
            ),
          
          Nearest_gene_distance_bp =
            min(
              Nearest_gene_distance_bp,
              na.rm = TRUE
            )
        ),
        by =
          query_index
      ]
      
      
    } else {
      
      nearest_detail <- data.table(
        
        query_index =
          integer(),
        
        Query_ID =
          character(),
        
        Query_chr =
          character(),
        
        Query_start =
          integer(),
        
        Query_end =
          integer(),
        
        Gene_ID =
          character(),
        
        Gene_Name =
          character(),
        
        Gene_Biotype =
          character(),
        
        Gene_Description =
          character(),
        
        Gene_chr =
          character(),
        
        Gene_start =
          integer(),
        
        Gene_end =
          integer(),
        
        Gene_strand =
          character(),
        
        Nearest_gene_side_genomic =
          character(),
        
        Nearest_gene_distance_bp =
          integer()
      )
      
      
      nearest_summary <- data.table(
        
        query_index =
          integer(),
        
        Nearest_gene_count =
          integer(),
        
        Nearest_gene_IDs =
          character(),
        
        Nearest_gene_names =
          character(),
        
        Nearest_gene_biotypes =
          character(),
        
        Nearest_gene_descriptions =
          character(),
        
        Nearest_gene_sides_genomic =
          character(),
        
        Nearest_gene_distance_bp =
          integer()
      )
    }
    
    
  } else {
    
    nearest_detail <- data.table(
      
      query_index =
        integer(),
      
      Query_ID =
        character(),
      
      Query_chr =
        character(),
      
      Query_start =
        integer(),
      
      Query_end =
        integer(),
      
      Gene_ID =
        character(),
      
      Gene_Name =
        character(),
      
      Gene_Biotype =
        character(),
      
      Gene_Description =
        character(),
      
      Gene_chr =
        character(),
      
      Gene_start =
        integer(),
      
      Gene_end =
        integer(),
      
      Gene_strand =
        character(),
      
      Nearest_gene_side_genomic =
        character(),
      
      Nearest_gene_distance_bp =
        integer()
    )
    
    
    nearest_summary <- data.table(
      
      query_index =
        integer(),
      
      Nearest_gene_count =
        integer(),
      
      Nearest_gene_IDs =
        character(),
      
      Nearest_gene_names =
        character(),
      
      Nearest_gene_biotypes =
        character(),
      
      Nearest_gene_descriptions =
        character(),
      
      Nearest_gene_sides_genomic =
        character(),
      
      Nearest_gene_distance_bp =
        integer()
    )
  }
  
  
  # ----------------------------------------------------------
  # D. ONE ROW PER QUERY SUMMARY
  # ----------------------------------------------------------
  
  annotation_summary <- copy(
    query_dt
  )
  
  
  annotation_summary[
    ,
    query_index :=
      seq_len(.N)
  ]
  
  
  annotation_summary <- merge(
    annotation_summary,
    overlap_summary,
    by = "query_index",
    all.x = TRUE,
    sort = FALSE
  )
  
  
  annotation_summary <- merge(
    annotation_summary,
    nearest_summary,
    by = "query_index",
    all.x = TRUE,
    sort = FALSE
  )
  
  
  annotation_summary[
    is.na(
      Overlapping_gene_count
    ),
    Overlapping_gene_count :=
      0L
  ]
  
  
  annotation_summary[
    is.na(
      Nearest_gene_count
    ),
    Nearest_gene_count :=
      0L
  ]
  
  
  annotation_summary[
    ,
    Gene_annotation_status :=
      fifelse(
        
        Overlapping_gene_count > 0,
        
        "GENE_OVERLAP",
        
        fifelse(
          
          Nearest_gene_count > 0,
          
          "INTERGENIC_NEAREST_GENE",
          
          "NO_GENE_AVAILABLE_ON_CHROMOSOME"
        )
      )
  ]
  
  
  annotation_summary[
    ,
    Primary_annotation_gene_IDs :=
      fifelse(
        
        Gene_annotation_status ==
          "GENE_OVERLAP",
        
        Overlapping_gene_IDs,
        
        Nearest_gene_IDs
      )
  ]
  
  
  annotation_summary[
    ,
    Primary_annotation_gene_biotypes :=
      fifelse(
        
        Gene_annotation_status ==
          "GENE_OVERLAP",
        
        Overlapping_gene_biotypes,
        
        Nearest_gene_biotypes
      )
  ]
  
  
  setorder(
    annotation_summary,
    query_index
  )
  
  
  annotation_summary[
    ,
    query_index :=
      NULL
  ]
  
  
  if (
    "query_index" %in%
    names(overlap_detail)
  ) {
    
    overlap_detail[
      ,
      query_index :=
        NULL
    ]
  }
  
  
  if (
    "query_index" %in%
    names(nearest_detail)
  ) {
    
    nearest_detail[
      ,
      query_index :=
        NULL
    ]
  }
  
  
  cat(
    "Final annotated queries:",
    nrow(annotation_summary),
    "\n"
  )
  
  
  cat(
    "Gene-overlapping:",
    sum(
      annotation_summary$
        Gene_annotation_status ==
        "GENE_OVERLAP"
    ),
    "\n"
  )
  
  
  cat(
    "Intergenic with nearest gene:",
    sum(
      annotation_summary$
        Gene_annotation_status ==
        "INTERGENIC_NEAREST_GENE"
    ),
    "\n"
  )
  
  
  cat(
    "No gene available:",
    sum(
      annotation_summary$
        Gene_annotation_status ==
        "NO_GENE_AVAILABLE_ON_CHROMOSOME"
    ),
    "\n"
  )
  
  
  list(
    
    summary =
      annotation_summary,
    
    overlap_detail =
      overlap_detail,
    
    nearest_detail =
      nearest_detail
  )
}


# ============================================================
# 22. ANNOTATE 6,248 PHYSICAL SNPs
# ============================================================

snp_result <- annotate_queries(
  
  query_dt =
    snp_queries,
  
  id_col =
    "MarkerID",
  
  chr_col =
    "SNP_chr",
  
  start_col =
    "SNP_start",
  
  end_col =
    "SNP_end",
  
  query_label =
    "6,248 HIGH-CONFIDENCE PHYSICAL SNPs",
  
  genes =
    genes,
  
  gene_dt =
    gene_dt
)


snp_annotation <-
  snp_result$summary


snp_overlap_detail <-
  snp_result$overlap_detail


snp_nearest_detail <-
  snp_result$nearest_detail


# ============================================================
# 23. SNP ANNOTATION SUMMARY
# ============================================================

cat("\n========================================\n")
cat("6,248 SNP ANNOTATION SUMMARY\n")
cat("========================================\n")


cat(
  "Annotated SNPs:",
  nrow(snp_annotation),
  "\n"
)


snp_status_counts <- snp_annotation[
  ,
  .N,
  by =
    Gene_annotation_status
][
  order(-N)
]


print(
  snp_status_counts
)


if (nrow(snp_annotation) != 6248) {
  
  stop(
    "SNP annotation output does not contain 6,248 rows."
  )
}


# ============================================================
# 24. ANNOTATE 429 UNIQUE COMPOSITE TAG INTERVALS
# ============================================================

tag_result <- annotate_queries(
  
  query_dt =
    tag_queries,
  
  id_col =
    "component_clone_id",
  
  chr_col =
    "Tag_chr",
  
  start_col =
    "Tag_start",
  
  end_col =
    "Tag_end",
  
  query_label =
    "429 UNIQUE COMPOSITE COMPONENT TAG INTERVALS",
  
  genes =
    genes,
  
  gene_dt =
    gene_dt
)


tag_annotation <-
  tag_result$summary


tag_overlap_detail <-
  tag_result$overlap_detail


tag_nearest_detail <-
  tag_result$nearest_detail


# ============================================================
# 25. COMPOSITE TAG ANNOTATION SUMMARY
# ============================================================

cat("\n========================================\n")
cat("429 COMPOSITE TAG ANNOTATION SUMMARY\n")
cat("========================================\n")


cat(
  "Annotated unique tags:",
  nrow(tag_annotation),
  "\n"
)


tag_status_counts <- tag_annotation[
  ,
  .N,
  by =
    Gene_annotation_status
][
  order(-N)
]


print(
  tag_status_counts
)


if (nrow(tag_annotation) != 429) {
  
  stop(
    "Composite tag annotation does not contain 429 rows."
  )
}


# ============================================================
# 26. ATTACH 429 UNIQUE TAG ANNOTATIONS TO
#     440 COMPONENT OCCURRENCES
# ============================================================

tag_annotation_small <- tag_annotation[
  ,
  .(
    component_clone_id,
    
    Tag_chr,
    Tag_start,
    Tag_end,
    
    Gene_annotation_status,
    
    Overlapping_gene_count,
    Overlapping_gene_IDs,
    Overlapping_gene_names,
    Overlapping_gene_biotypes,
    Overlapping_gene_descriptions,
    
    Nearest_gene_count,
    Nearest_gene_IDs,
    Nearest_gene_names,
    Nearest_gene_biotypes,
    Nearest_gene_descriptions,
    Nearest_gene_sides_genomic,
    Nearest_gene_distance_bp,
    
    Primary_annotation_gene_IDs,
    Primary_annotation_gene_biotypes
  )
]


composite_occurrence_annotation <- merge(
  
  composite_occurrences,
  
  tag_annotation_small,
  
  by =
    "component_clone_id",
  
  all.x = TRUE,
  
  sort = FALSE
)


cat("\n========================================\n")
cat("440 COMPOSITE OCCURRENCE CHECK\n")
cat("========================================\n")


cat(
  "Annotated component occurrences:",
  nrow(
    composite_occurrence_annotation
  ),
  "\n"
)


if (
  nrow(
    composite_occurrence_annotation
  ) != 440
) {
  
  stop(
    paste(
      "Expected 440 component occurrences but obtained",
      nrow(
        composite_occurrence_annotation
      )
    )
  )
}


if (
  any(
    is.na(
      composite_occurrence_annotation$
      Gene_annotation_status
    )
  )
) {
  
  stop(
    "At least one high-confidence composite occurrence lacks gene annotation."
  )
}


# ============================================================
# 27. CREATE COMPONENT-SPECIFIC TEXT SUMMARY
# ============================================================

composite_occurrence_annotation[
  ,
  Component_annotation_summary :=
    paste0(
      
      "component=",
      component_index,
      
      "|clone=",
      component_clone_id,
      
      "|locus=",
      accepted_tag_locus_key,
      
      "|status=",
      Gene_annotation_status,
      
      "|overlap_gene=",
      fifelse(
        is.na(
          Overlapping_gene_IDs
        ),
        "",
        Overlapping_gene_IDs
      ),
      
      "|nearest_gene=",
      fifelse(
        is.na(
          Nearest_gene_IDs
        ),
        "",
        Nearest_gene_IDs
      ),
      
      "|distance_bp=",
      fifelse(
        is.na(
          Nearest_gene_distance_bp
        ),
        "",
        as.character(
          Nearest_gene_distance_bp
        )
      )
    )
]


# ============================================================
# 28. COLLAPSE TO 437 COMPOSITE MODEL FEATURES
# ============================================================

composite_feature_annotation <-
  composite_occurrence_annotation[
    ,
    .(
      Composite_annotated_component_count =
        .N,
      
      Composite_component_clone_IDs =
        collapse_unique_nonempty(
          component_clone_id
        ),
      
      Composite_component_tag_loci =
        collapse_unique_nonempty(
          accepted_tag_locus_key
        ),
      
      Composite_component_annotation_statuses =
        collapse_unique_nonempty(
          Gene_annotation_status
        ),
      
      Composite_overlapping_gene_IDs =
        collapse_unique_nonempty(
          Overlapping_gene_IDs
        ),
      
      Composite_overlapping_gene_names =
        collapse_unique_nonempty(
          Overlapping_gene_names
        ),
      
      Composite_overlapping_gene_biotypes =
        collapse_unique_nonempty(
          Overlapping_gene_biotypes
        ),
      
      Composite_nearest_gene_IDs =
        collapse_unique_nonempty(
          Nearest_gene_IDs
        ),
      
      Composite_nearest_gene_names =
        collapse_unique_nonempty(
          Nearest_gene_names
        ),
      
      Composite_nearest_gene_biotypes =
        collapse_unique_nonempty(
          Nearest_gene_biotypes
        ),
      
      Composite_primary_annotation_gene_IDs =
        collapse_unique_nonempty(
          Primary_annotation_gene_IDs
        ),
      
      Composite_primary_annotation_gene_biotypes =
        collapse_unique_nonempty(
          Primary_annotation_gene_biotypes
        ),
      
      Composite_component_annotation_summary =
        paste(
          Component_annotation_summary,
          collapse = " || "
        )
    ),
    
    by = .(
      MarkerID,
      model_order
    )
  ]


cat("\n========================================\n")
cat("437 COMPOSITE FEATURE CHECK\n")
cat("========================================\n")


cat(
  "Composite model features annotated:",
  nrow(
    composite_feature_annotation
  ),
  "\n"
)


print(
  composite_feature_annotation[
    ,
    .N,
    by =
      Composite_annotated_component_count
  ][
    order(
      Composite_annotated_component_count
    )
  ]
)


if (
  nrow(
    composite_feature_annotation
  ) != 437
) {
  
  stop(
    paste(
      "Expected 437 composite features but obtained",
      nrow(
        composite_feature_annotation
      )
    )
  )
}


# ============================================================
# 29. PREPARE SNP ANNOTATION FOR FULL LEDGER
# ============================================================

snp_for_merge <- snp_annotation[
  ,
  .(
    MarkerID,
    model_order,
    
    SNP_gene_annotation_status =
      Gene_annotation_status,
    
    SNP_overlapping_gene_count =
      Overlapping_gene_count,
    
    SNP_overlapping_gene_IDs =
      Overlapping_gene_IDs,
    
    SNP_overlapping_gene_names =
      Overlapping_gene_names,
    
    SNP_overlapping_gene_biotypes =
      Overlapping_gene_biotypes,
    
    SNP_overlapping_gene_descriptions =
      Overlapping_gene_descriptions,
    
    SNP_nearest_gene_count =
      Nearest_gene_count,
    
    SNP_nearest_gene_IDs =
      Nearest_gene_IDs,
    
    SNP_nearest_gene_names =
      Nearest_gene_names,
    
    SNP_nearest_gene_biotypes =
      Nearest_gene_biotypes,
    
    SNP_nearest_gene_descriptions =
      Nearest_gene_descriptions,
    
    SNP_nearest_gene_sides_genomic =
      Nearest_gene_sides_genomic,
    
    SNP_nearest_gene_distance_bp =
      Nearest_gene_distance_bp,
    
    SNP_primary_annotation_gene_IDs =
      Primary_annotation_gene_IDs,
    
    SNP_primary_annotation_gene_biotypes =
      Primary_annotation_gene_biotypes
  )
]


# ============================================================
# 30. MERGE SNP ANNOTATION INTO 17,694 LEDGER
# ============================================================

final_gene_ledger <- merge(
  
  ledger,
  
  snp_for_merge,
  
  by = c(
    "MarkerID",
    "model_order"
  ),
  
  all.x = TRUE,
  
  sort = FALSE
)


if (
  nrow(
    final_gene_ledger
  ) != 17694
) {
  
  stop(
    "SNP annotation merge changed the ledger row count."
  )
}


# ============================================================
# 31. MERGE COMPOSITE ANNOTATION INTO FULL LEDGER
# ============================================================

final_gene_ledger <- merge(
  
  final_gene_ledger,
  
  composite_feature_annotation,
  
  by = c(
    "MarkerID",
    "model_order"
  ),
  
  all.x = TRUE,
  
  sort = FALSE
)


if (
  nrow(
    final_gene_ledger
  ) != 17694
) {
  
  stop(
    "Composite annotation merge changed the ledger row count."
  )
}


# ============================================================
# 32. DEFINE FINAL ANNOTATION UNIT
# ============================================================

final_gene_ledger[
  ,
  Gene_annotation_unit :=
    fifelse(
      
      high_confidence_single_SNP,
      
      "PHYSICAL_SNP",
      
      fifelse(
        
        high_confidence_composite_tag_locus,
        
        "COMPOSITE_COMPONENT_TAG_LOCUS",
        
        "NOT_GENE_ANNOTATED_IN_STEP20"
      )
    )
]


final_gene_ledger[
  ,
  Gene_annotation_available :=
    high_confidence_single_SNP |
    high_confidence_composite_tag_locus
]


# ============================================================
# 33. SNP / COMPOSITE SEPARATION SAFETY CHECK
# ============================================================

bad_composite_snp_annotation <-
  final_gene_ledger[
    is_composite_feature == TRUE &
      !is.na(
        SNP_gene_annotation_status
      )
  ]


cat("\n========================================\n")
cat("SNP / COMPOSITE SEPARATION CHECK\n")
cat("========================================\n")


cat(
  "Composite features carrying SNP annotation:",
  nrow(
    bad_composite_snp_annotation
  ),
  "\n"
)


if (
  nrow(
    bad_composite_snp_annotation
  ) > 0
) {
  
  stop(
    paste0(
      "Composite model features were incorrectly ",
      "assigned SNP annotation."
    )
  )
}


cat(
  "SNP/composite separation: PASSED\n"
)


# ============================================================
# 34. CHECK ALL 6,248 SNPs RECEIVED ANNOTATION
# ============================================================

missing_snp_annotation <-
  final_gene_ledger[
    high_confidence_single_SNP == TRUE &
      is.na(
        SNP_gene_annotation_status
      )
  ]


cat(
  "High-confidence SNPs missing annotation:",
  nrow(
    missing_snp_annotation
  ),
  "\n"
)


if (
  nrow(
    missing_snp_annotation
  ) > 0
) {
  
  stop(
    "One or more high-confidence SNPs failed annotation."
  )
}


# ============================================================
# 35. CHECK ALL 437 COMPOSITE FEATURES
# ============================================================

missing_composite_annotation <-
  final_gene_ledger[
    high_confidence_composite_tag_locus == TRUE &
      is.na(
        Composite_annotated_component_count
      )
  ]


cat(
  "High-confidence composite features missing annotation:",
  nrow(
    missing_composite_annotation
  ),
  "\n"
)


if (
  nrow(
    missing_composite_annotation
  ) > 0
) {
  
  stop(
    paste0(
      "One or more high-confidence composite features ",
      "failed annotation."
    )
  )
}


# ============================================================
# 36. RESTORE MODEL ORDER
# ============================================================

setorder(
  final_gene_ledger,
  model_order
)


# ============================================================
# 37. FINAL LEDGER CONSISTENCY CHECK
# ============================================================

cat("\n========================================\n")
cat("FINAL STEP 20 LEDGER CHECK\n")
cat("========================================\n")


cat(
  "Final ledger rows:",
  nrow(
    final_gene_ledger
  ),
  "\n"
)


cat(
  "Unique MarkerIDs:",
  uniqueN(
    final_gene_ledger$MarkerID
  ),
  "\n"
)


cat(
  "Physical SNP features annotated:",
  sum(
    !is.na(
      final_gene_ledger$
        SNP_gene_annotation_status
    )
  ),
  "\n"
)


cat(
  "Composite model features annotated:",
  sum(
    !is.na(
      final_gene_ledger$
        Composite_annotated_component_count
    )
  ),
  "\n"
)


cat(
  "Total genomic interpretation-ready features:",
  sum(
    final_gene_ledger$
      Gene_annotation_available,
    na.rm = TRUE
  ),
  "\n"
)


if (
  nrow(
    final_gene_ledger
  ) != 17694
) {
  
  stop(
    "Final Step 20 ledger does not contain 17,694 rows."
  )
}


if (
  uniqueN(
    final_gene_ledger$MarkerID
  ) != 17694
) {
  
  stop(
    "Final Step 20 MarkerIDs are not unique."
  )
}


if (
  sum(
    final_gene_ledger$
    Gene_annotation_available,
    na.rm = TRUE
  ) != 6685
) {
  
  stop(
    paste0(
      "Expected 6,685 genomic interpretation-ready ",
      "features but obtained a different number."
    )
  )
}


# ============================================================
# 38. SAVE SNP OUTPUTS
# ============================================================

snp_annotation_file <- file.path(
  output_dir,
  "STEP20_6248_SNP_GENE_ANNOTATION.csv"
)


snp_overlap_file <- file.path(
  output_dir,
  "STEP20_6248_SNP_GENE_OVERLAP_DETAIL.csv"
)


snp_nearest_file <- file.path(
  output_dir,
  "STEP20_6248_SNP_NEAREST_GENE_DETAIL.csv"
)


fwrite(
  snp_annotation,
  snp_annotation_file
)


fwrite(
  snp_overlap_detail,
  snp_overlap_file
)


fwrite(
  snp_nearest_detail,
  snp_nearest_file
)


# ============================================================
# 39. SAVE COMPOSITE TAG OUTPUTS
# ============================================================

tag_annotation_file <- file.path(
  output_dir,
  "STEP20_429_COMPOSITE_TAG_GENE_ANNOTATION.csv"
)


tag_overlap_file <- file.path(
  output_dir,
  "STEP20_429_COMPOSITE_TAG_GENE_OVERLAP_DETAIL.csv"
)


tag_nearest_file <- file.path(
  output_dir,
  "STEP20_429_COMPOSITE_TAG_NEAREST_GENE_DETAIL.csv"
)


fwrite(
  tag_annotation,
  tag_annotation_file
)


fwrite(
  tag_overlap_detail,
  tag_overlap_file
)


fwrite(
  tag_nearest_detail,
  tag_nearest_file
)


# ============================================================
# 40. SAVE COMPOSITE OCCURRENCE / FEATURE OUTPUTS
# ============================================================

composite_occurrence_annotation_file <- file.path(
  output_dir,
  "STEP20_440_COMPOSITE_OCCURRENCE_GENE_ANNOTATION.csv"
)


composite_feature_annotation_file <- file.path(
  output_dir,
  "STEP20_437_COMPOSITE_FEATURE_GENE_ANNOTATION.csv"
)


fwrite(
  composite_occurrence_annotation,
  composite_occurrence_annotation_file
)


fwrite(
  composite_feature_annotation,
  composite_feature_annotation_file
)


# ============================================================
# 41. SAVE FINAL 17,694-FEATURE LEDGER
# ============================================================

final_gene_ledger_file <- file.path(
  output_dir,
  "STEP20_FINAL_17694_LEDGER_WITH_GENE_ANNOTATION.csv"
)


fwrite(
  final_gene_ledger,
  final_gene_ledger_file
)


# ============================================================
# 42. SAVE ANNOTATION STATUS COUNTS
# ============================================================

snp_counts_file <- file.path(
  output_dir,
  "STEP20_SNP_GENE_ANNOTATION_STATUS_COUNTS.csv"
)


tag_counts_file <- file.path(
  output_dir,
  "STEP20_COMPOSITE_TAG_GENE_ANNOTATION_STATUS_COUNTS.csv"
)


fwrite(
  snp_status_counts,
  snp_counts_file
)


fwrite(
  tag_status_counts,
  tag_counts_file
)


# ============================================================
# 43. OUTPUT FILE AUDIT
# ============================================================

cat("\n========================================\n")
cat("STEP 20 OUTPUT FILE AUDIT\n")
cat("========================================\n")


output_files <- c(
  
  gene_reference_file,
  gene_chr_count_file,
  
  snp_annotation_file,
  snp_overlap_file,
  snp_nearest_file,
  
  tag_annotation_file,
  tag_overlap_file,
  tag_nearest_file,
  
  composite_occurrence_annotation_file,
  composite_feature_annotation_file,
  
  final_gene_ledger_file,
  
  snp_counts_file,
  tag_counts_file
)


file_audit <- data.table(
  
  File =
    output_files,
  
  Exists =
    file.exists(
      output_files
    ),
  
  Size_bytes =
    as.numeric(
      file.info(
        output_files
      )$size
    )
)


print(
  file_audit
)


if (
  any(
    !file_audit$Exists
  )
) {
  
  stop(
    "One or more Step 20 output files were not created."
  )
}


# ============================================================
# 44. FINAL STEP 20 SUMMARY
# ============================================================

cat("\n========================================\n")
cat("STEP 20 FINAL SUMMARY\n")
cat("========================================\n")


cat(
  "IWGSC gene features used:",
  length(genes),
  "\n"
)


cat(
  "\nPhysical SNP features annotated:",
  nrow(
    snp_annotation
  ),
  "\n"
)


cat(
  "SNPs overlapping >=1 gene:",
  sum(
    snp_annotation$
      Gene_annotation_status ==
      "GENE_OVERLAP"
  ),
  "\n"
)


cat(
  "Intergenic SNPs with nearest gene:",
  sum(
    snp_annotation$
      Gene_annotation_status ==
      "INTERGENIC_NEAREST_GENE"
  ),
  "\n"
)


cat(
  "SNPs with no gene available:",
  sum(
    snp_annotation$
      Gene_annotation_status ==
      "NO_GENE_AVAILABLE_ON_CHROMOSOME"
  ),
  "\n"
)


cat(
  "\nUnique composite tag intervals annotated:",
  nrow(
    tag_annotation
  ),
  "\n"
)


cat(
  "Composite tags overlapping >=1 gene:",
  sum(
    tag_annotation$
      Gene_annotation_status ==
      "GENE_OVERLAP"
  ),
  "\n"
)


cat(
  "Intergenic composite tags with nearest gene:",
  sum(
    tag_annotation$
      Gene_annotation_status ==
      "INTERGENIC_NEAREST_GENE"
  ),
  "\n"
)


cat(
  "Composite tags with no gene available:",
  sum(
    tag_annotation$
      Gene_annotation_status ==
      "NO_GENE_AVAILABLE_ON_CHROMOSOME"
  ),
  "\n"
)


cat(
  "\nComposite component occurrences annotated:",
  nrow(
    composite_occurrence_annotation
  ),
  "\n"
)


cat(
  "Composite model features annotated:",
  nrow(
    composite_feature_annotation
  ),
  "\n"
)


cat(
  "\nFinal model-feature ledger rows:",
  nrow(
    final_gene_ledger
  ),
  "\n"
)


cat(
  "Unique final MarkerIDs:",
  uniqueN(
    final_gene_ledger$MarkerID
  ),
  "\n"
)


cat(
  "Features with genomic annotation available:",
  sum(
    final_gene_ledger$
      Gene_annotation_available,
    na.rm = TRUE
  ),
  "\n"
)


cat(
  "\nExpected genomic interpretation-ready total: 6685\n"
)


cat(
  "\nOutput directory:\n",
  output_dir,
  "\n"
)


cat("\n========================================\n")
cat("STEP 20 FINISHED SUCCESSFULLY\n")
cat("========================================\n")
