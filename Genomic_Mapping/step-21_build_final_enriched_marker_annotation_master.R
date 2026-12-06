# ============================================================
# STEP 21 — FINAL ENRICHED MARKER ANNOTATION MASTER
# FINAL CORRECTED VERSION
#
# DVAGraph-GP Wheat2000
#
# INPUT 1:
# STEP20_FINAL_17694_LEDGER_WITH_GENE_ANNOTATION.csv
#
# INPUT 2:
# 41467_2020_18404_MOESM6_ESM.xlsx
# sheet: Hexaploid
#
# PURPOSE
# ------------------------------------------------------------
# 1. Keep ALL 17,694 model features.
#
# 2. Add published MOESM6 annotation using
#    EXACT FULL MarkerID only.
#
# 3. Preserve the frozen Step 20 genomic coordinates.
#
# 4. Never overwrite Step 20 coordinates using MOESM6.
#
# 5. Preserve original MOESM6 coordinate separately.
#
# 6. Compare Step 20 vs MOESM6 coordinates for QC.
#
# 7. Add:
#       Annotation
#       variants_impact
#       GeneName
#       GeneId
#       BioType
#
# 8. Detect any supposedly unresolved model feature that
#    unexpectedly has an exact MOESM6 full-ID mapping.
#
# 9. Create:
#       A. full 17,694-marker master
#       B. clean 17,694-marker interpretation view
#       C. 6,685 interpretation-ready subset
#       D. 5,032 exact MOESM6-match subset
#       E. QC tables
#
# IMPORTANT
# ------------------------------------------------------------
# Mapping_source is the CORRECT source-column name from
# the physical mapping workflow.
#
# Composite model features remain composite tag-locus
# features and are NOT converted to single SNPs.
# ============================================================


# ============================================================
# 0. REQUIRED PACKAGES
# ============================================================

required_packages <- c(
  "data.table",
  "readxl"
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
      "\nMissing required package(s):\n",
      paste(missing_packages, collapse = ", "),
      "\n\nInstall them and rerun STEP 21 from the beginning."
    )
  )
}

library(data.table)
library(readxl)


cat("\n========================================\n")
cat("STEP 21 — FINAL ENRICHED MARKER MASTER\n")
cat("========================================\n")


# ============================================================
# 1. PATHS
# ============================================================

root <- "yourpath"

reference_dir <- file.path(
  root,
  "reference"
)

step20_file <- file.path(
  reference_dir,
  "STEP20_GENE_ANNOTATION",
  "STEP20_FINAL_17694_LEDGER_WITH_GENE_ANNOTATION.csv"
)

moesm6_file <- file.path(
  root,
  "41467_2020_18404_MOESM6_ESM.xlsx"
)

output_dir <- file.path(
  reference_dir,
  "STEP21_FINAL_MARKER_ANNOTATION"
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

clean_character <- function(x) {
  
  x <- trimws(
    as.character(x)
  )
  
  bad <- is.na(x) |
    x %in% c(
      "",
      "NA",
      "NaN",
      "NULL",
      "null"
    )
  
  x[bad] <- NA_character_
  
  x
}


normalize_chr <- function(x) {
  
  x <- clean_character(x)
  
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
  
  x
}


to_logical_safe <- function(x) {
  
  if (is.logical(x)) {
    x[is.na(x)] <- FALSE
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
    required_columns,
    object_name
) {
  
  missing_columns <- setdiff(
    required_columns,
    names(dt)
  )
  
  if (length(missing_columns) > 0) {
    
    stop(
      paste0(
        "\nMissing required column(s) in ",
        object_name,
        ":\n",
        paste(
          missing_columns,
          collapse = ", "
        )
      )
    )
  }
}


has_information <- function(...) {
  
  values <- list(...)
  
  if (length(values) == 0) {
    return(logical())
  }
  
  result <- rep(
    FALSE,
    length(values[[1]])
  )
  
  for (x in values) {
    
    xx <- clean_character(x)
    
    result <- result |
      !is.na(xx)
  }
  
  result
}


# ============================================================
# 3. INPUT FILE CHECK
# ============================================================

cat("\n========================================\n")
cat("INPUT FILE CHECK\n")
cat("========================================\n")

cat(
  "Step 20 final ledger exists:",
  file.exists(step20_file),
  "\n"
)

cat(
  "MOESM6 Excel file exists:",
  file.exists(moesm6_file),
  "\n"
)

if (!file.exists(step20_file)) {
  stop(
    paste0(
      "Step 20 final ledger was not found:\n",
      step20_file
    )
  )
}

if (!file.exists(moesm6_file)) {
  stop(
    paste0(
      "MOESM6 workbook was not found:\n",
      moesm6_file
    )
  )
}


# ============================================================
# 4. READ STEP 20 MASTER
# ============================================================

step20 <- fread(
  step20_file
)


cat("\n========================================\n")
cat("STEP 20 MASTER CHECK\n")
cat("========================================\n")

cat(
  "Rows:",
  nrow(step20),
  "\n"
)

cat(
  "Unique MarkerIDs:",
  uniqueN(step20$MarkerID),
  "\n"
)

if (nrow(step20) != 17694) {
  stop(
    paste(
      "Expected 17,694 Step 20 rows but found",
      nrow(step20)
    )
  )
}

if (uniqueN(step20$MarkerID) != 17694) {
  stop(
    "Step 20 MarkerIDs are not unique."
  )
}


# ============================================================
# 5. MAPPING-SOURCE COLUMN CHECK
#
# Correct project column = Mapping_source
#
# A fallback is included only for robustness.
# ============================================================

cat("\nAvailable mapping-related columns:\n")

print(
  names(step20)[
    grepl(
      "mapping|source|physical",
      names(step20),
      ignore.case = TRUE
    )
  ]
)


if (!"Mapping_source" %in% names(step20)) {
  
  if ("Physical_mapping_source" %in% names(step20)) {
    
    cat(
      "\nRenaming Physical_mapping_source -> Mapping_source\n"
    )
    
    setnames(
      step20,
      "Physical_mapping_source",
      "Mapping_source"
    )
    
  } else {
    
    stop(
      paste0(
        "\nNeither Mapping_source nor Physical_mapping_source ",
        "exists in the Step 20 ledger."
      )
    )
  }
}


# ============================================================
# 6. REQUIRED STEP 20 COLUMN CHECK
# ============================================================

required_step20_columns <- c(
  "MarkerID",
  "model_order",
  "Physical_chr",
  "Physical_bp_1based",
  "Physical_mapping_status",
  "Mapping_source",
  "high_confidence_single_SNP",
  "high_confidence_composite_tag_locus",
  "Gene_annotation_available"
)


assert_columns(
  step20,
  required_step20_columns,
  "Step 20 final ledger"
)


cat(
  "\nRequired Step 20 columns: PASSED\n"
)


# ============================================================
# 7. STANDARDIZE STEP 20 DATA
# ============================================================

step20[
  ,
  MarkerID :=
    clean_character(MarkerID)
]


if (any(is.na(step20$MarkerID))) {
  stop(
    "Step 20 contains missing MarkerIDs."
  )
}


step20[
  ,
  high_confidence_single_SNP :=
    to_logical_safe(
      high_confidence_single_SNP
    )
]


step20[
  ,
  high_confidence_composite_tag_locus :=
    to_logical_safe(
      high_confidence_composite_tag_locus
    )
]


step20[
  ,
  Gene_annotation_available :=
    to_logical_safe(
      Gene_annotation_available
    )
]


step20[
  ,
  Physical_chr_clean :=
    normalize_chr(
      Physical_chr
    )
]


step20[
  ,
  Physical_bp_1based_numeric :=
    suppressWarnings(
      as.numeric(
        Physical_bp_1based
      )
    )
]


step20[
  ,
  Mapping_source :=
    clean_character(
      Mapping_source
    )
]


# ============================================================
# 8. STEP 20 COUNT CHECK
# ============================================================

n_single_snp <- sum(
  step20$high_confidence_single_SNP,
  na.rm = TRUE
)

n_composite_ready <- sum(
  step20$high_confidence_composite_tag_locus,
  na.rm = TRUE
)

n_interpretation_ready <- sum(
  step20$Gene_annotation_available,
  na.rm = TRUE
)


cat("\n========================================\n")
cat("STEP 20 COUNT CHECK\n")
cat("========================================\n")

cat(
  "High-confidence physical SNP features:",
  n_single_snp,
  "\n"
)

cat(
  "High-confidence composite features:",
  n_composite_ready,
  "\n"
)

cat(
  "Genomic interpretation-ready features:",
  n_interpretation_ready,
  "\n"
)


if (n_single_snp != 6248) {
  stop(
    "Expected exactly 6,248 high-confidence physical SNP features."
  )
}

if (n_composite_ready != 437) {
  stop(
    "Expected exactly 437 high-confidence composite features."
  )
}

if (n_interpretation_ready != 6685) {
  stop(
    "Expected exactly 6,685 genomic interpretation-ready features."
  )
}


# ============================================================
# 9. PHYSICAL MAPPING SOURCE COUNTS
# ============================================================

mapping_source_counts <- step20[
  high_confidence_single_SNP == TRUE,
  .N,
  by = Mapping_source
][
  order(-N)
]


cat("\n========================================\n")
cat("PHYSICAL MAPPING SOURCE COUNTS\n")
cat("========================================\n")

print(
  mapping_source_counts
)


exact_source_count <- step20[
  Mapping_source == "EXACT_MOESM6_ID",
  .N
]


cat(
  "\nEXACT_MOESM6_ID rows:",
  exact_source_count,
  "\n"
)


if (exact_source_count != 5032) {
  
  stop(
    paste(
      "Expected 5,032 EXACT_MOESM6_ID rows but found",
      exact_source_count
    )
  )
}


# ============================================================
# 10. INSPECT MOESM6 SHEETS
# ============================================================

moesm6_sheets <- excel_sheets(
  moesm6_file
)


cat("\n========================================\n")
cat("MOESM6 SHEET CHECK\n")
cat("========================================\n")

print(
  moesm6_sheets
)


if (!"Hexaploid" %in% moesm6_sheets) {
  
  stop(
    paste0(
      "MOESM6 sheet 'Hexaploid' was not found. ",
      "Stop before continuing."
    )
  )
}


# ============================================================
# 11. READ MOESM6 HEXAPLOID SHEET
# ============================================================

cat(
  "\nReading MOESM6 Hexaploid sheet...\n"
)


moesm6_raw <- as.data.table(
  read_excel(
    moesm6_file,
    sheet = "Hexaploid"
  )
)


cat(
  "MOESM6 rows:",
  nrow(moesm6_raw),
  "\n"
)


cat(
  "\nMOESM6 column names:\n"
)

print(
  names(moesm6_raw)
)


# ============================================================
# 12. REQUIRED MOESM6 COLUMNS
# ============================================================

required_moesm6_columns <- c(
  "Marker ID",
  "Sequence",
  "Chromossome",
  "Position",
  "Annotation",
  "variants_impact",
  "#GeneName",
  "GeneId",
  "BioType"
)


assert_columns(
  moesm6_raw,
  required_moesm6_columns,
  "MOESM6 Hexaploid sheet"
)


cat(
  "\nRequired MOESM6 columns: PASSED\n"
)


# ============================================================
# 13. BUILD CLEAN MOESM6 TABLE
# ============================================================

moesm6 <- moesm6_raw[
  ,
  .(
    MarkerID =
      clean_character(
        `Marker ID`
      ),
    
    MOESM6_Sequence =
      clean_character(
        Sequence
      ),
    
    MOESM6_Chromosome_original =
      clean_character(
        Chromossome
      ),
    
    MOESM6_Position_original =
      suppressWarnings(
        as.numeric(
          Position
        )
      ),
    
    MOESM6_Annotation =
      clean_character(
        Annotation
      ),
    
    MOESM6_variants_impact =
      clean_character(
        variants_impact
      ),
    
    MOESM6_GeneName =
      clean_character(
        `#GeneName`
      ),
    
    MOESM6_GeneId =
      clean_character(
        GeneId
      ),
    
    MOESM6_BioType =
      clean_character(
        BioType
      )
  )
]


moesm6 <- moesm6[
  !is.na(MarkerID)
]


rm(
  moesm6_raw
)

invisible(
  gc()
)


# ============================================================
# 14. MOESM6 DUPLICATE FULL-ID CHECK
# ============================================================

moesm6_duplicate_ids <- moesm6[
  ,
  .N,
  by = MarkerID
][
  N > 1
]


cat("\n========================================\n")
cat("MOESM6 FULL-ID DUPLICATE CHECK\n")
cat("========================================\n")

cat(
  "Valid MOESM6 MarkerID rows:",
  nrow(moesm6),
  "\n"
)

cat(
  "Unique MOESM6 MarkerIDs:",
  uniqueN(moesm6$MarkerID),
  "\n"
)

cat(
  "Duplicated full MarkerIDs:",
  nrow(moesm6_duplicate_ids),
  "\n"
)


duplicate_file <- file.path(
  output_dir,
  "STEP21_QC_MOESM6_DUPLICATE_FULL_MARKER_IDS.csv"
)


fwrite(
  moesm6_duplicate_ids,
  duplicate_file
)


if (nrow(moesm6_duplicate_ids) > 0) {
  
  stop(
    paste0(
      "Duplicated full MOESM6 MarkerIDs detected. ",
      "Review the duplicate QC file before continuing."
    )
  )
}


# ============================================================
# 15. NORMALIZE MOESM6 COORDINATE
#
# IMPORTANT:
#
# Preserve published value:
#   MOESM6_Position_original
#
# Separately retain project convention established during
# the earlier coordinate validation:
#
#   project 1-based bp =
#   MOESM6 original Position + 1
# ============================================================

moesm6[
  ,
  MOESM6_Chromosome_normalized :=
    normalize_chr(
      MOESM6_Chromosome_original
    )
]


moesm6[
  ,
  MOESM6_Position_project_1based :=
    fifelse(
      is.na(
        MOESM6_Position_original
      ),
      NA_real_,
      MOESM6_Position_original + 1
    )
]


# ============================================================
# 16. EXACT FULL MarkerID INTERSECTION
# ============================================================

exact_marker_ids <- intersect(
  step20$MarkerID,
  moesm6$MarkerID
)


n_exact_matches <- length(
  exact_marker_ids
)


cat("\n========================================\n")
cat("EXACT FULL MarkerID MATCH CHECK\n")
cat("========================================\n")

cat(
  "Model MarkerIDs:",
  uniqueN(step20$MarkerID),
  "\n"
)

cat(
  "MOESM6 MarkerIDs:",
  uniqueN(moesm6$MarkerID),
  "\n"
)

cat(
  "Exact full MarkerID matches:",
  n_exact_matches,
  "\n"
)

cat(
  "Expected from previous mapping: 5032\n"
)


if (n_exact_matches != 5032) {
  
  stop(
    paste0(
      "Expected 5,032 exact full MarkerID matches but obtained ",
      n_exact_matches,
      ". Stop and investigate before merging."
    )
  )
}


cat(
  "Exact MarkerID match check: PASSED\n"
)


# ============================================================
# 17. MERGE STEP 20 WITH MOESM6
#
# LEFT JOIN:
# all 17,694 model features must survive.
# ============================================================

final_master <- merge(
  step20,
  moesm6,
  by = "MarkerID",
  all.x = TRUE,
  sort = FALSE
)


cat("\n========================================\n")
cat("MERGE CHECK\n")
cat("========================================\n")

cat(
  "Merged rows:",
  nrow(final_master),
  "\n"
)

cat(
  "Unique merged MarkerIDs:",
  uniqueN(final_master$MarkerID),
  "\n"
)


if (nrow(final_master) != 17694) {
  
  stop(
    paste(
      "Merge changed row count. Expected 17,694 but found",
      nrow(final_master)
    )
  )
}


if (uniqueN(final_master$MarkerID) != 17694) {
  
  stop(
    "Merged MarkerIDs are not unique."
  )
}


# ============================================================
# 18. EXACT MOESM6 MATCH FLAG
# ============================================================

final_master[
  ,
  MOESM6_exact_full_MarkerID_match :=
    MarkerID %in%
    exact_marker_ids
]


cat(
  "Exact MOESM6 matches after merge:",
  sum(
    final_master$
      MOESM6_exact_full_MarkerID_match,
    na.rm = TRUE
  ),
  "\n"
)


if (
  sum(
    final_master$
    MOESM6_exact_full_MarkerID_match,
    na.rm = TRUE
  ) != 5032
) {
  
  stop(
    "Exact MOESM6 count changed after merge."
  )
}


# ============================================================
# 19. MOESM6 FUNCTIONAL ANNOTATION FLAG
# ============================================================

final_master[
  ,
  MOESM6_functional_annotation_available :=
    MOESM6_exact_full_MarkerID_match &
    has_information(
      MOESM6_Annotation,
      MOESM6_variants_impact,
      MOESM6_GeneName,
      MOESM6_GeneId,
      MOESM6_BioType
    )
]


final_master[
  ,
  MOESM6_gene_information_available :=
    MOESM6_exact_full_MarkerID_match &
    (
      !is.na(MOESM6_GeneName) |
        !is.na(MOESM6_GeneId)
    )
]


# ============================================================
# 20. FINAL MODEL-MAPPING GROUP
# ============================================================

final_master[
  ,
  Final_mapping_group :=
    fifelse(
      high_confidence_single_SNP,
      "HIGH_CONFIDENCE_PHYSICAL_SNP",
      fifelse(
        high_confidence_composite_tag_locus,
        "HIGH_CONFIDENCE_COMPOSITE_TAG_LOCUS",
        "GENOMIC_LOCATION_UNRESOLVED"
      )
    )
]


# ============================================================
# 21. MOESM6 MATCHES BY MAPPING GROUP
# ============================================================

exact_by_group <- final_master[
  ,
  .(
    Total_features =
      .N,
    
    Exact_MOESM6_matches =
      sum(
        MOESM6_exact_full_MarkerID_match,
        na.rm = TRUE
      ),
    
    MOESM6_functional_annotation =
      sum(
        MOESM6_functional_annotation_available,
        na.rm = TRUE
      )
  ),
  by = Final_mapping_group
]


cat("\n========================================\n")
cat("MOESM6 MATCHES BY MAPPING GROUP\n")
cat("========================================\n")

print(
  exact_by_group
)


# ============================================================
# 22. CRITICAL UNRESOLVED-MARKER QC
#
# Do NOT automatically assign these positions.
# ============================================================

unresolved_exact_moesm6 <- final_master[
  Final_mapping_group ==
    "GENOMIC_LOCATION_UNRESOLVED" &
    MOESM6_exact_full_MarkerID_match ==
    TRUE
]


unresolved_exact_with_position <- unresolved_exact_moesm6[
  !is.na(
    MOESM6_Chromosome_normalized
  ) &
    !is.na(
      MOESM6_Position_original
    )
]


cat("\n========================================\n")
cat("UNRESOLVED MARKER QC\n")
cat("========================================\n")

cat(
  "Unresolved features with exact MOESM6 MarkerID:",
  nrow(unresolved_exact_moesm6),
  "\n"
)

cat(
  paste0(
    "Unresolved features with exact MOESM6 MarkerID ",
    "+ chromosome + position: "
  ),
  nrow(unresolved_exact_with_position),
  "\n"
)


unresolved_exact_file <- file.path(
  output_dir,
  "STEP21_QC_UNRESOLVED_WITH_EXACT_MOESM6_MATCH.csv"
)


unresolved_position_file <- file.path(
  output_dir,
  "STEP21_QC_UNRESOLVED_WITH_EXACT_MOESM6_POSITION.csv"
)


fwrite(
  unresolved_exact_moesm6,
  unresolved_exact_file
)


fwrite(
  unresolved_exact_with_position,
  unresolved_position_file
)


# ============================================================
# 23. EXACT_MOESM6_ID SOURCE CHECK
# ============================================================

exact_source_rows <- final_master[
  Mapping_source ==
    "EXACT_MOESM6_ID"
]


cat("\n========================================\n")
cat("EXACT_MOESM6_ID SOURCE CHECK\n")
cat("========================================\n")

cat(
  "Mapping_source == EXACT_MOESM6_ID:",
  nrow(exact_source_rows),
  "\n"
)

cat(
  "Exact full MOESM6 matches among those rows:",
  sum(
    exact_source_rows$
      MOESM6_exact_full_MarkerID_match,
    na.rm = TRUE
  ),
  "\n"
)


if (nrow(exact_source_rows) != 5032) {
  
  stop(
    paste(
      "Expected 5,032 EXACT_MOESM6_ID source rows but found",
      nrow(exact_source_rows)
    )
  )
}


if (
  sum(
    exact_source_rows$
    MOESM6_exact_full_MarkerID_match,
    na.rm = TRUE
  ) != 5032
) {
  
  stop(
    paste0(
      "Some EXACT_MOESM6_ID mappings do not reproduce ",
      "the exact MOESM6 full-ID match."
    )
  )
}


cat(
  "EXACT_MOESM6_ID source check: PASSED\n"
)


# ============================================================
# 24. STEP 20 vs MOESM6 COORDINATE QC
#
# Compare only EXACT_MOESM6_ID source markers.
#
# Step 20 values remain authoritative frozen project fields.
# MOESM6 values remain separate published fields.
# ============================================================

coordinate_qc <- exact_source_rows[
  ,
  .(
    MarkerID,
    model_order,
    
    Mapping_source,
    
    Step20_Physical_chr =
      Physical_chr_clean,
    
    Step20_Physical_bp_1based =
      Physical_bp_1based_numeric,
    
    MOESM6_Chromosome_original,
    
    MOESM6_Chromosome_normalized,
    
    MOESM6_Position_original,
    
    MOESM6_Position_project_1based
  )
]


coordinate_qc[
  ,
  Chr_match :=
    !is.na(Step20_Physical_chr) &
    !is.na(MOESM6_Chromosome_normalized) &
    Step20_Physical_chr ==
    MOESM6_Chromosome_normalized
]


coordinate_qc[
  ,
  BP_match :=
    !is.na(Step20_Physical_bp_1based) &
    !is.na(MOESM6_Position_project_1based) &
    Step20_Physical_bp_1based ==
    MOESM6_Position_project_1based
]


coordinate_qc[
  ,
  Full_coordinate_match :=
    Chr_match &
    BP_match
]


coordinate_qc[
  ,
  Coordinate_QC_status :=
    fifelse(
      Chr_match & BP_match,
      "CHR_BP_CONSISTENT",
      fifelse(
        !Chr_match & BP_match,
        "CHR_MISMATCH",
        fifelse(
          Chr_match & !BP_match,
          "BP_MISMATCH",
          "CHR_AND_BP_MISMATCH"
        )
      )
    )
]


coordinate_status_counts <- coordinate_qc[
  ,
  .N,
  by = Coordinate_QC_status
][
  order(-N)
]


cat("\n========================================\n")
cat("MOESM6 COORDINATE CONSISTENCY\n")
cat("========================================\n")

print(
  coordinate_status_counts
)


coordinate_mismatches <- coordinate_qc[
  Full_coordinate_match ==
    FALSE
]


cat(
  "Coordinate mismatches:",
  nrow(coordinate_mismatches),
  "\n"
)


coordinate_qc_file <- file.path(
  output_dir,
  "STEP21_QC_MOESM6_COORDINATE_COMPARISON.csv"
)


coordinate_mismatch_file <- file.path(
  output_dir,
  "STEP21_QC_MOESM6_COORDINATE_MISMATCHES_ONLY.csv"
)


fwrite(
  coordinate_qc,
  coordinate_qc_file
)


fwrite(
  coordinate_mismatches,
  coordinate_mismatch_file
)


# ============================================================
# 25. FINAL GENOMIC INTERPRETATION FLAG
# ============================================================

final_master[
  ,
  Final_genomic_interpretation_ready :=
    high_confidence_single_SNP |
    high_confidence_composite_tag_locus
]


# ============================================================
# 26. FINAL ANNOTATION LEVEL
# ============================================================

final_master[
  ,
  Final_annotation_level :=
    fifelse(
      
      high_confidence_single_SNP &
        MOESM6_functional_annotation_available,
      
      "PHYSICAL_SNP_PLUS_MOESM6_FUNCTIONAL",
      
      fifelse(
        
        high_confidence_single_SNP,
        
        "PHYSICAL_SNP_PLUS_GENE_CONTEXT",
        
        fifelse(
          
          high_confidence_composite_tag_locus,
          
          "COMPOSITE_TAG_LOCUS_PLUS_GENE_CONTEXT",
          
          fifelse(
            
            MOESM6_exact_full_MarkerID_match,
            
            "MOESM6_EXACT_ID_REQUIRES_QC",
            
            "MODEL_FEATURE_GENOMICALLY_UNRESOLVED"
          )
        )
      )
    )
]


# ============================================================
# 27. RESTORE ORIGINAL MODEL ORDER
# ============================================================

setorder(
  final_master,
  model_order
)


# ============================================================
# 28. FINAL MASTER COUNT CHECK
# ============================================================

total_features <- nrow(
  final_master
)


total_exact_moesm6 <- sum(
  final_master$
    MOESM6_exact_full_MarkerID_match,
  na.rm = TRUE
)


total_moesm6_functional <- sum(
  final_master$
    MOESM6_functional_annotation_available,
  na.rm = TRUE
)


total_ready <- sum(
  final_master$
    Final_genomic_interpretation_ready,
  na.rm = TRUE
)


cat("\n========================================\n")
cat("FINAL MASTER COUNT CHECK\n")
cat("========================================\n")

cat(
  "Total model features:",
  total_features,
  "\n"
)

cat(
  "Unique MarkerIDs:",
  uniqueN(final_master$MarkerID),
  "\n"
)

cat(
  "High-confidence physical SNPs:",
  sum(
    final_master$
      high_confidence_single_SNP,
    na.rm = TRUE
  ),
  "\n"
)

cat(
  "High-confidence composite features:",
  sum(
    final_master$
      high_confidence_composite_tag_locus,
    na.rm = TRUE
  ),
  "\n"
)

cat(
  "Exact MOESM6 MarkerID matches:",
  total_exact_moesm6,
  "\n"
)

cat(
  "MOESM6 functional annotation available:",
  total_moesm6_functional,
  "\n"
)

cat(
  "Genomic interpretation-ready features:",
  total_ready,
  "\n"
)

cat(
  "Interpretation-ready percentage:",
  round(
    100 *
      total_ready /
      total_features,
    2
  ),
  "%\n"
)


if (total_features != 17694) {
  stop(
    "Final master does not contain 17,694 rows."
  )
}

if (uniqueN(final_master$MarkerID) != 17694) {
  stop(
    "Final master does not contain 17,694 unique MarkerIDs."
  )
}

if (
  sum(
    final_master$
    high_confidence_single_SNP,
    na.rm = TRUE
  ) != 6248
) {
  stop(
    "Final master physical-SNP count is not 6,248."
  )
}

if (
  sum(
    final_master$
    high_confidence_composite_tag_locus,
    na.rm = TRUE
  ) != 437
) {
  stop(
    "Final master composite-ready count is not 437."
  )
}

if (total_ready != 6685) {
  stop(
    "Final interpretation-ready count is not 6,685."
  )
}

if (total_exact_moesm6 != 5032) {
  stop(
    "Final exact MOESM6 match count is not 5,032."
  )
}


# ============================================================
# 29. CREATE INTERPRETATION-READY SUBSET
# ============================================================

interpretation_ready <- final_master[
  Final_genomic_interpretation_ready ==
    TRUE
]


if (nrow(interpretation_ready) != 6685) {
  stop(
    paste(
      "Expected 6,685 interpretation-ready rows but found",
      nrow(interpretation_ready)
    )
  )
}


# ============================================================
# 30. CREATE EXACT MOESM6 SUBSET
# ============================================================

moesm6_exact_subset <- final_master[
  MOESM6_exact_full_MarkerID_match ==
    TRUE
]


if (nrow(moesm6_exact_subset) != 5032) {
  stop(
    paste(
      "Expected 5,032 exact MOESM6 rows but found",
      nrow(moesm6_exact_subset)
    )
  )
}


# ============================================================
# 31. CREATE CLEAN 17,694-MARKER VIEW
#
# This is easier to inspect manually than the very wide
# complete Step 20 + MOESM6 ledger.
# ============================================================

desired_clean_columns <- c(
  
  # Model identity
  "model_order",
  "MarkerID",
  
  # Mapping
  "Physical_mapping_status",
  "Mapping_source",
  "Mapping_confidence",
  "Physical_chr",
  "Physical_bp_1based",
  
  # Mapping type
  "high_confidence_single_SNP",
  "high_confidence_composite_tag_locus",
  "Final_mapping_group",
  "Final_genomic_interpretation_ready",
  "Final_annotation_level",
  
  # Step 20 SNP gene annotation
  "SNP_gene_annotation_status",
  "SNP_overlapping_gene_count",
  "SNP_overlapping_gene_IDs",
  "SNP_overlapping_gene_names",
  "SNP_overlapping_gene_biotypes",
  "SNP_nearest_gene_count",
  "SNP_nearest_gene_IDs",
  "SNP_nearest_gene_names",
  "SNP_nearest_gene_biotypes",
  "SNP_nearest_gene_distance_bp",
  "SNP_primary_annotation_gene_IDs",
  "SNP_primary_annotation_gene_biotypes",
  
  # Composite information
  "Composite_annotated_component_count",
  "Composite_component_clone_IDs",
  "Composite_component_tag_loci",
  "Composite_component_annotation_statuses",
  "Composite_overlapping_gene_IDs",
  "Composite_overlapping_gene_names",
  "Composite_overlapping_gene_biotypes",
  "Composite_nearest_gene_IDs",
  "Composite_nearest_gene_names",
  "Composite_nearest_gene_biotypes",
  "Composite_primary_annotation_gene_IDs",
  
  # Overall gene annotation
  "Gene_annotation_unit",
  "Gene_annotation_available",
  
  # MOESM6
  "MOESM6_exact_full_MarkerID_match",
  "MOESM6_Sequence",
  "MOESM6_Chromosome_original",
  "MOESM6_Position_original",
  "MOESM6_Chromosome_normalized",
  "MOESM6_Position_project_1based",
  "MOESM6_Annotation",
  "MOESM6_variants_impact",
  "MOESM6_GeneName",
  "MOESM6_GeneId",
  "MOESM6_BioType",
  "MOESM6_functional_annotation_available",
  "MOESM6_gene_information_available"
)


clean_columns_present <- desired_clean_columns[
  desired_clean_columns %in%
    names(final_master)
]


missing_optional_clean_columns <- setdiff(
  desired_clean_columns,
  names(final_master)
)


cat("\n========================================\n")
cat("CLEAN VIEW COLUMN CHECK\n")
cat("========================================\n")

cat(
  "Clean-view columns available:",
  length(clean_columns_present),
  "\n"
)

cat(
  "Optional columns not present:",
  length(missing_optional_clean_columns),
  "\n"
)

if (length(missing_optional_clean_columns) > 0) {
  
  print(
    missing_optional_clean_columns
  )
}


clean_master <- final_master[
  ,
  ..clean_columns_present
]


# ============================================================
# 32. CREATE CLEAN 6,685 READY VIEW
# ============================================================

clean_ready <- clean_master[
  Final_genomic_interpretation_ready ==
    TRUE
]


if (nrow(clean_ready) != 6685) {
  stop(
    "Clean interpretation-ready table does not contain 6,685 rows."
  )
}


# ============================================================
# 33. FINAL SUMMARY TABLE
# ============================================================

summary_counts <- data.table(
  
  Metric = c(
    "Total_model_features",
    "High_confidence_physical_SNP_features",
    "High_confidence_composite_tag_features",
    "Genomic_interpretation_ready_features",
    "Exact_full_MarkerID_matches_in_MOESM6",
    "MOESM6_functional_annotation_available",
    "Unresolved_exact_MOESM6_matches",
    "Unresolved_exact_MOESM6_with_position",
    "EXACT_MOESM6_ID_coordinate_mismatches"
  ),
  
  Count = c(
    
    nrow(final_master),
    
    sum(
      final_master$
        high_confidence_single_SNP,
      na.rm = TRUE
    ),
    
    sum(
      final_master$
        high_confidence_composite_tag_locus,
      na.rm = TRUE
    ),
    
    sum(
      final_master$
        Final_genomic_interpretation_ready,
      na.rm = TRUE
    ),
    
    sum(
      final_master$
        MOESM6_exact_full_MarkerID_match,
      na.rm = TRUE
    ),
    
    sum(
      final_master$
        MOESM6_functional_annotation_available,
      na.rm = TRUE
    ),
    
    nrow(
      unresolved_exact_moesm6
    ),
    
    nrow(
      unresolved_exact_with_position
    ),
    
    nrow(
      coordinate_mismatches
    )
  )
)


cat("\n========================================\n")
cat("STEP 21 SUMMARY TABLE\n")
cat("========================================\n")

print(
  summary_counts
)


# ============================================================
# 34. OUTPUT PATHS
# ============================================================

final_master_file <- file.path(
  output_dir,
  "STEP21_FINAL_17694_MARKER_ANNOTATION_MASTER.csv"
)


clean_master_file <- file.path(
  output_dir,
  "STEP21_CLEAN_17694_MARKER_ANNOTATION_VIEW.csv"
)


interpretation_ready_file <- file.path(
  output_dir,
  "STEP21_INTERPRETATION_READY_6685_FEATURES.csv"
)


clean_ready_file <- file.path(
  output_dir,
  "STEP21_CLEAN_INTERPRETATION_READY_6685_FEATURES.csv"
)


moesm6_exact_file <- file.path(
  output_dir,
  "STEP21_EXACT_MOESM6_MATCH_5032_FEATURES.csv"
)


mapping_source_file <- file.path(
  output_dir,
  "STEP21_MAPPING_SOURCE_COUNTS.csv"
)


moesm6_group_file <- file.path(
  output_dir,
  "STEP21_MOESM6_MATCHES_BY_MAPPING_GROUP.csv"
)


summary_file <- file.path(
  output_dir,
  "STEP21_FINAL_SUMMARY_COUNTS.csv"
)


# ============================================================
# 35. SAVE OUTPUTS
# ============================================================

fwrite(
  final_master,
  final_master_file
)


fwrite(
  clean_master,
  clean_master_file
)


fwrite(
  interpretation_ready,
  interpretation_ready_file
)


fwrite(
  clean_ready,
  clean_ready_file
)


fwrite(
  moesm6_exact_subset,
  moesm6_exact_file
)


fwrite(
  mapping_source_counts,
  mapping_source_file
)


fwrite(
  exact_by_group,
  moesm6_group_file
)


fwrite(
  summary_counts,
  summary_file
)


# ============================================================
# 36. OUTPUT FILE AUDIT
# ============================================================

output_files <- c(
  
  final_master_file,
  clean_master_file,
  
  interpretation_ready_file,
  clean_ready_file,
  
  moesm6_exact_file,
  
  mapping_source_file,
  moesm6_group_file,
  summary_file,
  
  unresolved_exact_file,
  unresolved_position_file,
  
  coordinate_qc_file,
  coordinate_mismatch_file,
  
  duplicate_file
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


cat("\n========================================\n")
cat("STEP 21 OUTPUT FILE AUDIT\n")
cat("========================================\n")

print(
  file_audit
)


if (any(!file_audit$Exists)) {
  
  stop(
    "One or more Step 21 files were not saved."
  )
}


# ============================================================
# 37. FINAL SCIENTIFIC QC
#
# These are intentionally checked AFTER the tables are saved
# so that, if a discrepancy exists, we have the exact rows
# available for inspection.
# ============================================================

cat("\n========================================\n")
cat("FINAL SCIENTIFIC QC\n")
cat("========================================\n")


cat(
  paste0(
    "Unresolved features with exact MOESM6 ",
    "MarkerID + valid position: "
  ),
  nrow(
    unresolved_exact_with_position
  ),
  "\n"
)


cat(
  "EXACT_MOESM6_ID coordinate mismatches:",
  nrow(
    coordinate_mismatches
  ),
  "\n"
)


if (nrow(unresolved_exact_with_position) > 0) {
  
  stop(
    paste0(
      "\nSTEP 21 outputs were saved, but ",
      nrow(unresolved_exact_with_position),
      " unresolved feature(s) unexpectedly have an exact ",
      "MOESM6 MarkerID with a valid published coordinate.\n\n",
      "Review:\n",
      unresolved_position_file,
      "\n\nDo NOT automatically copy those coordinates."
    )
  )
}


if (nrow(coordinate_mismatches) > 0) {
  
  stop(
    paste0(
      "\nSTEP 21 outputs were saved, but ",
      nrow(coordinate_mismatches),
      " coordinate mismatch(es) were detected among ",
      "EXACT_MOESM6_ID mappings.\n\n",
      "Review:\n",
      coordinate_mismatch_file,
      "\n\nDo NOT overwrite either coordinate source."
    )
  )
}


# ============================================================
# 38. FINAL SUCCESS REPORT
# ============================================================

cat("\n========================================\n")
cat("STEP 21 FINAL RESULT\n")
cat("========================================\n")


cat(
  "Final master rows:",
  nrow(final_master),
  "\n"
)


cat(
  "Unique model MarkerIDs:",
  uniqueN(final_master$MarkerID),
  "\n"
)


cat(
  "High-confidence physical SNP features:",
  sum(
    final_master$
      high_confidence_single_SNP,
    na.rm = TRUE
  ),
  "\n"
)


cat(
  "High-confidence composite features:",
  sum(
    final_master$
      high_confidence_composite_tag_locus,
    na.rm = TRUE
  ),
  "\n"
)


cat(
  "Exact MOESM6 full-ID matches:",
  nrow(moesm6_exact_subset),
  "\n"
)


cat(
  "Genomic interpretation-ready features:",
  nrow(interpretation_ready),
  "\n"
)


cat(
  "\nFINAL COMPLETE MASTER:\n",
  final_master_file,
  "\n"
)


cat(
  "\nCLEAN MASTER FOR MANUAL INSPECTION:\n",
  clean_master_file,
  "\n"
)


cat(
  "\nINTERPRETATION-READY SUBSET:\n",
  interpretation_ready_file,
  "\n"
)


cat(
  "\nCLEAN INTERPRETATION-READY SUBSET:\n",
  clean_ready_file,
  "\n"
)


cat("\n========================================\n")
cat("STEP 21 FINISHED SUCCESSFULLY\n")
cat("========================================\n")
