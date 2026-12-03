blastn \
  -query "yourpath/reference/STEP10_NEW_SEQUENCE_MARKERS_FOR_BLAST.fa" \
  -db "yourpath/reference/IWGSC_v1" \
  -out "yourpath/reference/STEP11_2085_markers_BLAST_results.txt" \
  -outfmt "7 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen qcovhsp sstrand btop" \
  -max_target_seqs 100000
