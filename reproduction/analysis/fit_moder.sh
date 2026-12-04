#!/usr/bin/env bash
# The executable is MODER at commit c485231e5b468ae509306e1aaeebaa0f3004572d.
set -eu
moder_bin=$(realpath "$1")
data=$(cd "$(dirname "$0")/../data/binding/target_labels" && pwd)
for pair in HOXC10_ERG HOXC11_ERG PROP1_GATA4; do
  cd "$data/$pair"
  case "$pair" in
    HOXC10_ERG) seeds=TCATAA,AGGAAG ;;
    HOXC11_ERG) seeds=CGTAAA,AGGAAG ;;
    PROP1_GATA4) seeds=TAATTA,AGATAA ;;
  esac
  "$moder_bin" --cob 0-1 --dmin=-3 --dmax 10 --meme-init --max-iter 50 --number-of-threads 2 --output --outputdir fitted --quiet selected.txt "$seeds" > fit.log
done
