#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
for file in figure{1..4}.tex; do
    pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$work" "$file" > "$work/build.log" || { tail -30 "$work/build.log"; exit 1; }
    cp "$work/${file%.tex}.pdf" .
done
