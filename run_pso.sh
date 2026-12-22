#!/bin/bash

# Box size, cosmology, processed volume fraction, the scale-factor list and
# the snapshot-to-redshift mapping are all read from the SAGE output header,
# so there is nothing here to keep in sync with the simulation. Switching
# simulation is just CONFIG_PATH.

CONFIG_PATH="../SAGE26/input/millennium.par"
BASE_PATH="../SAGE26/sage"
OUTPUT_PATH="./millennium_pso"
PARTICLES=14
ITERATIONS=20
TEST="chi2"
CONSTRAINTS="SMF_z0(8.5-11.8)*3,SMF_Red_z0(9-11.8)*2,SMF_Blue_z0(8.5-11.2)*2,CSFRDH*2,BHBM,HIMF"
CSVOUTPUT="./millennium_pso/pso.csv"
SPACEFILE="./space_fixinggas.txt"

python3 ./main.py \
  -c "$CONFIG_PATH" \
  -b "$BASE_PATH" \
  -o "$OUTPUT_PATH" \
  -s "$PARTICLES" \
  -m "$ITERATIONS" \
  -t "$TEST" \
  -x "$CONSTRAINTS" \
  -csv "$CSVOUTPUT" \
  -S "$SPACEFILE"
