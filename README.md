# OpenAlex Data Collection Pipeline

This repository provides a lightweight pipeline for collecting and preprocessing scientific document data from the OpenAlex API.

## Overview

The script supports:

- Retrieving works from the OpenAlex API
- Reconstructing abstracts from `abstract_inverted_index`
- Extracting field (L1) and subfield (L2) labels
- Exporting the processed data into CSV format

## Data Source

The data is obtained from the OpenAlex API:  
https://api.openalex.org/

## Usage

```bash
python fetch_openalex_works.py \
    --email your_email@example.com \
    --target_size 1000 \
    --from_year 2018 \
    --output openalex_works.csv
```
## Model Training (ECCG v6.2 with Soft Warmup)

`eccg_v6_2_soft_warmup.py` implements the SciBERT + BiGRU + Label-Query Transformer Decoder + ECCG model with:
- Linear ramp-up soft warmup for ECCG
- Stability regularization (cluster balance, prototype orthogonality, routing entropy)
- Label-aware evidence modulation
- Global / per-label threshold search and optional L1→L2 hierarchy constraints

```bash
python eccg_v6_2_soft_warmup.py
```

## Notes

- OpenAlex metadata is continuously updated, and datasets constructed at different time points may exhibit slight differences.
