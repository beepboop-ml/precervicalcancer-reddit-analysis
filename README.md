# Topic Modelling, Topic labelling and Sentiment Analysis of r/precervicalcancer

This repository contains the code used for topic modelling, topic labelling, manual validation,
sentiment analysis, and engagement analysis of Reddit posts and comments from
the r/precervicalcancer community.

## Overview

The analysis pipeline consists of:
1. Reddit data extraction
2. Text preprocessing and deduplication
3. BERTopic clustering
4. LLM-topic labelling
5. Manual topic validation and reassignment
6. LLM-assisted outlier reassignment
7. Sentiment analysis using VADER
8. Post–comment sentiment comparison
9. Topic-level engagement analysis

## Repository Structure

- `scripts/` — analysis scripts (numbered in execution order)
- `config/` — model and vectoriser configurations
- `data/` — data descriptions (no raw Reddit data included)

## Requirements

```bash
pip install -r requirements.txt

## Reproducibility

All analyses were conducted using fixed random seeds where applicable.
Model configurations and preprocessing steps are fully specified in the repository.
Due to Reddit’s terms of service and ethical considerations, raw data are not included;
however, scripts are provided to reproduce the entire pipeline from publicly available data.

## Ethical Considerations

This study uses publicly available Reddit posts and comments.
No attempts were made to identify or contact users.
Usernames were not retained, and all analyses were conducted at an aggregate level.
The study complies with Reddit’s content policy and ethical guidelines
for research using online communities.

## Citation

If you use this code, please cite:

> Michael Y. Luo, 2025. Application and validation of AI-driven methods to explore patient experiences of pre-cervical cancer.
> GitHub repository: https://github.com/beepboop-ml/precervicalcancer-reddit-analysis

