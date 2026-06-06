# LLM coding pipeline for open-ended demand responses

This repository contains the prompt and code used to classify open-ended responses for the paper:

**Taking it Easy: Choosing Practice of Suboptimal Difficulty**  
Samantha Horn, Angela L. Duckworth, Zhaoying Victoria Liu, and George Loewenstein

The coding is used in Study 6, where participants were asked what they thought the study was investigating. The pipeline sends each response independently to the OpenAI API using the fixed prompt in `prompt.txt`. The model classifies each response into a descriptive category and separately identifies whether the response explicitly mentions the influence of information about prior participants.

The repository includes:

- `code_llm.py`: Python script for running the LLM coding pipeline.
- `prompt.txt`: Fixed prompt used for classification.
- `requirements.txt`: Python package requirements.

Raw participant data and API keys are not included.