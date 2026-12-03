---
title: Indic Climate Stance
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Stance on global warming in Hindi and Bengali comments
---

# Detecting Stance on Global Warming in Hindi & Bengali

Model API for our course project (Bennett University): classifies a comment as **Favour / Against / None**
towards the claim "Climate change and global warming is a serious concern".

- Model: MuRIL fine-tuned with translate-train and extra comment data (`muril_robust2`).
- `POST /api/predict` `{"text": "..."}` → label, probabilities, cleaning steps, word importance
- `POST /api/batch` CSV upload (ID, text) → CSV (ID, Predicted Label)
- `GET /api/info` → models, results, dataset statistics

The website (prediction + labelling pages) is hosted on Vercel and calls this API.
Code: https://github.com/varun-sharma-2006/Indic-Climate-Changes-
