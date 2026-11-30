# BanglaASD-XMF — Kaggle notebooks

Explainable multimodal (face, voice, cry, questionnaire, gaze) early autism screening pipeline.

These notebooks were developed on [Kaggle](https://www.kaggle.com/tahidulkabir) and exported here with outputs cleared.

## Notebooks

| # | Notebook | Last updated |
|---|---|---|
| 01 | [ASD-XMF NB00 Data Audit Manifest](kaggle-notebooks/01-asd-xmf-nb00-data-audit-manifest.ipynb) | 2026-10-19 |
| 02 | [ASD-XMF NB01 Face Pipeline](kaggle-notebooks/02-asd-xmf-nb01-face-pipeline.ipynb) | 2026-10-19 |
| 03 | [ASD-XMF NB02P Audio Features Public](kaggle-notebooks/03-asd-xmf-nb02p-audio-features-public.ipynb) | 2026-10-19 |
| 04 | [ASD-XMF NB07P Audio Baselines Public](kaggle-notebooks/04-asd-xmf-nb07p-audio-baselines-public.ipynb) | 2026-10-19 |
| 05 | [ASD-XMF NB02 Audio Pipeline](kaggle-notebooks/05-asd-xmf-nb02-audio-pipeline.ipynb) | 2026-10-19 |
| 06 | [ASD-XMF NB05 Frame Embeddings](kaggle-notebooks/06-asd-xmf-nb05-frame-embeddings.ipynb) | 2026-10-19 |
| 07 | [ASD-XMF NB04 Frame Baselines A CNN](kaggle-notebooks/07-asd-xmf-nb04-frame-baselines-a-cnn.ipynb) | 2026-10-19 |
| 08 | [ASD-XMF NB04 Frame Baselines B CNN](kaggle-notebooks/08-asd-xmf-nb04-frame-baselines-b-cnn.ipynb) | 2026-10-19 |
| 09 | [ASD-XMF NB04 Frame Baselines C VIT](kaggle-notebooks/09-asd-xmf-nb04-frame-baselines-c-vit.ipynb) | 2026-10-19 |
| 10 | [ASD-XMF NB04 Frame Baselines D YOLO](kaggle-notebooks/10-asd-xmf-nb04-frame-baselines-d-yolo.ipynb) | 2026-10-19 |
| 11 | [ASD-XMF NB06 Video Baselines](kaggle-notebooks/11-asd-xmf-nb06-video-baselines.ipynb) | 2026-10-19 |
| 12 | [ASD-XMF NB07 Audio Baselines](kaggle-notebooks/12-asd-xmf-nb07-audio-baselines.ipynb) | 2026-10-19 |
| 13 | [ASD-XMF NB08 Fusion](kaggle-notebooks/13-asd-xmf-nb08-fusion.ipynb) | 2026-10-19 |
| 14 | [ASD-XMF NB09 Ablations Shortcuts](kaggle-notebooks/14-asd-xmf-nb09-ablations-shortcuts.ipynb) | 2026-10-19 |
| 15 | [ASD-XMF NB10 XAI](kaggle-notebooks/15-asd-xmf-nb10-xai.ipynb) | 2026-10-19 |
| 16 | [ASD-XMF NB11 Stats Figures](kaggle-notebooks/16-asd-xmf-nb11-stats-figures.ipynb) | 2026-10-19 |
| 17 | [ASD-XMF NB12 Export App](kaggle-notebooks/17-asd-xmf-nb12-export-app.ipynb) | 2026-10-19 |
| 18 | [ASD-XMF Queue Orchestrator](kaggle-notebooks/18-asd-xmf-queue-orchestrator.ipynb) | 2026-10-19 |
| 19 | [ASD-XMF NB13 Gaze Eyetracking](kaggle-notebooks/19-asd-xmf-nb13-gaze-eyetracking.ipynb) | 2026-10-19 |
| 20 | [ASD-XMF NB03 Face Backbone Pretrain](kaggle-notebooks/20-asd-xmf-nb03-face-backbone-pretrain.ipynb) | 2026-10-19 |
| 21 | [ASD-XMF R1 Photo Data Gaze](kaggle-notebooks/21-asd-xmf-r1-photo-data-gaze.ipynb) | 2026-11-02 |
| 22 | [ASD-XMF R2 Photo Seeds](kaggle-notebooks/22-asd-xmf-r2-photo-seeds.ipynb) | 2026-11-02 |
| 23 | [ASD-XMF R3 Audio Text Video Seeds](kaggle-notebooks/23-asd-xmf-r3-audio-text-video-seeds.ipynb) | 2026-11-02 |
| 24 | [ASD-XMF R3b Audio Seeds](kaggle-notebooks/24-asd-xmf-r3b-audio-seeds.ipynb) | 2026-11-03 |
| 25 | [ASD-XMF R4 Robustness Summary](kaggle-notebooks/25-asd-xmf-r4-robustness-summary.ipynb) | 2026-11-03 |

## Data

The notebooks read their inputs from `/kaggle/input/`. Datasets used:

- ASD-XMF Lib — *private dataset, not included*
- ASD-XMF Queue Bundle — *private dataset, not included*
- ASD-XMF ReCANVo Vocalisations — *private dataset, not included*
- [Autism screening data for toddlers ](https://www.kaggle.com/datasets/fabdelja/autism-screening-for-toddlers)
- CK+ Dataset — *private dataset, not included*
- [Eye Tracking Autism](https://www.kaggle.com/datasets/imtkaggleteam/eye-tracking-autism)
- FER-2013 — *private dataset, not included*
- [Infant cry Dataset](https://www.kaggle.com/datasets/sanmithasadhish/infant-cry-dataset)
- Infant cry audio corpus — *private dataset, not included*
- MMASD Final Dataset — *private dataset, not included*
- RAF-DB DATASET — *private dataset, not included*
- [TASD-Dataset: Text-based Early ASD Detection](https://www.kaggle.com/datasets/sharafatahmed/tasd-dataset-text-based-early-asd-detection)

Private datasets are not redistributed. To run those notebooks, attach your own copy of the data at the same `/kaggle/input/` path.

## Running

Open a notebook on Kaggle (or locally with Jupyter), attach the datasets listed above, and run all cells.

## Author

Mohammad Tahidul Kabir Tasin · [GitHub](https://github.com/MohammadTahidulkabir) · [Kaggle](https://www.kaggle.com/tahidulkabir)
