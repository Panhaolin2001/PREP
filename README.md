# Run

This repository contains the implementation of ClusterFix PQ and instructions to run downstream tasks.

## Directory Structure

- `run_clusterfix_PQ/` : Main experimental code
- `run_clusterfix_PQ/tasks/` : Downstream tasks; each subfolder corresponds to a specific task
- `run_clusterfix_PQ/tasks/OzPre/` : Example task folder

---

## Quick Start

1. Go to the main directory:
```bash
cd run_clusterfix_PQ
```

2. Run the three main steps:
```bash
python step1_extract_corpus_log_relative.py
python step2_build_vocabulary.py
python step3_train_embeddings_Transformer.py
```

3. Run a downstream task:
```bash
cd run_clusterfix_PQ/tasks/<task_name>
python our_Transformer_PQ.py
```

Note: our_Transformer_PQ.py runs our method. Other scripts, like Autophase.py, correspond to alternative methods.