# ST5230 Assignment 1

This repository contains the code for **ST5230 Assignment 1**, which includes three experimental parts:

- **Part I:** Language model training and comparison  
- **Part II:** Embedding variants and ablation study  
- **Part III:** Downstream task with learned representations  

The codes were originally run on a single RTX 4060 laptop GPU.

---

# Environment Setup

Create and activate a conda environment:

```bash
conda create -n st5230 python=3.10
conda activate st5230
````

Install the required packages:

```bash
pip install -r requirements.txt
```

---

# Running the Experiments

Run the following scripts sequentially to reproduce the experiments:

```bash
python ass_part1.py
python ass_part2.py
python ass_part3.py
```
---

# Outputs

The scripts will automatically generate and save outputs in the following directories:

* **models/** – trained model checkpoints
* **outputs/** – experimental results

---

# Dataset

The experiments use the **WikiText-2 dataset**.

Dataset link:
[https://huggingface.co/datasets/Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)

The dataset will be automatically downloaded via the HuggingFace `datasets` library when the scripts are executed.
