# Columbia University – Applied Generative AI  
## Assignment 4: Advanced Image Generation  

**Student:** Miguel Ángel Morales Muñoz  
**UNI:** mam2670  
**Course:** Applied Generative AI (Fall 2025)  
**Instructor:** Prof. Gurgen Hayrapetyan  
**Date:** November 2025  

---

## Overview

This repository contains all materials for **Assignment 4 – Advanced Image Generation**, covering:
1. **Practice: Model Deployment** – Implementation of Diffusion and Energy-Based Models using the CIFAR-10 dataset.
2. **Theory: Building Blocks of a Diffusion Model** – Mathematical and conceptual questions.
3. **Theory: Building Blocks of an Energy Model** – Gradient computation, graph manipulation, and backpropagation analysis.

The goal is to demonstrate understanding of modern generative modeling techniques and their computational mechanisms in PyTorch.

---

## Repository Structure

SPS_Assignment4/
│
├── app/ # FastAPI app for training & inference
│ ├── main.py
│ └── pycache/
│
├── helper_lib/ # Support modules
│ ├── model.py # SimpleDiffusionUNet and model selector
│ ├── trainer.py # Training utilities
│ ├── creator.py # Sampling and generation logic
│ └── utils.py # Normalization, plotting, etc.
│
├── data/ # (Excluded from GitHub) CIFAR-10 dataset folder
│ └── *Download separately (see below)
│
├── outputs/ # Generated images (diffusion_samples.png, etc.)
│
├── checkpoints/ # Model checkpoints
│
├── theory_diffusion.md # Part 2 – Diffusion Theory answers
├── Theory Section 2 Assignment 4.pdf
│
├── Theory section part 3 assignment 4.md # Part 3 – Energy Model Theory answers
├── Theory section part 3 assignment 4.pdf
│
├── README.md # You are here
├── pyproject.toml # Dependencies and project metadata
├── uv.lock # Environment lock file
└── Dockerfile # (Optional) container setup


---

##  Setup Instructions

###  Clone the repository

```bash
git clone https://github.com/miguelmorm/SPS_Assignment4.git
cd SPS_Assignment4

2)Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate    # (Mac/Linux)
# OR
.venv\Scripts\activate       # (Windows)
3)Install dependencies
uv sync
  or, if using pip:
pip install torch torchvision fastapi uvicorn matplotlib datasets pydantic

 Dataset Setup
This project uses CIFAR-10.
Due to GitHub’s file size limits, the dataset is excluded from this repository.

To run locally:
Download the CIFAR-10 dataset from the official link:
 https://www.cs.toronto.edu/~kriz/cifar.html
Place the extracted folder inside:
data/

 Running the Application
Step 1. Start the FastAPI server
uv run uvicorn app.main:app --reload
Step 2. Train a model (Diffusion)
In another terminal tab, run:
curl -X POST http://127.0.0.1:8000/train \
     -H "Content-Type: application/json" \
     -d '{"model_type":"diffusion","epochs":1,"batch_size":128}'
Step 3. Generate images
curl -X POST http://127.0.0.1:8000/generate \
     -H "Content-Type: application/json" \
     -d '{"model_type":"diffusion","num_samples":16}'
The output image grid is saved to:
outputs/diffusion_samples.png

Theory Sections
Part//	File//	Description

2//	Theory Section 2 Assignment 4.pdf//	Diffusion Model theory (sinusoidal embeddings, UNet behavior, etc.)

3//	Theory section part 3 assignment 4.pdf//	Energy-Based Model theory (gradients, graphs, accumulation)

All theory answers are also available in Markdown format for easy reading:
theory_diffusion.md
Theory section part 3 assignment 4.md

 Key Learning Outcomes
Understanding sinusoidal time embeddings and their analogy to transformer positional encodings.
Implementing UNet-style architectures for denoising diffusion models.
Applying energy-based modeling principles and gradient computation in PyTorch.
Managing computational graphs, detached tensors, and gradient accumulation.
Deploying deep learning models with FastAPI.

 Author
Miguel Ángel Morales Muñoz
Master of Science in Applied Analytics
Columbia University, School of Professional Studies
mam2670@columbia.edu

Notes:
All code and markdown answers are self-contained within this repository.
The dataset file (cifar-10-python.tar.gz) was intentionally excluded per GitHub size policy.
The PDFs and markdowns provide clear step-by-step derivations for each theoretical question.
