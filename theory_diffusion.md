# Columbia University – Applied Generative AI  
## Assignment 4: Advanced Image Generation  
### Part 2 – Theory: Building Blocks of a Diffusion Model  
**Student:** Miguel Ángel Morales Muñoz  
**UNI:** mam2670  
**Date:** November 2025  

---

## Question 1  
**Given a timestep t, describe how the sinusoidal embedding is computed. Write the mathematical formula for the i-th dimension of the embedding.**

The sinusoidal embedding encodes the timestep t into a continuous vector using periodic functions with different frequencies:

\[
\text{PE}(t)_{2i}   = \sin\!\left( \frac{t}{10000^{2i/d}} \right), \qquad
\text{PE}(t)_{2i+1} = \cos\!\left( \frac{t}{10000^{2i/d}} \right)
\]

where  
- \(t\) = timestep,  
- \(d\) = embedding dimension,  
- \(i\) = dimension index (0 ≤ i < d/2).

This allows the network to represent timesteps smoothly across continuous ranges.

---

## Question 2  
**If the embedding dimension is 8, write out the values of the sinusoidal embedding vector for t = 1. Assume max period = 10000.**

| i | \(10000^{2i/d}\) | sin(t/ · ) | cos(t/ · ) |
|:-:|:----------------:|:-------------:|:-------------:|
| 0 | 1 | sin(1)=0.84147 | cos(1)=0.54030 |
| 1 | 10 | sin(0.1)=0.09983 | cos(0.1)=0.99500 |
| 2 | 100 | sin(0.01)=0.009999 | cos(0.01)=0.99995 |
| 3 | 1000 | sin(0.001)=0.001000 | cos(0.001)=0.9999995 |

Hence,  

\[
\text{PE}(1) =
[\,0.84147,\;0.54030,\;0.09983,\;0.99500,\;0.009999,\;0.99995,\;0.001000,\;0.9999995\,]
\]

---

## Question 3  
**How does positional encoding in transformers relate to sinusoidal time embeddings in diffusion models? What is the key difference in how they are used?**

| Aspect | Transformers | Diffusion Models |
|:--|:--|:--|
| Purpose | Encode *token position* in a sequence | Encode *diffusion timestep t* to indicate noise level |
| Input Type | Discrete token indices | Continuous or discrete noise steps |
| Application | Added to token embeddings at each layer | Passed through MLPs and used to condition UNet blocks |
| Meaning | Order of tokens in text | Progress of denoising process |

Both use sinusoidal functions for smooth periodic representations, but diffusion embeddings represent *time noise levels* instead of *positional order*.

---

## Question 4  
**If the input image is 64 × 64, and you apply 3 down-sampling blocks with stride-2 convolutions, what is the spatial resolution at the bottleneck?**

Each stride-2 convolution halves the spatial dimensions:

\[
64 \;\to\; 32 \;\to\; 16 \;\to\; 8
\]

The spatial resolution at the bottleneck is **8 × 8**.

---

## Question 5  
**If the model receives an image xₜ and timestep t, what does the UNet output, and how is that used to compute the loss?**

The UNet receives:
- \(x_t\): the noisy image at timestep t,  
- \(t\): the time embedding vector.

It outputs a **prediction of the added noise**, denoted \(\hat{\epsilon}_\theta(x_t,t)\).

The loss is the mean-squared error between the true noise \(\epsilon\) and the prediction:

\[
\mathcal{L} = \mathbb{E}_{x_0,t,\epsilon}\left[\,
\|\,\epsilon - \hat{\epsilon}_\theta(x_t,t)\,\|^2
\,\right]
\]

This encourages the model to accurately estimate and remove noise during the denoising process.

---

### Summary

| Q | Topic | Key Insight |
|:-:|:--|:--|
| 1 | Sinusoidal embedding formula | Alternating sin/cos frequencies for each dimension |
| 2 | Example (t = 1, d = 8) | Explicit vector values computed |
| 3 | Relation to Transformers | Same math, different purpose (position vs noise step) |
| 4 | Downsampling | 64 → 8 after 3 stride-2 conv blocks |
| 5 | UNet Output & Loss | Predicts noise; trained with MSE loss |

---

*End of Part 2 – Theory Section.*
