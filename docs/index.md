<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap');

body,
.wrapper,
h1, h2, h3, h4, h5, h6,
p, li, a, td, th, blockquote {
  font-family: 'Avenir Next', 'Avenir', 'Nunito Sans', sans-serif !important;
}

/* Hide the heading anchor-link octicons (they render as tofu/"?" boxes
   because the forced font has no glyph for them). */
h1 .anchor, h2 .anchor, h3 .anchor,
h4 .anchor, h5 .anchor, h6 .anchor,
.octicon, .octicon-link {
  display: none !important;
}
</style>

## Dataset
The full dataset can be downloaded from here: [http://clevrer.csail.mit.edu](http://clevrer.csail.mit.edu).  

## 3D VAE

#### Pipeline
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-pipeline.svg" alt="3D VAE pipeline">
</p>


#### Attention
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-attention.svg" alt="Self-attention">
</p>


#### Receptive Field
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-receptive-field.svg" alt="Receptive field">
</p>


#### Sampling
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-sampling.svg" alt="Sampling z">
</p>


#### Reconstruction
A validation video that was not seen by the 3D VAE during training is reconstructed below. Every 4 frames are encoded into one 32×1×40×60 latent and decoded back. All panels are shown at 160×240 which is the the resolution the 3D VAE works at.

<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-reconstruction.webp" width="768" alt="Original validation video and its reconstructions after 20 epochs and before training">
</p>


## Latent Diffusion Transformer for (Future) Video Generation

#### Latent Patches
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/dit-patches.svg" alt="Latent patches and position embeddings">
</p>


#### Training
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/dit-training.svg" alt="One training step of the latent diffusion transformer">
</p>


#### Generation
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/dit-generation.svg" alt="Generating 16 future frames with the latent diffusion transformer">
</p>


## Q&A Head