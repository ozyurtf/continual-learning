## Dataset
The full dataset can be downloaded from here: [http://clevrer.csail.mit.edu](http://clevrer.csail.mit.edu).  

## 3D VAE

#### Pipeline
<p align="center">
  <img src="figures/vae3d-pipeline.svg" alt="3D VAE pipeline">
</p>


#### Attention
<p align="center">
  <img src="figures/vae3d-attention.svg" alt="Self-attention">
</p>


#### Receptive Field
<p align="center">
  <img src="figures/vae3d-receptive-field.svg" alt="Receptive field">
</p>


#### Sampling
<p align="center">
  <img src="figures/vae3d-sampling.svg" alt="Sampling z">
</p>


#### Reconstruction
A validation video that was not seen by the 3D VAE during training is reconstructed below. Every 4 frames are encoded into one 32×1×40×60 latent and decoded back. All panels are shown at 160×240 which is the the resolution the 3D VAE works at.

<p align="center">
  <img src="figures/vae3d-reconstruction.webp" width="768" alt="Original validation video and its reconstructions after 20 epochs and before training">
</p>


## Latent Diffusion Transformer for (Future) Video Generation

#### Latent Patches
<p align="center">
  <img src="figures/dit-patches.svg" alt="Latent patches and position embeddings">
</p>


#### Training
<p align="center">
  <img src="figures/dit-training.svg" alt="One training step of the latent diffusion transformer">
</p>


#### Generation
<p align="center">
  <img src="figures/dit-generation.svg" alt="Generating 16 future frames with the latent diffusion transformer">
</p>


## Q&A Head