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

#### ResBlock
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-resblock.svg" alt="ResBlock">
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

#### Losses
<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae3d-losses.svg" alt="Loss functions">
</p>


## Latent Diffusion Transformer for Video Generation