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

## VAE
Instead of working with high-resolution pixel space, I trained VAE to represent the frames in a lower dimensional latent space and make the training faster, more efficient and cheaper. After training it for ~300 epochs, the reconstructed frames from the test set latents are shown below. The ones on the left are ground truth test frames and the ones on the right are reconstructed by the decoder.

<p align="center">
  <img src="https://raw.githubusercontent.com/ozyurtf/continual-learning/main/figures/vae-reconstruction.png" alt="VAE Reconstruction">
</p>

## Loss Functions
- **Reconstruction loss:** Pixel-wise L1 loss between the frames decoded from the latents and the actual frames. 
- **Perceptual loss:** L1 loss between the feature maps of the predicted frame and the feature maps of the ground truth frame that are extracted from a pretrained DINOv2 model. It's internal features respond to edges, textures, shapes, and structure, not individual pixel values. This loss can help us to force VAE decoder to reconstruct the frames that look structurally similar to the target frames.
- **KL divergence:** Forces the latents to follow a standard gaussian distribution to ensure standardized latent space. 

## Training
```bash
./run_train_vae.sh
```

## Notes 
- Consider the impact of using 3D VAE instead of 2D VAE
- Consider integrating adversarial loss to VAE: 
  - Total Loss = L1 loss (reconstruction) + λ₁ × Perceptual loss (feature similarity) + λ₂ × Adversarial loss (fooling discriminator)
