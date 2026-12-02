import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    """
    Self-attention over all spatial positions, with a residual connection.
    """

    def __init__(self, ch: int, groups: int = 32, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch)
        self.attn = nn.MultiheadAttention(ch, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape

        # batch, channels, time, height, width
        x_norm = self.norm(x)

        # batch, channels, time * height * width
        x_flat = x_norm.flatten(2)

        # batch, time * height * width, channels
        seq = x_flat.transpose(1, 2)

        # batch, time * height * width, channels
        out, _ = self.attn(seq, seq, seq, need_weights = False)

        # batch, channels, time * height * width
        out = out.transpose(1, 2)

        # batch, channels, time, height, width 
        out = out.reshape(b, c, t, h, w)
        return x + out
    

class Upsample(nn.Module):
    """
    Doubles height and width (nearest neighbour) and pplies a 3x3x3 convolution.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(x, scale_factor=2, mode='nearest')
        h = self.conv(h)
        return h


class ResBlock(nn.Module):
    """
    Residual block: two 3x3x3 convolutions.
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, padding=(1, 1, 1), kernel_size=(3, 3, 3),  stride = (1, 1, 1))
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        h = self.skip(x) + h
        return h


class VAE3DEncoder(nn.Module):
    """
    Args:
        x: The input clip, a float tensor of shape (B, num_channels, T, H, W)

    Outputs:
        Let's say we want encoder to take the 4 frames with a shape of (3, 4, 160, 240) and
        convert them into a latent with a shape of (c_z, 1, 40, 60). In that case, the encoder 
        produces these outputs for one clip:
            mu: (c_z, 1, 40, 60)
            log_var: (c_z, 1, 40, 60)

        Note that exp(log_var) overflows to inf in float32 once log_var > ~88.
        That's why it's clamped before returning.
        With the batch dimension included, these become (batch_size, c_z, 1, 40, 60).
        
        The encoder does not produce z itself. z is sampled later in VAE3D.reparameterise() 
        from these outputs, and it has the same shape:
            z: (c_z, 1, 40, 60)

        Each element z[i][0][j][k] in the latent z is a sample 
        drawn from a gaussian distribution with:
            µ = mu[i][0][j][k] mean and 
            σ = std[i][0][j][k] standard deviation
    """
    def __init__(self, channels=(64, 128, 256), c_z: int = 32, use_attention: bool = True):
        super().__init__()
        c0, c1, c2 = channels
        self.conv_in = nn.Conv3d(3, c0, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        self.enc160 = nn.ModuleList([
            ResBlock(c0, c0),
            ResBlock(c0, c0)]
        )
        self.down80 = nn.Conv3d(c0, c0, padding=(0, 1, 1), kernel_size=(2, 4, 4), stride = (2, 2, 2))
        self.enc80 = nn.ModuleList([
            ResBlock(c0, c1),
            ResBlock(c1, c1)]
        )
        self.down40 = nn.Conv3d(c1, c1, padding=(0, 1, 1), kernel_size=(2, 4, 4), stride = (2, 2, 2))
        self.enc40 = nn.ModuleList([
            ResBlock(c1, c2),
            ResBlock(c2, c2)]
        )
        self.mid = ResBlock(c2, c2)
        self.mid_attn = SelfAttention(c2) if use_attention else nn.Identity()
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, c2),
            nn.SiLU(),
            nn.Conv3d(c2, 2 * c_z, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        )

    @staticmethod
    def run(blocks: nn.ModuleList, h: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            h = block(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        h = self.run(self.enc160, h)
        h = self.down80(h)
        h = self.run(self.enc80, h)
        h = self.down40(h)
        h = self.run(self.enc40, h)
        h = self.mid(h)
        h = self.mid_attn(h)
        h = self.conv_out(h)
        mu, log_var = h.chunk(2, dim = 1)
        log_var = log_var.clamp(-30.0, 20.0)
        return mu, log_var


class VAE3DDecoder(nn.Module):
    """
    Args:
        x: the input image, a float tensor of shape (batch_size, in_channels, H, W)
    """    
    def __init__(self, channels=(64, 128, 256), c_z: int = 32, use_attention: bool = True):
        super().__init__()
        c0, c1, c2 = channels
        self.conv_in = nn.Conv3d(c_z, c2, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        self.mid_attn = SelfAttention(c2) if use_attention else nn.Identity()
        self.mid = ResBlock(c2, c2)
        self.dec40 = nn.ModuleList([
            ResBlock(c2, c2),
            ResBlock(c2, c2)
        ])
        self.up80 = Upsample(c2)
        self.dec80 = nn.ModuleList([
            ResBlock(c2, c1),
            ResBlock(c1, c1)
        ])
        self.up160 = Upsample(c1)
        self.dec160 = nn.ModuleList([
            ResBlock(c1, c0),
            ResBlock(c0, c0)
        ])
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        )
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def run(blocks: nn.ModuleList, h: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            h = block(h)
        return h

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid_attn(h)
        h = self.mid(h)
        h = self.run(self.dec40,  h)
        h = self.up80(h)
        h = self.run(self.dec80,  h)
        h = self.up160(h)
        h = self.run(self.dec160, h)
        h = self.conv_out(h)
        x = self.sigmoid(h)
        return x


class VAE3D(nn.Module):
    def __init__(self, c_z: int = 32):
        super().__init__()
        self.encoder = VAE3DEncoder(channels=(64, 128, 256), c_z = c_z)
        self.decoder = VAE3DDecoder(channels=(64, 128, 256), c_z = c_z)
        self.c_z = c_z

    def reparameterise(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """ 
        We already have mu and std at this point. The obvious way to get the z would be 
        to run the command below: 
            z = torch.normal(mu, std)
        However, we cannot compute the gradients from this during training 
        If we attempt to change the mu a tiny bit, we can't track 
        how much the z would move. 

        Because of this reason, the gradients that we compute starting from the reconstructed image 
        won't move towards to  encoder. 

            Encoder -> mu, std -> z = torch.normal(mu, std) -> Decoder(z) -> Recons -> Loss(Recons, Original) --------+
                                                                                                                      |
                                                                                                                      |
                                  xxxxxxxxxxxxxxxxxxxxxxxxx  <------------------------------ Gradients ---------------+  

        The decoder would still learn because gradients reach it from the loss. 
        But the encoder would get no signal from the reconstruction loss. 
        It would never learn which mu and std make good reconstructions.       

        The trick is to draw the randomness first, separately, 
        from a fixed distribution that has nothing to do with the network 
        and build z from it.

            Encoder -> mu, std -> z =     mu + eps * std    -> Decoder(z) -> Recons -> Loss(Recons, Original) --------+
              ^                                                                                                       |
              |                                                                                                       |
              +--------------------------------------------------------------------------- Gradients -----------------+          

        """
        if self.training:
            var = torch.exp(log_var)
            std = torch.sqrt(var)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else: 
            z = mu
        return z

    def encode(self, x: torch.Tensor):
        """ 
        Inputs: 
            x: 

        Outputs: 
            z: 
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterise(mu, log_var)
        return z, mu, log_var

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        recon = self.decoder(z)
        return recon

    def forward(self, x: torch.Tensor):
        z, mu, log_var = self.encode(x)
        recon = self.decode(z)
        return recon, mu, log_var

    @staticmethod
    def kl_loss(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """ 
        KL Divergence measures how different one probability distribution is from 
        another probability distribution. In a VAE, we have two distributions: 
            q(z | x): The encoder's gaussian distribution for one element in the latent z
            p(z): The standrad gaussian distribution: N(0, 1)
        
        KL(q | p) measures how far is the encoder's bell curve from N(0, 1)
        Training the model with this loss function will try to pull mu toward 0 
        and std toward 1. But the reconstruction loss will pull these the other way. 
        So the KL loss and reconstruction loss settle at a compromise rather than 
        making mu = 0 and std = 1 exactly. 
        """
        return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())


class DiTBlock(nn.Module): 
    def __init__(self): 
        self.norm_spatial  = nn.LayerNorm(512)
        self.norm_temporal = nn.LayerNorm(512)
        self.linear1       = nn.Linear(128, 512)
        self.spatial_attn  = nn.MultiheadAttention(embed_dim = 512, num_heads = 8, batch_first = True)
        self.temporal_attn = nn.MultiheadAttention(embed_dim = 512, num_heads = 8, batch_first = True)
        self.mlp           = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 512)
        )
        self.linear2       = nn.Linear(512, 128)
        self.time_mlp      = nn.Sequential(
            nn.Linear(128, 512), 
            nn.SiLU(), 
            nn.Linear(512, 512)
        )

    def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Sinusoidal embedding of the timesteps t (shape: batch) into vectors of size dim.
        """
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)           

        
    def forward(self, z_combined, t): 
        """ 
        z_combined: The previous clean 4 latents and the next noisy 4 latents (B x 32  x 8 x 40 x 60)
        z_patches : 8 latents are split into 2 x 2 patches and stored here    (B x 32  x 8 x 20 x 30 x 2 x 2)
                    Here we obtain 600 (20 x 30) 2 x 2 patches. 
                    We flatten the 2 x 2 patches represent each patch 
                    in 1D with 4 numbers instead of 2D. 
                    This means that we have 600 patches 
                    and each patch is represented with 4 numbers              (B x 32  x 8 x 600     x 4    )
                    The dimension of the number of channels (32)
                    is combined with the patch dimension    (4)
                    and we treat this new dimension as a dimension
                    from which we obtain the embedding dimension              (B x 128 x 8 x 600)
        z_tokens:   As of now we have 600 patches for the 8 latents
                    (4 latents in the past and 4 latents in the future)
                    Each patch is represented with 128 numbers 
                    Next, we transform each patch into a token 
                    with linear layer                                         (B x 128 x 600 x 512)
        """

        z_patches  = z_combined.unfold(-2, 2, 2).unfold(-1, 2, 2)                            #    B x 32  x 8   x 20 x 30 x 2 x 2
        z_patches  = torch.flatten(z_patches, start_dim=5)                                   #    B x 32  x 8   x 20 x 30 x 4
        z_patches  = z_patches.flatten(start_dim=3, end_dim=4)                               #    B x 32  x 8   x 600     x 4
        z_patches  = z_patches.permute(0, 1, 4, 2, 3)                                        #    B x 32  x 4   x 8       x 600
        B, num_channels, patch_dim, num_latents, num_patches  = z_patches.shape

        z_patches  = z_patches.reshape(B, num_channels * patch_dim, num_latents, num_patches)#    B x 128 x 8   x 600
        z_patches  = z_patches.permute(0, 2, 3, 1)                                           #    B x 8   x 600 x 128
        z_tokens   = self.linear1(z_patches)                                                 #    B x 8   x 600 x 512

        time_emb   = self.timestep_embedding(t, dim = 128)                                   #    B x 128
        time_out   = self.time_mlp(time_emb)                                                 #    B x 512
        time_out   = time_out.reshape(B, 512, 1, 1)                                          #    B x 512 x 1   x 1
        time_out   = time_out.permute(0, 2, 3, 1)                                            #    B x 1   x 1   x 512
        z_tokens   += time_out                                                               #    B x 8   x 600 x 512

        B, num_latents, num_tokens, embedding_dim = z_tokens.shape

        z_norm_spatial = self.norm_spatial(z_tokens)                                         #    B x 8   x 600 x 512
        z_spatial = z_norm_spatial.reshape(num_latents * B, num_tokens, embedding_dim)       #   8B x       600 x 512
        out_spatial, _ = self.spatial_attn(z_spatial, z_spatial, z_spatial,                  #   8B x       600 x 512
                                           need_weights = False)                            
        out_spatial    = self.mlp(out_spatial)                                               #   8B x       600 x 512
        out_spatial = out_spatial.reshape(z_tokens.shape)                                    #    B x 8   x 600 x 512
        z_tokens += out_spatial                                                              #    B x 8   x 600 x 512

        z_norm_temporal = self.norm_temporal(z_tokens)                                       #    B x 8   x 600 x 512
        z_norm_temporal = z_norm_temporal.permute(0, 2, 1, 3)                                #    B x 600 x 8   x 512
        z_temporal = z_norm_temporal.reshape(num_tokens * B, num_latents, embedding_dim)     # 600B x 8   x       512
        out_temporal, _ = self.temporal_attn(z_temporal, z_temporal, z_temporal,             # 600B x 8   x       512
                                             need_weights = False)                       
        out_temporal = out_temporal.reshape(z_norm_temporal.shape)                           #    B x 600 x 8   x 512
        out_temporal = out_temporal.permute(0, 2, 1, 3)                                      #    B x 8   x 600 x 512
        z_tokens += out_temporal                                                             #    B x 8   x 600 x 512

        z_final = self.linear2(z_tokens)                                                     #    B x 8   x 600 x 128
        z_final = z_final.permute(0, 3, 1, 2)                                                #    B x 128 x 8   x 600
        z_final = z_final.reshape(z_combined.shape)                                          #    B x 32  x 8   x 40  x 60
        z_combined += z_final                                                                #    B x 32  x 8   x 40  x 60
        return z_combined


class DiT(nn.Module):
    def __init__(self, L, device):
        self.encoder                   = VAE3DEncoder(channels = (64, 128, 256), c_z = 32, use_attention = True)
        self.decoder                   = VAE3DDecoder(channels = (64, 128, 256), c_z = 32, use_attention = True)        
        self.T                         = 1000
        self.betas                     = torch.linspace(1e-4, 0.02, self.T, device = device)
        self.alphas                    = 1.0 - self.betas
        self.alphas_bar                = torch.cumprod(self.alphas, dim = 0)
        self.sqrt_alphas_bar           = self.alphas_bar.sqrt()
        self.sqrt_one_minus_alphas_bar = (1.0 - self.alphas_bar).sqrt()
        self.dit                       = nn.ModuleList([DiTBlock() for _ in range(L)])


    def diffusion_forward(self, z_0: torch.Tensor, t: torch.Tensor): 
        """
        Forward diffusion process for t step on the given a clean latent z_0.
        Returns the noised latent and the noise.
        """
        noise = torch.randn_like(z_0)
        a = self.sqrt_alphas_bar[t].view(-1, 1, 1, 1, 1)
        s = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1, 1)
        z_t = a * z_0 + s * noise
        return z_t, noise

            
    def forward(self, x_clean_past, x_clean_future): 
        """
        x_clean_past: Previous 16 frames                               (B  x 3  x 16    x  160 x 240) -> 
                                                                       (B  x 3  x 4 x 4 x  160 x 240) -> (B  x 4  x 3 x 4 x 160 x 240) -> 
                                                                       (4B x 3      x 4 x  160 x 240)

        x_clean_future: Future 16 frames                               (B  x 3  x 16    x 160 x 240 ) -> 
                                                                       (B  x 3  x 4 x 4 x 160 x 240 ) -> (B  x 4  x 3 x 4 x 160 x 240) -> 
                                                                       (4B x 3      x 4 x 160 x 240 )

        z_clean_past: Previous 4 latents that represent 16 frames      (4B x 32     x 4 x  40  x 60 )                                                                       
        z_clean_future: Next 4 latents taht represent 16 frames        (4B x 32     x 4 x  40  x 60 )

        t: Randomly selected timestep for each clip in the batch       (4B                          )
        gt_noise: The noise added to previous 4 latents                (4B x 3      x 4 x 160 x 240 )

        z_noisy_future: Next 4 latents with added noise                (4B x 32     x 4 x  40  x 60 )
        z_combined: z_clean_past + z_noisy_future                      (4B x 32     x 8 x  40  x 60 )

        dit_out: Output of the DiT                                     (4B x 32     x 8 x  40  x 60 )
        pred_noise: Treat the second split as the pred noise           (4B x 32     x 4 x  40  x 60 )
        """
        
        B, num_channels, timesteps, H, W = x_clean_past.shape
        past_groups = timesteps // 4

        with torch.no_grad():
            x_clean_past   = x_clean_past.reshape(B, num_channels, past_groups, 4, H, W)
            x_clean_past   = x_clean_past.permute(0, 2, 1, 3, 4, 5)
            x_clean_past   = x_clean_past.reshape(B * past_groups, num_channels, 4, H, W)

            x_clean_future = x_clean_future.reshape(B, num_channels, past_groups, 4, H, W)
            x_clean_future = x_clean_future.permute(0, 2, 1, 3, 4, 5)            
            x_clean_future = x_clean_future.reshape(B * past_groups, num_channels, 4, H, W)

            z_clean_past   = self.encoder(x_clean_past)
            z_clean_future = self.encoder(x_clean_future)
        
        t = torch.randint(0, self.T, (B,), device=self.device)
        z_noisy_future, gt_noise = self.diffusion_forward(z_clean_future, t)
        z_combined = torch.cat((z_clean_past, z_noisy_future), dim = 2)
        dit_out = self.dit(z_combined, t)
        out_past, pred_noise = torch.chunk(dit_out, chunks = 2, dim = 2)
        return pred_noise, gt_noise