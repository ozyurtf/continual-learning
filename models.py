import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class QKNormAttention(nn.Module): 
    def __init__(self, embed_dim, num_heads): 
        super().__init__()
        self.embed_dim      = embed_dim
        self.num_heads      = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))   # Wq, Wk, Wv stacked: 1536 x 512
        self.in_proj_bias   = nn.Parameter(torch.zeros(3 * embed_dim))              # bq, bk, bv stacked: 1536
        self.out_proj       = nn.Linear(embed_dim, embed_dim)
        self.q_norm         = nn.LayerNorm(embed_dim // num_heads)
        self.k_norm         = nn.LayerNorm(embed_dim // num_heads)

        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def qkv_compute(self, X: torch.Tensor, Y: torch.Tensor, Z: torch.Tensor):
        Wq, Wk, Wv = self.in_proj_weight.chunk(3, dim = 0)                     # 512 x 512 (each)
        bq, bk, bv = self.in_proj_bias.chunk(3, dim = 0)                       # 512       (each)

        Q = F.linear(X, Wq, bq)                                                # X @ Wq.T + bq
        K = F.linear(Y, Wk, bk)                                                # Y @ Wk.T + bk
        V = F.linear(Z, Wv, bv)                                                # Z @ Wv.T + bv

        return Q, K, V

    def split_heads(self, M: torch.Tensor):
        B, num_tokens, _   = M.shape                                           # B x num_tokens x 512
        embed_dim_per_head = self.embed_dim // self.num_heads
        M = M.reshape(B, num_tokens, self.num_heads, embed_dim_per_head)       # B x num_tokens x 8   x 64
        M = M.permute(0, 2, 1, 3)                                              # B x 8   x num_tokens x 64
        return M

    def forward(self, X: torch.Tensor, Y: torch.Tensor, Z: torch.Tensor):
        B, num_tokens, _ = X.shape                                             # B x num_tokens x 512
        Q, K, V = self.qkv_compute(X, Y, Z)                                    # B x num_tokens x 512

        Q       = self.split_heads(Q)                                          # B x 8 x num_tokens x 64
        K       = self.split_heads(K)                                          # B x 8 x num_tokens x 64
        V       = self.split_heads(V)                                          # B x 8 x num_tokens x 64

        QNorm   = self.q_norm(Q)                                               # B x 8 x num_tokens x 64
        KNorm   = self.k_norm(K)                                               # B x 8 x num_tokens x 64

        output  = F.scaled_dot_product_attention(QNorm, KNorm, V)              # B x 8 x num_tokens x 64

        output  = output.permute(0, 2, 1, 3)                                   # B x num_tokens x 8 x 64
        output  = output.reshape(B, num_tokens, self.embed_dim)                # B x num_tokens x 512
        output  = self.out_proj(output)                                        # B x num_tokens x 512
        return output


class SelfAttention(nn.Module):
    """
    Self-attention over all spatial positions, with a residual connection.
    """

    def __init__(self, ch: int, groups: int = 32, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch)
        self.attn = nn.MultiheadAttention(embed_dim = ch, num_heads = num_heads, batch_first = True)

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
    def __init__(self, c_z: int = 32, channels: tuple = (64, 128, 256), use_attention = True):
        super().__init__()
        self.encoder = VAE3DEncoder(channels = channels, c_z = c_z, use_attention = use_attention)
        self.decoder = VAE3DDecoder(channels = channels, c_z = c_z, use_attention = use_attention)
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
        super().__init__()
        self.norm_spatial  = nn.LayerNorm(512)
        self.norm_temporal = nn.LayerNorm(512)
        self.norm_mlp      = nn.LayerNorm(512)

        self.spatial_attn  = QKNormAttention(embed_dim = 512, num_heads = 8)
        self.temporal_attn = QKNormAttention(embed_dim = 512, num_heads = 8)

        self.mlp           = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 512)
        )
        self.time_mlp      = nn.Sequential(
            nn.Linear(128, 512), 
            nn.SiLU(), 
            nn.Linear(512, 512)
        )

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Sinusoidal embedding of the timesteps t (shape: batch) into vectors of size dim.
        """
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)           

        
    def forward(self, z_tokens, t): 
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
        B, num_latents, num_tokens, embedding_dim = z_tokens.shape                             #    B x 8   x 600 x 512

        time_emb   = self.timestep_embedding(t, dim = 128)                                     #    B x 128
        out_time   = self.time_mlp(time_emb)                                                   #    B x 512
        out_time   = out_time.reshape(B, 512, 1, 1)                                            #    B x 512 x 1   x 1
        out_time   = out_time.permute(0, 2, 3, 1)                                              #    B x 1   x 1   x 512
        z_tokens   = z_tokens + out_time                                                       #    B x 8   x 600 x 512

        z_norm_spatial = self.norm_spatial(z_tokens)                                           #    B x 8   x 600 x 512
        z_spatial      = z_norm_spatial.reshape(num_latents * B, num_tokens, embedding_dim)    #   8B x       600 x 512
        out_spatial    = self.spatial_attn(z_spatial, z_spatial, z_spatial)                    #   8B x       600 x 512
        out_spatial    = out_spatial.reshape(z_tokens.shape)                                   #    B x 8   x 600 x 512
        z_tokens       = z_tokens + out_spatial                                                #    B x 8   x 600 x 512

        z_norm_temporal = self.norm_temporal(z_tokens)                                         #    B x 8   x 600 x 512
        z_norm_temporal = z_norm_temporal.permute(0, 2, 1, 3)                                  #    B x 600 x 8   x 512
        z_temporal      = z_norm_temporal.reshape(num_tokens * B, num_latents, embedding_dim)  # 600B       x 8   x 512
        out_temporal    = self.temporal_attn(z_temporal, z_temporal, z_temporal)               # 600B       x 8   x 512
        out_temporal    = out_temporal.reshape(z_norm_temporal.shape)                          #    B x 600 x 8   x 512
        out_temporal    = out_temporal.permute(0, 2, 1, 3)                                     #    B x 8   x 600 x 512
        z_tokens        = z_tokens + out_temporal                                              #    B x 8   x 600 x 512

        out_mlp         = self.norm_mlp(z_tokens)                                              #    B x 8   x 600 x 512
        out_mlp         = self.mlp(out_mlp)                                                    #    B x 8   x 600 x 512

        z_tokens        = z_tokens + out_mlp

        return z_tokens


class DiT(nn.Module):
    def __init__(self, num_blocks, latent_root, num_past_latents, num_future_latents, device):
        super().__init__()
        self.T                         = 1000
        self.betas                     = torch.linspace(1e-4, 0.02, self.T, device = device)
        self.alphas                    = 1.0 - self.betas
        self.alphas_bar                = torch.cumprod(self.alphas, dim = 0)
        self.sqrt_alphas_bar           = self.alphas_bar.sqrt()
        self.sqrt_one_minus_alphas_bar = (1.0 - self.alphas_bar).sqrt()
        self.num_past_latents          = num_past_latents
        self.num_future_latents        = num_future_latents
        self.img_channels              = 3
        self.H                         = 160 
        self.W                         = 240

        self.dit                       = nn.ModuleList([DiTBlock() for _ in range(num_blocks)])

        self.emb_patch                 = nn.Linear(128, 512)
        self.emb_grid_spot             = nn.Parameter(torch.zeros(1, 1,                                     600, 512))
        self.emb_latent                = nn.Parameter(torch.zeros(1, num_past_latents + num_future_latents, 1,   512))

        self.norm_final                = nn.LayerNorm(512)
        self.linear                    = nn.Linear(512, 128)

        self.register_buffer("latent_mean", torch.load(f"{latent_root}/video_train/stats/latent_mean.pt", map_location="cpu").float())
        self.register_buffer("latent_std",  torch.load(f"{latent_root}/video_train/stats/latent_std.pt",  map_location="cpu").float())

        nn.init.trunc_normal_(self.emb_grid_spot, std=0.02)
        nn.init.trunc_normal_(self.emb_latent,    std=0.02)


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

    def diffusion_backward(self, z_t: torch.Tensor, total_pred_noise: torch.Tensor, t: torch.Tensor, i: int): 
        """ 
        noise:  B x 32  x 4   x 40  x 60
        z_t  :  B x 32  x 4   x 40  x 60
        t    :  B
        """
        
        alpha_t = self.alphas[t].view(-1, 1, 1, 1, 1)                                   # B x 1   x 1   x 1   x 1
        b_t = self.betas[t].view(-1, 1, 1, 1, 1)                                        # B x 1   x 1   x 1   x 1
        sqrt_1_minus_a_t = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1, 1)       # B x 1   x 1   x 1   x 1
        step_noise_ratio = b_t / sqrt_1_minus_a_t                                       # B x 1   x 1   x 1   x 1
        step_unshrink_ratio = 1 / (alpha_t.sqrt())                                      # B x 1   x 1   x 1   x 1
        z_t_prev = step_unshrink_ratio * (z_t - step_noise_ratio * total_pred_noise)    # B x 32  x 4   x 40  x 60
        if i > 0:
            fresh_noise = torch.randn_like(z_t)
            z_t_prev    = z_t_prev + b_t.sqrt() * fresh_noise                           # B x 32  x 4   x 40  x 60
        return z_t_prev                                                                 # B x 32  x 4   x 40  x 60

            
    def forward(self, z_clean_past, z_clean_future): 
        """
        z_clean_past: Previous 4 latents that represent 16 frames      (4B x 32     x 4 x  40  x 60 )                                                                       
        z_clean_future: Next 4 latents taht represent 16 frames        (4B x 32     x 4 x  40  x 60 )

        t: Randomly selected timestep for each clip in the batch       (4B                          )
        gt_noise: The noise added to previous 4 latents                (4B x 3      x 4 x 160 x 240 )

        z_noisy_future: Next 4 latents with added noise                (4B x 32     x 4 x  40  x 60 )
        z_combined: z_clean_past + z_noisy_future                      (4B x 32     x 8 x  40  x 60 )

        dit_out: Output of the DiT                                     (4B x 32     x 8 x  40  x 60 )
        pred_noise: Treat the second split as the pred noise           (4B x 32     x 4 x  40  x 60 )
        """
        zH, zW         = z_clean_past.shape[-2], z_clean_past.shape[-1]
        z_norm_past    = (z_clean_past - self.latent_mean) / self.latent_std                  #    B x 32  x 4   x 40  x 60
        z_norm_future  = (z_clean_future - self.latent_mean) / self.latent_std                #    B x 32  x 4   x 40  x 60

        B = z_clean_past.shape[0]
        t = torch.randint(0, self.T, (B,), device=z_clean_past.device)                        #    B
        z_noisy_future, noise_gt = self.diffusion_forward(z_norm_future, t)                   #    B x 32  x 4   x 40  x 60
        z_combined = torch.cat((z_norm_past, z_noisy_future), dim = 2)                        #    B x 32  x 8   x 40  x 60 
        z_patches  = z_combined.unfold(-2, 2, 2).unfold(-2, 2, 2)                             #    B x 32  x 8   x 20  x 30 x 2x2
        z_patches  = torch.flatten(z_patches, start_dim=5)                                    #    B x 32  x 8   x 20  x 30 x 4
        z_patches  = z_patches.flatten(start_dim=3, end_dim=4)                                #    B x 32  x 8   x 600      x 4
        z_patches  = z_patches.permute(0, 1, 4, 2, 3)                                         #    B x 32  x 4   x 8        x 600
        
        B, num_channels, patch_dim, num_latents, num_patches  = z_patches.shape               #    B x 32  x 4   x 8        x 600

        z_patches  = z_patches.reshape(B, num_channels * patch_dim, num_latents, num_patches) #    B x 128       x 8        x 600
        z_patches  = z_patches.permute(0, 2, 3, 1)                                            #    B x 8         x 600      x 128

        z_tokens   = self.emb_patch(z_patches)                                                #    B x 8         x 600      x 512
        z_tokens   = z_tokens + self.emb_grid_spot + self.emb_latent                          #    B x 8         x 600      x 512

        z_final    = z_tokens                                                                 #    B x 8         x 600      x 512    
        for dit_block in self.dit:
            z_final = dit_block(z_final, t)                                                   #    B x 8         x 600      x 512

        z_final    = self.norm_final(z_final)                                                 #    B x 8         x 600      x 512
        z_final    = self.linear(z_final)                                                     #    B x 8         x 600      x 128
        z_final    = z_final.permute(0, 3, 1, 2)                                              #    B x 128       x 8        x 600
        z_final    = z_final.reshape(B, num_channels, patch_dim, num_latents, num_patches)    #    B x 32  x 4   x 8        x 600

        z_final    = z_final.reshape(B, num_channels, 
                                     patch_dim // 2, patch_dim // 2, 
                                     num_latents, 
                                     zH // 2, zW // 2)                                        #    B x 32  x 2x2 x 8        x 20x30
        z_final = z_final.permute(0, 1, 4, 5, 2, 6, 3)                                        #    B x 32  x 8   x 20x2     x 30x2 
        z_final = z_final.reshape(z_combined.shape)                                           #    B x 32  x 8   x 40       x 60

        noise_pred = z_final[:, :, -self.num_future_latents:, :, :]                           #    B x 32 x 4    x 40       x 60
        return noise_pred, noise_gt                                                           #    B x 32 x 4    x 40       x 60
    
    @torch.no_grad()
    def generate_from_frames(self, x_clean_past, vae):
        """
        vae: the frozen VAE3D used to encode the past frames and decode the predicted latents
             (e.g. from utils.load_vae, which returns it in eval mode). It is passed in rather than
             stored on the DiT, so it stays out of the DiT's parameters, checkpoints and train() calls.
        """

        B, num_channels, num_frames, H, W = x_clean_past.shape
        img_channels = num_channels
        num_latents = num_frames // 4

        with torch.no_grad():
                                                                                                       #    B x 3  x 16   x 160 x 240 
            x_clean_past   = x_clean_past.reshape(B, num_channels, num_latents, 4, H, W)               #    B x 3  x 4x4  x 160 x 240
            x_clean_past   = x_clean_past.permute(0, 2, 1, 3, 4, 5)                                    #  Bx4 x 3   x 4   x 160 x 240
            x_clean_past   = x_clean_past.reshape(B * num_latents, num_channels, 4, H, W)              #   4B x 3   x 4   x 160 x 240    
            z_clean_past, _, _   = vae.encode(x_clean_past)                                            #   4B x 32  x 1   x 40  x 60
            z_clean_past   = z_clean_past.squeeze(2)                                                   #   4B x 32        x 40  x 60
            zCh, zH, zW    = (z_clean_past.shape[-3], 
                              z_clean_past.shape[-2], 
                              z_clean_past.shape[-1])

            z_clean_past   = z_clean_past.reshape(B, num_latents, zCh, zH, zW)                         #  Bx4 x 32        x 40  x 60
            z_clean_past   = z_clean_past.permute(0, 2, 1, 3, 4)                                       #    B x 32  x 4   x 40  x 60
            z_norm_past    = (z_clean_past - self.latent_mean) / self.latent_std                       #    B x 32  x 4   x 40  x 60

            z_noisy_future = torch.randn(B, zCh, self.num_future_latents, zH, zW,
                                        device=z_norm_past.device, dtype=z_norm_past.dtype)            #    B x 32  x 4   x 40  x 60
        
            for i in range(self.T - 1, -1, -1): 
                t = torch.full((B,), i, device=x_clean_past.device, dtype=torch.long)                  #    B
                z_combined = torch.cat((z_norm_past, z_noisy_future), dim = 2)                         #    B x 32  x 8   x 40  x 60
                z_patches  = z_combined.unfold(-2, 2, 2).unfold(-2, 2, 2)                              #    B x 32  x 8   x 20  x 30 x 2x2
                z_patches  = torch.flatten(z_patches, start_dim=5)                                     #    B x 32  x 8   x 20  x 30 x 4
                z_patches  = z_patches.flatten(start_dim=3, end_dim=4)                                 #    B x 32  x 8   x 600      x 4
                z_patches  = z_patches.permute(0, 1, 4, 2, 3)                                          #    B x 32  x 4   x 8        x 600
            
                B, num_channels, patch_dim, num_latents, num_patches  = z_patches.shape

                z_patches  = z_patches.reshape(B, num_channels * patch_dim, num_latents, num_patches)  #    B x 128       x 8        x 600
                z_patches  = z_patches.permute(0, 2, 3, 1)                                             #    B x 8         x 600      x 128

                z_tokens   = self.emb_patch(z_patches)                                                 #    B x 8         x 600      x 512
                z_tokens   = z_tokens + self.emb_grid_spot + self.emb_latent                           #    B x 8         x 600      x 512

                z_final    = z_tokens                                                                  #    B x 8         x 600      x 512    
                for dit_block in self.dit:
                    z_final = dit_block(z_final, t)                                                    #    B x 8         x 600      x 512

                z_final    = self.norm_final(z_final)
                z_final    = self.linear(z_final)                                                      #    B x 8         x 600      x 128
                z_final    = z_final.permute(0, 3, 1, 2)                                               #    B x 128       x 8        x 600
                z_final    = z_final.reshape(B, num_channels, patch_dim, num_latents, num_patches)     #    B x 32  x 4   x 8        x 600
                z_final    = z_final.reshape(B, num_channels, 
                                            patch_dim // 2, patch_dim // 2, 
                                            num_latents, 
                                            zH // 2, zW // 2)                                          #    B x 32  x 2x2 x 8        x 20x30 
                z_final    = z_final.permute(0, 1, 4, 5, 2, 6, 3)                                      #    B x 32  x 8   x 20x2     x 30x2 
                z_final    = z_final.reshape(z_combined.shape)                                         #    B x 32 x 8    x 40       x 60

                noise_pred     = z_final[:, :, -self.num_future_latents:, :, :]                        #    B x 32 x 4    x 40       x 60
                z_noisy_future = self.diffusion_backward(z_noisy_future, noise_pred, t, i)             #    B x 32 x 4    x 40       x 60

            z_noisy_future = z_noisy_future * self.latent_std + self.latent_mean                       #    B x 32 x 4    x 40       x 60
            z_noisy_future = z_noisy_future.permute(0, 2, 1, 3, 4)                                     #    B x 4  x 32   x 40       x 60
            z_noisy_future = z_noisy_future.reshape(B * self.num_future_latents, zCh, 1, zH, zW)       #   4B x 32 x 1    x 40       x 60
            future_frames  = vae.decode(z_noisy_future)                                                #   4B x 3  x 4    x 160      x 240
            future_frames  = future_frames.reshape(B, self.num_future_latents, img_channels, 4, H, W)  #    B x 4  x 3    x 4        x 160 x 240
            future_frames  = future_frames.permute(0, 2, 1, 3, 4, 5)                                   #    B x 3  x 4    x 4        x 160 x 240
            future_frames  = future_frames.reshape(B, img_channels, self.num_future_latents * 4, H, W) #    B x 3  x 16              x 160 x 240
        return future_frames

    @torch.no_grad()
    def generate_from_latents(self, z_clean_past, vae):
        """
        vae: the frozen VAE3D used to encode the past frames and decode the predicted latents
             (e.g. from utils.load_vae, which returns it in eval mode). It is passed in rather than
             stored on the DiT, so it stays out of the DiT's parameters, checkpoints and train() calls.
        """
        with torch.no_grad():
                                                                                                                        #    B x 32  x 4   x 40  x 60
            B, zCh, num_latents, zH, zW = z_clean_past.shape                                                                                                       
            z_norm_past                 = (z_clean_past - self.latent_mean) / self.latent_std                           #    B x 32  x 4   x 40  x 60

            z_noisy_future = torch.randn(B, zCh, self.num_future_latents, zH, zW,
                                        device=z_norm_past.device, dtype=z_norm_past.dtype)                             #    B x 32  x 4   x 40  x 60
        
            for i in range(self.T - 1, -1, -1): 
                t = torch.full((B,), i, device=z_clean_past.device, dtype=torch.long)                                   #    B
                z_combined = torch.cat((z_norm_past, z_noisy_future), dim = 2)                                          #    B x 32  x 8   x 40  x 60
                z_patches  = z_combined.unfold(-2, 2, 2).unfold(-2, 2, 2)                                               #    B x 32  x 8   x 20  x 30 x 2x2
                z_patches  = torch.flatten(z_patches, start_dim=5)                                                      #    B x 32  x 8   x 20  x 30 x 4
                z_patches  = z_patches.flatten(start_dim=3, end_dim=4)                                                  #    B x 32  x 8   x 600      x 4
                z_patches  = z_patches.permute(0, 1, 4, 2, 3)                                                           #    B x 32  x 4   x 8        x 600
            
                B, num_channels, patch_dim, num_latents, num_patches  = z_patches.shape

                z_patches  = z_patches.reshape(B, num_channels * patch_dim, num_latents, num_patches)                   #    B x 128       x 8        x 600
                z_patches  = z_patches.permute(0, 2, 3, 1)                                                              #    B x 8         x 600      x 128

                z_tokens   = self.emb_patch(z_patches)                                                                  #    B x 8         x 600      x 512
                z_tokens   = z_tokens + self.emb_grid_spot + self.emb_latent                                            #    B x 8         x 600      x 512

                z_final    = z_tokens                                                                                   #    B x 8         x 600      x 512    
                for dit_block in self.dit:
                    z_final = dit_block(z_final, t)                                                                     #    B x 8         x 600      x 512

                z_final    = self.norm_final(z_final)
                z_final    = self.linear(z_final)                                                                       #    B x 8         x 600      x 128
                z_final    = z_final.permute(0, 3, 1, 2)                                                                #    B x 128       x 8        x 600
                z_final    = z_final.reshape(B, num_channels, patch_dim, num_latents, num_patches)                      #    B x 32  x 4   x 8        x 600
                z_final    = z_final.reshape(B, num_channels, 
                                             patch_dim // 2, patch_dim // 2, 
                                             num_latents, 
                                             zH // 2, zW // 2)                                                          #    B x 32  x 2x2 x 8        x 20x30 
                z_final = z_final.permute(0, 1, 4, 5, 2, 6, 3)                                                          #    B x 32  x 8   x 20x2     x 30x2 
                z_final = z_final.reshape(z_combined.shape)                                                             #    B x 32 x 8    x 40       x 60

                noise_pred = z_final[:, :, -self.num_future_latents:, :, :]                                             #    B x 32 x 4    x 40       x 60
                z_noisy_future = self.diffusion_backward(z_noisy_future, noise_pred, t, i)                              #    B x 32 x 4    x 40       x 60

            z_noisy_future = z_noisy_future * self.latent_std + self.latent_mean                                        #    B x 32 x 4    x 40       x 60
            z_noisy_future = z_noisy_future.permute(0, 2, 1, 3, 4)                                                      #    B x 4  x 32   x 40       x 60
            z_noisy_future = z_noisy_future.reshape(B * self.num_future_latents, zCh, 1, zH, zW)                        #   4B x 32 x 1    x 40       x 60
            future_frames  = vae.decode(z_noisy_future)                                                                 #   4B x 3  x 4    x 160      x 240
            future_frames  = future_frames.reshape(B, self.num_future_latents, self.img_channels, 4, self.H, self.W)    #    B x 4  x 3    x 4        x 160 x 240
            future_frames  = future_frames.permute(0, 2, 1, 3, 4, 5)                                                    #    B x 3  x 4    x 4        x 160 x 240
            future_frames  = future_frames.reshape(B, self.img_channels, self.num_future_latents * 4, self.H, self.W)   #    B x 3  x 16              x 160 x 240
        return future_frames    