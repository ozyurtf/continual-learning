import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE2DEncoder(nn.Module):
    def __init__(self, c_z: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 2 * c_z, kernel_size=4, stride=2, padding=1),
        )
        self.c_z = c_z

    def forward(self, x: torch.Tensor):
        out = self.net(x) 
        mu, log_var = out.chunk(2, dim=1)
        return mu, log_var


class VAE2DDecoder(nn.Module):
    def __init__(self, c_z: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(c_z, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class VAE2D(nn.Module):
    def __init__(self, c_z: int = 32):
        super().__init__()
        self.encoder = VAE2DEncoder(c_z)
        self.decoder = VAE2DDecoder(c_z)
        self.c_z = c_z

    def reparameterise(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:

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
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z, mu, log_var = self.encode(x)
        recon = self.decode(z)
        return recon, mu, log_var

    @staticmethod
    def kl_loss(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())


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
    Doubles height and width (nearest neighbour), followed by a 3x3 convolution.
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
    Residual block: two 3x3 convolutions.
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
    def __init__(self, channels=(64, 128, 256), c_z: int = 32, use_attention: bool = True):
        super().__init__()
        c0, c1, c2 = channels

        #          (H + 2 * padding - kernel size) 
        # H_new = --------------------------------- + 1 
        #                       stride

        # 3  x 4 x 160 x 240 ->
        # c0 x 4 x 160 x 240
        self.conv_in = nn.Conv3d(3, c0, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))

        # Encoder: 
        # c0 x 4 x 160 x 240 -> 
        # c0 x 4 x 160 x 240 
        self.enc160 = nn.ModuleList([
            ResBlock(c0, c0), 
            ResBlock(c0, c0)]
        )
        # c0 x 4 x 160 x 240 ->
        # c0 x 2 x 80  x 120
        self.down80 = nn.Conv3d(c0, c0, padding=(0, 1, 1), kernel_size=(2, 4, 4), stride = (2, 2, 2))

        # c0 x 2 x 80  x 120 -> 
        # c1 x 2 x 80  x 120
        self.enc80 = nn.ModuleList([
            ResBlock(c0, c1), 
            ResBlock(c1, c1)]
        )

        # c1 x 2 x 80 x 120 -> 
        # c1 x 1 x 40 x 60
        self.down40 = nn.Conv3d(c1, c1, padding=(0, 1, 1), kernel_size=(2, 4, 4), stride = (2, 2, 2))

        # c1 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.enc40 = nn.ModuleList([
            ResBlock(c1, c2), 
            ResBlock(c2, c2)]
        )

        # c2 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.mid = ResBlock(c2, c2)

        # c2 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.mid_attn = SelfAttention(c2) if use_attention else nn.Identity()

        # c2   x 1 x 40 x 60 -> 
        # 2c_z x 1 x 40 x 60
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
        """
        Args:
            x: The input clip, a float tensor of shape (batch_size, in_channels, frames, H, W)

        Outputs:
            Let's say we want encoder to take the 4 frames with a shape of (3, 4, 160, 240) and 
            convert them into a latent with a shape of (c_z, 1, 40, 60). In that case, the encoder 
            produces these outputs for one clip:
                mu: (c_z, 1, 40, 60)
                log_var: (c_z, 1, 40, 60)

            With the batch dimension included, these become (batch_size, c_z, 1, 40, 60).

            The encoder does not produce z itself. z is sampled later in VAE3D.reparameterise 
            from these outputs, and it has the same shape:
                z: (c_z, 1, 40, 60)

            Each element z[i][0][j][k] in the latent z is a sample 
            drawn from a gaussian distribution with:
                µ = mu[i][0][j][k] mean and 
                σ = std[i][0][j][k] standard deviation
        """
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
        return mu, log_var


class VAE3DDecoder(nn.Module):
    def __init__(self, channels=(64, 128, 256), c_z: int = 32, use_attention: bool = True):
        super().__init__()
        c0, c1, c2 = channels

        # c_z x 1 x 40 x 60 ->
        # c2  x 1 x 40 x 60
        self.conv_in = nn.Conv3d(c_z, c2, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))         
        
        # c2 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.mid_attn = SelfAttention(c2) if use_attention else nn.Identity()        

        # c2 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.mid = ResBlock(c2, c2)

        # c2 x 1 x 40 x 60 -> 
        # c2 x 1 x 40 x 60
        self.dec40 = nn.ModuleList([
            ResBlock(c2, c2), 
            ResBlock(c2, c2)
        ])

        # c2 x 1 x 40 x 60 -> 
        # c2 x 2 x 80 x 120
        self.up80 = Upsample(c2)

        # c2 x 2 x 80 x 120 -> 
        # c1 x 2 x 80 x 120
        self.dec80 = nn.ModuleList([
            ResBlock(c2, c1), 
            ResBlock(c1, c1)
        ])

        # c1 x 2 x 80 x 120 -> 
        # c1 x 4 x 160 x 240
        self.up160 = Upsample(c1)

        # c1 x 4 x 160 x 240 -> 
        # c0 x 4 x 160 x 240
        self.dec160 = nn.ModuleList([
            ResBlock(c1, c0), 
            ResBlock(c0, c0)
        ])

        # c0 x 4 x 160 x 240 -> 
        # 3  x 4 x 160 x 240
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, c0), 
            nn.SiLU(), 
            nn.Conv3d(c0, 3, padding=(1, 1, 1), kernel_size=(3, 3, 3), stride = (1, 1, 1))
        )             

        # 3  x 4 x 160 x 240 -> 
        # 3  x 4 x 160 x 240
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def run(blocks: nn.ModuleList, h: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            h = block(h)
        return h

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: the input image, a float tensor of shape (batch_size, in_channels, H, W)
        """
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