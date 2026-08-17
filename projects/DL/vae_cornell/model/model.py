from projects.DL.vae_cornell.utils import get_activation
import torch
from projects.DL.vae_cornell.base import BaseModel
from torch import nn
from torch.nn import functional as F

from typing import List, Callable, Union, Any, TypeVar, Tuple

Tensor = TypeVar('torch.tensor')

# class PlanarFlow(nn.Module):
#     def __init__(self, dim):
#         """Instantiates one step of planar flow.
#         Args:
#             dim: input dimensionality.
#         """
#         super(PlanarFlow, self).__init__()
#
#         self.u = nn.Parameter(torch.randn(1, dim))
#         self.w = nn.Parameter(torch.randn(1, dim))
#         self.b = nn.Parameter(torch.randn(1))
#
#     def forward(self, x):
#         """Forward pass.
#         Args:
#             x: input tensor (B x D).
#         Returns:
#             transformed x and log-determinant of Jacobian.
#         """
#         def m(x):
#             return F.softplus(x) - 1.
#
#         def h(x):
#             return torch.tanh(x)
#
#         def h_prime(x):
#             return 1. - h(x)**2
#
#         inner = (self.w * self.u).sum()
#         u = self.u + (m(inner) - inner) * self.w / self.w.norm()**2
#         activation = (self.w * x).sum(dim=1, keepdim=True) + self.b
#         x = x + u * h(activation)
#         psi = h_prime(activation) * self.w
#         log_det = torch.log(torch.abs(1. + (u * psi).sum(dim=1, keepdim=True)))
#
#         return x, log_det
#
#
# class Flow(nn.Module):
#     def __init__(self, dim, type, length):
#         """Instantiates a chain of flows.
#         Args:
#             dim: input dimensionality.
#             type: type of flow.
#             length: length of flow.
#         """
#         super(Flow, self).__init__()
#
#         if type == 'planar':
#             self.flow = nn.ModuleList([PlanarFlow(dim) for _ in range(length)])
#         # elif type == 'radial':
#         #     self.flow = nn.ModuleList([RadialFlow(dim) for _ in range(length)])
#         # elif type == 'householder':
#         #     self.flow = nn.ModuleList([HouseholderFlow(dim) for _ in range(length)])
#         # elif type == 'nice':
#         #     self.flow = nn.ModuleList([NiceFlow(dim, i//2, i==(length-1)) for i in range(length)])
#         else:
#             self.flow = nn.ModuleList([])
#
#     def forward(self, x):
#         """Forward pass.
#         Args:
#             x: input tensor (B x D).
#         Returns:
#             transformed x and log-determinant of Jacobian.
#         """
#         [B, _] = list(x.size())
#         # log_det = torch.zeros(B, 1).cuda()
#         log_det = torch.zeros(B, 1)
#         for i in range(len(self.flow)):
#             x, inc = self.flow[i](x)
#             log_det = log_det + inc
#
#         return x, log_det


class VanillaVAE(BaseModel):

    def __init__(
        self,
        in_channels: int,
        latent_dims: int,
        hidden_dims: List[int] = None,
        flow_check: bool = False,
        input_size=(224, 224),
        **kwargs
    ) -> None:
        """Vanilla Variational Autoencoder.

        Args:
            in_channels: Number of input image channels.
            latent_dims: Dimensionality of the latent representation.
            hidden_dims: Number of channels used by each encoder block.
            flow_check: Whether normalizing-flow logic is enabled.
            input_size: Expected input image size as (height, width).
        """
        super(VanillaVAE, self).__init__()

        self.latent_dim = latent_dims
        self.flow_check = flow_check
        self.input_size = input_size

        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256, 512]

        # Keep our own copy so that we never mutate the caller's list.
        hidden_dims = list(hidden_dims)

        # ---------------------------------------------------------
        # Encoder
        # ---------------------------------------------------------

        modules = []

        current_channels = in_channels

        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(
                        current_channels,
                        out_channels=h_dim,
                        kernel_size=3,
                        stride=2,
                        padding=1
                    ),
                    nn.BatchNorm2d(h_dim),
                    get_activation("leaky_relu")
                )
            )

            current_channels = h_dim

        self.encoder = nn.Sequential(*modules)

        # ---------------------------------------------------------
        # Determine encoder output shape automatically
        # ---------------------------------------------------------

        with torch.no_grad():
            dummy = torch.zeros(
                1,
                in_channels,
                input_size[0],
                input_size[1]
            )

            encoder_output = self.encoder(dummy)

            self.encoder_output_shape = encoder_output.shape[1:]
            self.encoder_output_dim = encoder_output.flatten(
                start_dim=1
            ).shape[1]

        # For 224x224 input and [32,64,128,256,512]:
        #
        # [512, 7, 7]
        #
        # Therefore:
        #
        # 512 * 7 * 7 = 25088

        self.fc_mu = nn.Linear(
            self.encoder_output_dim,
            latent_dims
        )

        self.fc_var = nn.Linear(
            self.encoder_output_dim,
            latent_dims
        )

        # ---------------------------------------------------------
        # Decoder
        # ---------------------------------------------------------

        self.decoder_input = nn.Linear(
            latent_dims,
            self.encoder_output_dim
        )

        decoder_hidden_dims = list(reversed(hidden_dims))

        modules = []

        for i in range(len(decoder_hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        decoder_hidden_dims[i],
                        decoder_hidden_dims[i + 1],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1
                    ),
                    nn.BatchNorm2d(decoder_hidden_dims[i + 1]),
                    get_activation("leaky_relu")
                )
            )

        self.decoder = nn.Sequential(*modules)

        # ---------------------------------------------------------
        # Final decoder layer
        # ---------------------------------------------------------

        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                decoder_hidden_dims[-1],
                decoder_hidden_dims[-1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.BatchNorm2d(decoder_hidden_dims[-1]),
            get_activation("leaky_relu"),
            nn.Conv2d(
                decoder_hidden_dims[-1],
                out_channels=3,
                kernel_size=3,
                padding=1
            ),
            nn.Sigmoid()
        )

    # =============================================================
    # Encoder
    # =============================================================

    def encode(self, input: Tensor) -> List[Tensor]:
        """Encode an image into latent distribution parameters.

        Args:
            input: Image tensor [B, C, H, W].

        Returns:
            mu: Mean of latent Gaussian [B, latent_dim].
            log_var: Log variance [B, latent_dim].
            z: Sampled latent representation [B, latent_dim].
        """

        result = self.encoder(input)

        # [B, C, H, W] -> [B, C*H*W]
        result = torch.flatten(result, start_dim=1)

        mu = self.fc_mu(result)
        log_var = self.fc_var(result)

        if self.flow_check:
            z, log_det = self.reparameterize(mu, log_var)
            return mu, log_var, z, log_det

        z = self.reparameterize(mu, log_var)

        return mu, log_var, z

    # =============================================================
    # Decoder
    # =============================================================

    def decode(self, z: Tensor) -> Tensor:
        """Decode latent variables back into image space.

        Args:
            z: Latent tensor [B, latent_dim].

        Returns:
            Reconstructed image [B, 3, H, W].
        """

        result = self.decoder_input(z)

        # Instead of hard-coding:
        #
        # result.view(-1, 512, 2, 2)
        #
        # use the actual encoder output shape.
        result = result.view(
            result.size(0),
            *self.encoder_output_shape
        )

        result = self.decoder(result)
        result = self.final_layer(result)

        return result

    # =============================================================
    # Reparameterization
    # =============================================================

    def reparameterize(
        self,
        mu: Tensor,
        logvar: Tensor
    ) -> Tensor:
        """Sample z using the reparameterization trick.

        z = μ + σ ⊙ ε

        where:

            σ = exp(0.5 * logvar)
            ε ~ N(0, I)
        """

        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        z = eps * std + mu

        if self.flow_check:
            return self.flow(z)

        return z

    # =============================================================
    # Forward
    # =============================================================

    def forward(
        self,
        input: Tensor,
        **kwargs
    ) -> List[Tensor]:

        if self.flow_check:
            mu, log_var, z, log_det = self.encode(input)

            return (
                self.decode(z),
                mu,
                log_var,
                log_det
            )

        mu, log_var, z = self.encode(input)

        return (
            self.decode(z),
            mu,
            log_var
        )

    # =============================================================
    # Sampling
    # =============================================================

    def sample(
        self,
        num_samples: int,
        current_device,
        **kwargs
    ) -> Tensor:
        """Generate images by sampling from the latent prior."""

        z = torch.randn(
            num_samples,
            self.latent_dim,
            device=current_device
        )

        samples = self.decode(z)

        return samples

    # =============================================================
    # Reconstruction
    # =============================================================

    def generate(
        self,
        x: Tensor,
        **kwargs
    ) -> Tensor:
        """Return reconstructed images."""

        return self.forward(x)[0]
