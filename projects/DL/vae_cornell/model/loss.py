import torch.nn.functional as F
import torch



def elbo_loss(
    recon_x,
    x,
    mu,
    logvar,
    beta=0.001,
):
    reconstruction_loss = F.mse_loss(
        recon_x,
        x,
        reduction="none",
    )

    reconstruction_loss = (
        reconstruction_loss
        .flatten(1)
        .sum(dim=1)
        .mean()
    )

    kl_loss = -0.5 * (
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    kl_loss = kl_loss.sum(dim=1).mean()

    return (
        reconstruction_loss
        + beta * kl_loss
    )
