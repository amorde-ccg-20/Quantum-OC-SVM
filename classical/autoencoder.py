"""Frozen C30 inference using the architecture from Quantum-OC-SVM's classical baselines."""


def load(path, n_features, bottleneck, hidden):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Autoencoder scoring requires PyTorch in the scoring environment") from exc

    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            if hidden == 0:
                self.enc = nn.Sequential(nn.Linear(n_features, bottleneck), nn.Tanh())
                self.dec = nn.Linear(bottleneck, n_features)
            else:
                self.enc = nn.Sequential(nn.Linear(n_features, hidden), nn.ELU(), nn.Linear(hidden, bottleneck))
                self.dec = nn.Sequential(nn.Linear(bottleneck, hidden), nn.ELU(), nn.Linear(hidden, n_features))

        def forward(self, values):
            return self.dec(self.enc(values))

    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    elif "model_state_dict" in state:
        state = state["model_state_dict"]
    # Building the module on meta avoids allocating random weights before loading the checkpoint.
    with torch.device("meta"):
        model = Autoencoder()
    model.load_state_dict(state, strict=True, assign=True)
    if any(not parameter.is_floating_point() or parameter.dtype != torch.float32
           or not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError(f"{path}: expected finite float32 weights")
    model.eval()
    return model


def score(model, features):
    import torch

    with torch.no_grad():
        values = torch.as_tensor(features, dtype=torch.float32)
        return ((model(values) - values) ** 2).mean(dim=1).numpy().astype(float)
