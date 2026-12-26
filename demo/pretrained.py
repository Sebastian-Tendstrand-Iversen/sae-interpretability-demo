"""GPT-2 activations and a pretrained sparse autoencoder that reads them.

The SAE is Joseph Bloom's open "gpt2-small-res-jb" for the residual stream
entering block 6. It is loaded straight from its safetensors file, so the
whole forward pass is visible here instead of hidden behind a library.

Two details have to match how the SAE was trained, or the features are wrong
without any error being raised:

1. It was trained on a GPT-2 whose writes to the residual stream are centered
   (TransformerLens `center_writing_weights=True`). GPT-2 only reads that
   stream through LayerNorm, which removes the mean anyway, so centering each
   activation vector afterwards gives the same result.
2. Every prompt started with a BOS token. It is fed to the model but dropped
   from the output: its activation is an outlier that says nothing about the text.
"""
from dataclasses import dataclass

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import GPT2Model, GPT2Tokenizer

MODEL_NAME = "gpt2"
LAYER = 6
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
SAE_FILE = f"blocks.{LAYER}.hook_resid_pre/sae_weights.safetensors"
MAX_TOKENS = 256


@dataclass
class PretrainedSAE:
    W_enc: torch.Tensor  # (d_model, n_features)
    W_dec: torch.Tensor  # (n_features, d_model)
    b_enc: torch.Tensor  # (n_features,)
    b_dec: torch.Tensor  # (d_model,)

    @property
    def n_features(self) -> int:
        return self.W_enc.shape[1]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec


def load_gpt2():
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2Model.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def load_sae() -> PretrainedSAE:
    weights = load_file(hf_hub_download(repo_id=SAE_REPO, filename=SAE_FILE))
    return PretrainedSAE(**{k: weights[k].float() for k in ("W_enc", "W_dec", "b_enc", "b_dec")})


@torch.no_grad()
def token_activations(text, tokenizer, model):
    """Return (token strings, centered activations), one row per token, BOS dropped."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:MAX_TOKENS]
    if not ids:
        return [], torch.empty(0, model.config.n_embd)
    input_ids = torch.tensor([[tokenizer.bos_token_id] + ids])
    # hidden_states[LAYER] is the input to block LAYER, i.e. "hook_resid_pre".
    hidden = model(input_ids, output_hidden_states=True).hidden_states[LAYER][0, 1:]
    hidden = hidden - hidden.mean(dim=-1, keepdim=True)
    return [tokenizer.decode([i]) for i in ids], hidden


def neuronpedia_url(feature: int) -> str:
    return f"https://www.neuronpedia.org/gpt2-small/{LAYER}-res-jb/{feature}"
