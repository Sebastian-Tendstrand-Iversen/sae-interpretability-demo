"""Check the pretrained SAE against its published numbers. Run: python demo/check.py

A wrong layer, missing centering or a missing BOS token raises no error; it
just gives poor reconstruction. SAELens lists about 51 active features per
token and 0.9 variance explained for this SAE. The corpus here is short and
simple, so expect the same region, not the same digits.
"""
import torch

from corpus import SENTENCES
from pretrained import load_gpt2, load_sae, token_activations

tokenizer, model = load_gpt2()
sae = load_sae()
X = torch.cat([token_activations(s, tokenizer, model)[1] for s in SENTENCES])
with torch.no_grad():
    f = sae.encode(X)
    error = (sae.decode(f) - X).pow(2).sum()
explained = 1 - (error / (X - X.mean(0)).pow(2).sum()).item()
active = (f > 0).sum(1).float().mean().item()

print(f"tokens:             {len(X)}")
print(f"active features:    {active:.1f} of {sae.n_features} per token (published: ~51)")
print(f"variance explained: {explained:.3f} (published: ~0.9)")
ok = explained > 0.7 and 15 < active < 150
print("OK" if ok else "SUSPICIOUS: check layer, centering and BOS handling in demo/pretrained.py")
raise SystemExit(0 if ok else 1)
