"""Interactive dense-vs-sparse feature explorer.

Type a sentence, pick a token, and see two things side by side: GPT-2's raw
activation for that token (dense: every dimension has some value, none of them
means anything alone) versus the features a sparse autoencoder finds in the
same activation (a few dozen out of 24,576).

The SAE is a pretrained, open one (see pretrained.py), not one from the thesis.

Run with: streamlit run demo/app.py
"""
import numpy as np
import streamlit as st
import torch

import pretrained
from corpus import SENTENCES

TOP_FEATURES = 10


@st.cache_resource(show_spinner="Loading GPT-2 and the SAE (first run downloads the weights)...")
def load_models():
    tokenizer, gpt2 = pretrained.load_gpt2()
    return tokenizer, gpt2, pretrained.load_sae()


@st.cache_resource(show_spinner="Running the example sentences through the SAE...")
def corpus_index():
    """Per sentence and feature: the strongest activation, and the token it was on."""
    tokenizer, gpt2, sae = load_models()
    values, tokens = [], []
    for sentence in SENTENCES:
        toks, x = pretrained.token_activations(sentence, tokenizer, gpt2)
        with torch.no_grad():
            strongest = sae.encode(x).max(dim=0)
        values.append(strongest.values.numpy())
        tokens.append((toks, strongest.indices.numpy()))
    return np.stack(values), tokens


def to_heatmap(values, rows=24, cols=32, cell_size=18):
    """Grid of colored squares, one per dimension, diverging blue/white/red.

    A rows x cols grid (768 = 24 x 32, exact) reads better than a thin 1D strip -
    each dimension gets an actual visible square. Colored on a signed log scale
    (sign(x) * log1p(|x|)) rather than linear: a couple of "rogue dimensions"
    run 100-600x the typical magnitude on every input regardless of content (a
    known transformer artifact, not signal) - on a linear scale they'd swamp
    the color range and flatten every other square toward white. Log
    compresses that gap so the genuine dimension-to-dimension variance stays
    visible instead of being overpowered by the artifact.
    """
    signed_log = np.sign(values) * np.log1p(np.abs(values))
    vmax = max(np.abs(signed_log).max(), 1e-6)
    n = np.clip(signed_log / vmax, -1, 1).reshape(rows, cols)
    rgb = np.full((rows, cols, 3), 255, dtype=np.uint8)
    pos = n > 0
    rgb[pos, 1] = ((1 - n[pos]) * 255).astype(np.uint8)
    rgb[pos, 2] = ((1 - n[pos]) * 255).astype(np.uint8)
    neg = ~pos
    rgb[neg, 0] = ((1 + n[neg]) * 255).astype(np.uint8)
    rgb[neg, 1] = ((1 + n[neg]) * 255).astype(np.uint8)
    return np.repeat(np.repeat(rgb, cell_size, axis=0), cell_size, axis=1)


st.set_page_config(page_title="Sparse Feature Explorer", layout="centered")
st.title("Dense vs. Sparse: Why Interpretability Needs Sparsity")
st.caption(
    "Companion demo to my master's thesis on sparse neural network interpretability. "
    "Compare GPT-2's raw activation for a token to the sparse features an autoencoder finds in it. "
    "The autoencoder is Joseph Bloom's open gpt2-small-res-jb, not one I trained."
)

tokenizer, gpt2, sae = load_models()

text = st.text_input("Enter a sentence", value="The team celebrated after winning the game.")
tokens, activations = pretrained.token_activations(text, tokenizer, gpt2)

if tokens:
    position = st.selectbox(
        "Token",
        range(len(tokens)),
        index=len(tokens) // 2,
        format_func=lambda i: f"{i + 1}: {tokens[i].strip() or repr(tokens[i])}",
        help="GPT-2 has one activation vector per token, so features are read per token.",
        key=f"token-{text}",
    )
    x = activations[position]
    with torch.no_grad():
        f = sae.encode(x).numpy()
    x = x.numpy()
    top = [int(i) for i in np.argsort(-f)[:TOP_FEATURES] if f[i] > 0]

    dense_col, sparse_col = st.columns(2)

    with dense_col:
        st.subheader("Dense (GPT-2)")
        st.caption(
            f"All {len(x)} dimensions have some value, and none of them means much alone. "
            "Log color scale: a few 'rogue dimensions' are far larger than the rest "
            "on every input and would otherwise drown out everything else."
        )
        st.image(to_heatmap(x), width="stretch")
        st.metric("Nonzero dimensions", f"{int((np.abs(x) > 1e-6).sum())} / {len(x)}")

    with sparse_col:
        st.subheader("Sparse (SAE features)")
        st.caption(f"Only a small fraction of the features turn on. These are the {len(top)} strongest.")
        st.bar_chart({"feature": [str(i) for i in top], "activation": [float(f[i]) for i in top]},
                     x="feature", y="activation", sort=False, height=250)
        st.metric("Active features", f"{int((f > 0).sum())} / {len(f)}")

    if top:
        feature = st.selectbox("Look closer at a feature", top, key=f"feature-{text}-{position}")
        st.markdown(f"[Feature {feature} on Neuronpedia]({pretrained.neuronpedia_url(feature)}): "
                    "examples from a large text sample, and a suggested label.")
        values, corpus_tokens = corpus_index()
        order = [i for i in np.argsort(-values[:, feature])[:5] if values[i, feature] > 0]
        st.caption("If the feature stands for one concept, the sentences below should share it. "
                   f"There are only {len(SENTENCES)} example sentences, so many features have no good match here.")
        if not order:
            st.write("None of the example sentences activate this feature.")
        for i in order:
            toks, strongest = corpus_tokens[i]
            st.write(f"- {SENTENCES[i]} (on '{toks[strongest[feature]].strip()}', {values[i, feature]:.2f})")
