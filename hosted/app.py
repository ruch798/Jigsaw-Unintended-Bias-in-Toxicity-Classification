"""Public Streamlit demo. The original training and inference code lives at repo root."""
import math
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")

import numpy as np
import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

st.set_page_config(page_title="Jigsaw · Toxicity detection", page_icon="💬")
MODEL = "Xenova/toxic-bert"


@st.cache_resource(show_spinner="Loading Toxic-BERT for the first time…")
def load_model():
    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        hf_hub_download(MODEL, "onnx/model_quantized.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def score(text):
    tokenizer, session = load_model()
    tokens = tokenizer.encode(text)
    values = {
        "input_ids": tokens.ids,
        "attention_mask": tokens.attention_mask,
        "token_type_ids": tokens.type_ids,
    }
    inputs = {x.name: np.array([values[x.name]], dtype=np.int64) for x in session.get_inputs()}
    # Label 0 is "toxic". Each label has an independent sigmoid score.
    logit = session.run(None, inputs)[0][0, 0]
    return 1 / (1 + math.exp(-float(logit))), bool(tokens.overflowing)


st.caption("JIGSAW  /  INTERACTIVE DEMO")
st.title("Toxicity detection")
st.write("Enter an English comment to see how the model scores its tone.")
with st.form("comment"):
    comment = st.text_area("Comment", placeholder="I disagree, but I appreciate your perspective.", max_chars=4000)
    submitted = st.form_submit_button("Detect toxicity", type="primary")

if submitted:
    if not comment.strip():
        st.warning("Enter a comment first.")
    else:
        with st.spinner("Analyzing comment…"):
            probability, truncated = score(comment.strip())
        st.metric("Toxicity score", f"{probability:.1%}")
        st.progress(probability)
        if probability > 0.5:
            st.warning("The model flagged this comment as potentially toxic.")
        else:
            st.success("The model did not flag this comment as toxic.")
        if truncated:
            st.caption("Only the first 512 tokens were analyzed.")

st.divider()
st.markdown(
    "**Hosted model** · [Unitary Toxic-BERT](https://huggingface.co/unitary/toxic-bert) "
    "trained on Jigsaw data, using [quantized ONNX weights](https://huggingface.co/Xenova/toxic-bert). "
    "The original project used a separately trained DistilBERT model."
)
st.caption("Predictions can reflect bias around identity terms and miss context. "
           "Use this demo for exploration only.")
