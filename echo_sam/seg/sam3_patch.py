"""Compatibility patch so ultralytics SAM 3 can use the `clip` package's SimpleTokenizer.

Ultralytics calls ``tokenizer(text, context_length=N)``; the tokenizer shipped in
``clip-anytorch`` only exposes ``.encode()``. This wraps it into a callable that returns the
standard CLIP token layout (SOT + tokens + EOT, zero padded) as a LongTensor [B, N].

Import and call install() *before* building any SAM 3 model.
"""

from __future__ import annotations

SOT = 49406
EOT = 49407


def install():
    import torch
    import clip.simple_tokenizer as st

    base = st.SimpleTokenizer

    class CallableTokenizer(base):
        def __call__(self, text, context_length: int = 77):
            if isinstance(text, str):
                text = [text]
            rows = []
            for t in text:
                ids = [SOT] + list(self.encode(t)) + [EOT]
                ids = ids[:context_length]
                ids = ids + [0] * (context_length - len(ids))
                rows.append(ids)
            return torch.tensor(rows, dtype=torch.long)

    st.SimpleTokenizer = CallableTokenizer
    return CallableTokenizer
