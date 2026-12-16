### Fixed
- Cross-encoder now validates ONNX output shapes and raises clear errors for non-logit outputs (3-D last_hidden_state, 2-D pooled hidden states) instead of silently returning wrong scores
- Empty outputs (shapes (0,) and (0, 2), and an empty output list) now raise the guard's clear ValueError instead of a bare IndexError
- For 2-class logit heads (shape batch, 2), the positive-class logit (index 1) is now used as the relevance score
