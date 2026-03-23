# MNIST BNN Algorithm Mapping (Reference)

This document describes the current reference MNIST BNN implementation.

## Dataset and input format

- Dataset: `MNIST`
- Input tensor: `[B, 1, 28, 28]`
- Classes: `10` (digits `0..9`)
- Normalization: mean `0.1307`, std `0.3081`

## Model structure

The reference model is a BNN classifier with flatten + hidden BNN blocks + final classification head.

Forward path:

1. `Flatten`
  - `[B, 1, 28, 28] -> [B, 784]`
2. Sequence of `BNNBlock` modules (count depends on config `in_features`)
  - each block contains:
    - `BinarizeLinear`
    - `BatchNorm1d`
    - `Hardtanh` (training mode only; not required in embedded inference implementation)
3. Final `Linear(last_features -> 10)`
4. `log_softmax` output

## Layer count and binarization clarity

In the reference code, **only the first layer input is not binarized**:

- the flattened MNIST vector (`784` values) enters the first `BinarizeLinear` in full precision
- later hidden-layer inputs to `BinarizeLinear` are binarized to `{-1, +1}`

For this exercise, embedded inference must implement the full inference path through `log_softmax` (or a mathematically equivalent implementation), either in hardware or software.

Default smoke configuration:

- `in_features: [128]`
- effective topology: `784 -> 128 -> 10`
- layer count for this smoke config:
  - `1` hidden `BNNBlock` (with `BinarizeLinear`)
  - `1` final classifier `Linear`
  - `2` total linear layers

Why `784` and `128` are both correct:

- `784` is the flattened MNIST input size (`1 x 28 x 28`)
- `128` is the hidden feature width chosen by `in_features`
- therefore, the first mapping is `784 -> 128`, then classifier `128 -> 10`

## BNN block behavior

`BNNBlock` has different behavior in training/inference:

- **Training mode**
  - `fc -> bn -> hardtanh`
- **Inference mode**
  - uses folded BN constant approximation with sign output
  - `torch.where(x.ceil() + const.ceil() > 0, 1.0, -1.0)`

This exercise targets **embedded inference only**. Training-time operations (including explicit `Hardtanh`) are not required in the hardware implementation.

## Hardware-facing notes

Students should clearly document:

1. **Numeric representation**
  - binary / fixed-point / integer format
  - rounding and saturation policy
2. **BN handling**
  - explicit BN in hardware vs folded constants
3. **Output handling**
  - `log_softmax` output generation is required end-to-end (hardware or software)
  - whether argmax is done in hardware or software
4. **Accuracy checks**
  - reference metric against PyTorch inference mode

