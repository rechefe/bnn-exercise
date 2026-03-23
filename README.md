# AI Hardware Acceleration Masters Exercise (MNIST BNN)

This repository provides **reference material** (model code, docs, helper scripts) for an FPGA-based AI hardware acceleration exercise. Students submit their own **complete** HW/SW implementation using **any language/toolchain** they choose.

## Current reference model

The current reference model flow is a small MNIST BNN (flatten + binarized fully-connected blocks + classifier).

For this assignment, use:

- dataset: MNIST (`torchvision.datasets.MNIST`)
- classes: `10` digits (`0..9`)

The model is a small fully-connected BNN:

- flatten `1x28x28` input
- one or more binarized fully-connected blocks (per `in_features` in config)
- final linear classifier to `10` logits

Reference scripts are included for local validation, but student submissions are not required to follow any specific filenames or repository layout.

## Exercise goals (what students are graded on)

Students must submit:

1. **Architectural solution** for implementing the MNIST BNN on an embedded FPGA platform (HW/SW co-design)
  - Target throughput: students should aim for **~500 FPS** *and* justify whether that is reasonable based on their pipeline design and measured/estimated bottlenecks.
  - Scope is **embedded inference only** (deployment path). Training-time behavior is out of scope for hardware requirements.
  - Provide a detailed system specification: role of each part, buffering, clocking, quantization/approximation strategy, and performance assumptions.
2. **Source code**
  - RTL in SystemVerilog (preferred), or HLS, or other open HDL (e.g. Chisel).
  - Software that drives the accelerator and performs required preprocessing/control.
  - Embedded inference must include the model output stage through `log_softmax` (or a mathematically equivalent implementation), implemented in hardware or software.
  - Document what open-source / Xilinx IP blocks they used (and how they integrate them).
3. **Script + build system**
  - How to generate the FPGA bitstream / boot image required to run the accelerator on the chosen FPGA.
4. **Testing setup**
  - Simulation + FPGA runbook describing how correctness is validated.
  - Where MNIST samples/vectors arrive from (e.g., ROM/BRAM vectors or off-chip streaming such as UART/Ethernet/camera link; PCIe not in scope).

## What this repo contains (instructor / reference)

- Algorithm and interface docs
- Reference model/training/inference code
- Optional helper utilities (not student “starter code”)

**Not included:** FPGA RTL, software, or build scripts for the student design—students supply their own.

## Suggested workflow (students may adapt)

1. Understand the reference MNIST BNN algorithm and run reference inference.
2. Generate golden vectors/logits using your own export flow.
3. Implement and document the FPGA + software solution with the toolchain of your choice.
4. Validate against golden outputs and document your verification methodology.

## Notes for grading acceptance

- Correctness: logits/argmax match reference within defined tolerances (students must specify tolerance).
- Performance: students must justify how their design reaches ~500 FPS (or explain why it is not achievable under the chosen assumptions and what they optimized instead).
- Engineering quality: clear module boundaries, readable interfaces, reproducible build/test steps, and honest documentation of approximations.

