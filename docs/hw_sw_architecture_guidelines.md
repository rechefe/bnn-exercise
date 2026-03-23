# HW/SW Architecture Guidelines (Embedded FPGA)

Students must propose a **hardware-accelerated design** that runs the current MNIST BNN reference model. This document describes expectations for the architecture + system specification deliverable.

## 1. Target performance: ~500 FPS

500 FPS implies a frame time budget of:

- `T_frame ~= 2 ms/frame`

The achievable FPS depends on:

- clock frequency in the accelerator region
- pipeline initiation interval (`II`)
- latency (latency can exceed 20 ms if you pipeline; throughput matters for FPS)
- memory bandwidth and arbitration between:
  - activation vectors
  - weights (BNN layers + classifier)
  - control registers / DMA streams
- implementation choices for binarization, batch normalization folding, and classifier output

Students should provide:

- estimated compute throughput per BNN layer
- estimated end-to-end throughput including buffering
- measured or estimated bottlenecks

If ~500 FPS is not realistic for the chosen platform/configuration, students must clearly explain:

- what prevented it (e.g., BRAM limits, weight bandwidth)
- what they improved instead (e.g., lower precision, operator fusion, lower clock gating, smaller LUT, better tiling)

## 2. Recommended HW/SW partition

Typical pattern for embedded FPGA inference:

1. **CPU/Soft-core (SW)** does:
   - image acquisition (or ROM-vector loading)
   - preprocessing:
     - resize (if needed)
     - normalize to fixed-point
   - programming the accelerator registers
   - optional postprocessing:
     - argmax over logits
2. **FPGA PL (HW)** does (**inference only**):
   - flatten / vector preparation (or receives pre-flattened vector)
   - BNN linear layers and BN-related transforms
   - final classifier to produce class scores
   - optionally produce `log_softmax` in hardware, or forward scores for software `log_softmax`

Students must name the roles of:

- control path: register map + start/done/interrupt
- data path: feature-map buffers + streaming FIFOs + BRAM/URAM usage
- weight path: how weights are stored (BRAM, external DDR via DMA, or ROM)

## 3. Design considerations the graders will look for

### A) Fixed-point and arithmetic

Students should choose and document:

- quantization method for BNN layer inputs/weights/accumulators
- BN folding strategy:
  - implement BN explicitly, or fold BN-related constants for inference
- activation implementation:
  - inference sign/threshold behavior only (`Hardtanh` implementation is not required for this exercise)

### B) Pipelining and buffering

For FPS, students should address:

- how feature vectors are partitioned/tiled across processing elements
- buffering strategy for reuse:
  - BRAM/URAM or register files for intermediate vectors
  - partial sum scheduling

### C) Weight storage and bandwidth

For small models, a common approach is:

- keep weights in BRAM/URAM (or ROM/BRAM initialized from files)
- stream vectors through compute pipeline

If using off-chip memory, students must address:

- DMA chunk sizes
- backpressure behavior
- throughput matching between producer/consumer

### D) Interface and determinism

Students must state:

- whether inference is single-image or supports batching
- how many cycles per frame (latency) and how often a frame result is produced (throughput)
- determinism in test vectors vs runtime samples
- how `log_softmax` is implemented in the final system partition (hardware or software; exact or mathematically equivalent approximation)

Any deviation from reference math must be documented, including expected error tolerance impacts.
