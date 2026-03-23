# Interfaces and Inference Contract

This document defines how the FPGA accelerator should be driven and how it returns results.

This specification is for **embedded inference only**.

Students can choose one of the two modes below. **ROM/BRAM test vectors** are a common starting point for correctness checks.

## 1. Preprocessing contract (MNIST reference)

The golden reference preprocessing is:

- grayscale input (`1` channel)
- shape `28x28`
- normalization: `Normalize((0.1307,), (0.3081,))`

In HW, students should use fixed-point formats and document their conversion.

## 2. Output contract

HW produces:

- `log_softmax[10]` (fixed-point or integer) as the required inference output (computed in hardware or software)
- `argmax(log_softmax)` can be computed in SW or HW

Correctness should be checked by comparing `log_softmax` outputs or argmax vs golden vectors generated from PyTorch.

Note: explicit training-only operators (e.g., `Hardtanh` in training path) are not required to be implemented in hardware.

## 3. Two ingestion modes

### A) ROM/BRAM vectors (recommended baseline)

In this mode, MNIST tensors are preprocessed on the host and compiled into ROM/BRAM initialization files. The FPGA runs inference without external image streaming.

Benefits:

- simple simulation and bit-accurate checks
- easy debug: fixed input -> stable output

### B) Streaming input (off-chip only)

Students may implement a streaming ingestion path that accepts sample vectors and produces `log_softmax` outputs.
Streaming must come from an **off-chip source** (for example UART, Ethernet, camera, or host link).
PCIe is **not** part of this exercise scope.

Requirements:

- clearly specify bus width, endianness, sample format
- specify backpressure/valid/ready behavior
- document how frame boundaries are marked

## 4. Suggested architecture diagram

```mermaid
flowchart LR
  A["Host preprocess: normalize (MNIST)"] --> B["Fixed-point export"]
  B -->|ROM/BRAM init| C["FPGA: Accelerator reads vectors"]
  B -->|stream| D["FPGA: Stream receiver + FIFOs"]
  C --> E["HW pipeline: BNN linear blocks + classifier"]
  D --> E
  E --> F["Output log_softmax[10] to BRAM/FIFO"]
  F --> G["Host or HW argmax"]
```

## 5. Implementation (student-owned)

There is **no** prescribed directory layout, HDL language, or toolchain. Students document and submit whatever they build (RTL/HLS/Chisel, software, build flow, and tests) as long as it meets the exercise requirements and the I/O contracts above.

