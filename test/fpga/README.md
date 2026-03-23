# FPGA Testing Runbook

This runbook describes how to validate an MNIST-BNN accelerator implementation on FPGA hardware.

## Prerequisites

1. Your accelerator is integrated with an I/O mechanism that matches the interface contract in the project documentation.
2. You have generated test vectors/logits with your own tooling.

A typical vector package contains:

- fixed-point preprocessed input vectors
- expected output `log_softmax` values
- sample-to-label metadata (for argmax checks)

## Option A: ROM/BRAM vectors (recommended baseline)

### Data path

1. CPU/preprocessing (offline):
  - Generate vector files with your own export tooling
  - Convert vectors into BRAM/ROM initialization format (or preload into a memory region)
2. FPGA datapath (online):
  - Accelerator reads the fixed input tensor directly from BRAM/ROM
  - Accelerator emits logits into an output FIFO or a memory-mapped region
3. CPU/postprocessing:
  - CPU reads logits
  - Computes `argmax`
  - Compares against expected labels/logits from the golden metadata

### Where do samples arrive from?

In this mode, samples are not streamed live. They are:

- preprocessed on the host
- compiled/staged into BRAM/ROM
- indexed by `vec_idx`

### How to validate

1. Run on FPGA and capture:
  - logits (or argmax) for vector `vec_idx`
2. Compare vs golden:
  - use golden `log_softmax` outputs/labels from your exported reference package

Students can write a small host script that:

- loads their produced fixed-point logits
- compares against the expected mem values with a tolerance

## Option B: Streaming input (off-chip only)

### Data path

1. CPU/host:
  - acquires samples (dataset / host source)
  - runs preprocessing into the chosen fixed-point format
  - sends frames over an off-chip streaming link with frame boundary markers
2. FPGA:
  - receives sample vectors via stream receiver (UART framing, Ethernet, camera link, etc.)
  - performs inference
3. CPU:
  - reads model outputs (classifier or `log_softmax`)
  - computes/consumes `log_softmax` as defined by the chosen partition, then computes argmax and compares

### Interface requirements (must be documented in submission)

- sample format (fixed-point Qm.n, sign, scaling)
- endianness
- how frame boundaries are indicated (`tlast` or length counters)
- buffering/backpressure behavior (`valid/ready`)

## Simulation (required, student-owned)

Students must run RTL or HLS simulation with any environment they choose. Golden vectors from their own export flow can be used as reference inputs and expected outputs.

## Deliverables expected in the student report

Students should describe:

- which ingestion mode they implemented
- how vectors/samples reach the FPGA compute pipeline
- how outputs are captured and compared (`log_softmax` vs argmax)
- what error metric/tolerance is used (and why)

