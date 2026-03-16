# cml

`cml` is a compact machine-learning playground written in C. It combines a small tensor/matrix core, a lightweight autodiff-style model layer, and a raylib-powered visualizer used to inspect tensor values during development.

## Highlights

- Tensor creation plus elementwise ops and simple broadcasting
- Matrix utilities for model-building experiments
- Memory-arena based allocation helpers for predictable runtime behavior
- A small model layer for feedforward-style experiments
- An interactive raylib demo for visualizing 2D tensor data

## Build

`cml` currently targets macOS and depends on `raylib`.

```sh
cmake -S . -B build
cmake --build build
```

## Run

```sh
./build/tensor
```

The demo opens a window and renders a couple of tensors with tunable color mapping controls.

## Repository Notes

- Raw dataset files are intentionally excluded from version control.
- The public repo focuses on the current buildable code path and demo application.
