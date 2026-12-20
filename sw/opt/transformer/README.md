# Transformer kernels

RVV kernels for int8 transformer inference with float activations between ops, each a library in
`//sw/opt/transformer`. They run on any CoralNPU core with RVV.

## Tests

```sh
bazel test //sw/opt/transformer/test:all
```

Tests run with CoralFlow on `npusim`.
