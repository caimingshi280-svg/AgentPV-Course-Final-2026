# How to cite AgentPV-Bench

## This benchmark

If you use the locked Hard protocol, the generation command, or the Phase 1–2
tables, cite the AgentPV manuscript and the dated course review package.
Add a repository URL when a public copy has been confirmed. A BibTeX stub:

```bibtex
@misc{agentpv-bench-2026,
  title        = {AgentPV-Bench: A Locked Protocol Evaluation of INT8 Quantization for BESS Fault Diagnosis},
  author       = {Xia, Zijun and Cai, Mingshi},
  year         = {2026},
  note         = {Protocols agentpv-hard-v1 / agentpv-hybrid-v1. Course project CPS 5802, WKU.},
  howpublished = {Course review package, 7 December 2026}
}
```

## Course simulation

Windows are **simulated** SCADA-style 8-channel PV/BESS traces with injected
faults, not plant recordings. Cite the course assignment and this repo's
`simulation/` package. Do not describe them as field SCADA.

## NASA PCoE (external line, not the Bench generator)

Saha, B. and Goebel, K. (2007). Battery Data Set, NASA Prognostics Data
Repository. Used only for the reduced-task transfer in Phase 4; **not** part of
the Hard generator. NASA zip files are not redistributed.
