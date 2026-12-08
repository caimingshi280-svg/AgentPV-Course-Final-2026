# AgentPV course project

Zijun Xia and Mingshi Cai, Wenzhou-Kean University

This snapshot includes the original edge-to-cloud fault response system and this
semester's BESS quantization benchmark. Simulated PV and BESS readings feed an
ONNX edge service. A response service retrieves operating guidance, and a
Streamlit dashboard displays alerts and recommendations.

## Run the default demo

    docker pull python:3.11-slim
    docker compose build --no-cache
    docker compose up

Open http://localhost:8501. The default services use TF-IDF and a mock LLM.
The included ONNX graphs support the demo. See the
[four-image acceptance test](reports/integration/release_registry_compose.json).

## Reproduce the benchmark

Use Python 3.11 and the [Bench dependency snapshot](bench/README.md). Regenerate
the Hard arrays and split before scoring the included checkpoint references:

    python -m simulation.generate_dataset --protocol configs/hard_protocol.yaml --out-dir data/hard/processed --splits-dir data/hard/splits --version-path data/hard/version.json
    python -m scripts.reproduce_bench

The replay verifies 25 Macro-F1 values. Independent retraining yielded a
similarly small average grouped-versus-static gap with different absolute scores.

See [validation](reports/research/reproduction/release_validation.md),
[the field-data audit](reports/research/reproduction/field_bess_review.md),
and [the generated-data protocol](data/hard/README.md).
Raw third-party data remain available separately from their original providers.
