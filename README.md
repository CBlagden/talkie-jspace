# Talkie J-Space

Fresh Jacobian-lens J-space matrices and a JLENS-style explorer for every public Talkie 13B model:

- `talkie-1930-13b-base`
- `talkie-1930-13b-it`
- `talkie-web-13b-base`

No published Talkie matrix is loaded, converted, or served. The fitting pipeline generates all
three artifacts from pinned BF16 model revisions and records their checksums and provenance.

## Repository layout

- `backend/` — Talkie adapter, resumable three-model fitter, strict artifact verifier, RunPod
  Serverless worker, and Hugging Face publisher.
- `frontend/` — responsive multi-model Jacobian Lens interface and a server-side RunPod proxy,
  built for ChatGPT Sites.
- `vendor/` — ignored local research clones of the Apache-2.0 Jacobian Lens and MIT Neuronpedia
  repositories.

The frontend is kept as a submodule so its ChatGPT Sites release history remains independently
deployable. Clone the complete source with `git clone --recurse-submodules`.

## Verification

```bash
cd backend
python3 -m unittest discover -s tests -v

cd ../frontend
npm run lint
npm test
```

The offline suites do not download models or matrix artifacts. Real-model fitting and inference
are verified separately on RunPod GPU hardware.

## Deployment shape

One temporary 96 GB GPU pod fits the three full-layer artifacts sequentially onto a 100 GB network
volume. Each artifact covers Jacobian source layers 0–38 against the final target layer 39.
After publication to `agamemnon/<model-id>-jspace`, the fitting pod is terminated. A single 48 GB
Serverless worker loads one Talkie checkpoint at a time, uses concurrency one, and scales to zero.

The frontend keeps the RunPod API key server-side and polls asynchronous jobs, so no credential is
sent to browser JavaScript.

## License

This repository is licensed under the [Apache License 2.0](LICENSE). Third-party components and
attributions are documented in [backend/THIRD_PARTY_NOTICES.md](backend/THIRD_PARTY_NOTICES.md)
and [frontend/THIRD_PARTY_NOTICES.md](frontend/THIRD_PARTY_NOTICES.md).
