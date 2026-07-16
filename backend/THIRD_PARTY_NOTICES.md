# Third-party notices

This backend is Apache-2.0 licensed. It interoperates with the following projects and artifacts:

- **Jacobian Lens** by Anthropic PBC, Apache-2.0. The dependency is pinned to commit
  `581d398613e5602a5af361e1c34d3a92ea82ba8e` from
  <https://github.com/anthropics/jacobian-lens>. The fitting and application protocol is reused.
- **Talkie** by the Talkie authors, Apache-2.0, from
  <https://github.com/talkie-lm/talkie>. The model architecture and weights are not redistributed.
- **Talkie Transformers conversions** by `xlr8harder`, Apache-2.0, hosted on Hugging Face.
  The manifest pins each conversion revision; no weights are redistributed here.
- **WikiText-103** by Salesforce AI Research, hosted as `Salesforce/wikitext` on Hugging Face.
  The pinned dataset card's metadata declares CC-BY-SA-3.0 and GFDL, while its licensing prose
  states CC-BY-SA-4.0; consult the
  [pinned upstream card](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)
  for the applicable terms. The fitter streams a deterministic, revision-pinned selection of raw
  training records; the corpus text is not republished in the matrix repositories.
- **Neuronpedia**, MIT License, <https://github.com/hijohnnylin/neuronpedia>. The frontend-facing
  request/response vocabulary follows the same general J-Lens UI concepts. No Neuronpedia backend
  source is copied into this package.

Each dependency remains subject to its upstream license and model-card use conditions.
