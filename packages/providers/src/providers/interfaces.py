"""Provider interfaces per AI_3D_PLATFORM.prd Section 5.6.

- GenerationProvider.generate(inputs, options) ->
    mesh + {cost, latency, seed, model_version, license_tag}
- MotionProvider.generate(prompt, duration) -> clip on canonical skeleton

All provider outputs must be re-validated and normalized to CanonicalMesh before use.

TODO(P4-01): Implement GenerationProvider and MotionProvider protocols and adapters.
"""
