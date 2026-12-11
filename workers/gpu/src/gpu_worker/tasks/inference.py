"""GPU inference tasks (classification, landmarks, auto-rigging, generation).

Security rule (PRD Section 2): Load model weights ONLY from safetensors with
SHA-256 checksum verification. Never load untrusted pickle checkpoints.

TODO(P2-16): Implement classifier / pose / landmark inference tasks.
TODO(P3-07): Implement joint and skin weight inference tasks.
"""
