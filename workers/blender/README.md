# Blender Worker (GPL-Isolated)

This service runs headless Blender LTS (`bpy`) in a **separate container and process** to maintain strict GPLv3 isolation from the proprietary backend, frontend, and ML packages.

## Rules (PRD Sections 2, 4, 13, 14)

- **GPL isolation**: Never import `bpy` or Blender scripts from `/apps/*`, `/packages/*`, or other workers. Communicate exclusively via queued jobs and object-storage artifacts.
- **Pinned version**: Use a single pinned Blender LTS release (see `infra/docker/worker-blender.Dockerfile`).
- **Sandboxed execution**: Run as non-root user, on an internal Docker network (`no outbound internet`), with CPU, memory, and execution time limits.
- **Versioned scripts**: Place headless Blender Python scripts under `scripts/v1/`, `scripts/v2/`, etc.
