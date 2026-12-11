# Conformance Corpus (`P1-18`)

This directory holds the 3D asset conformance corpus used to verify parsers, canonicalization, and security sandboxing.

## Expected Directory Layout

- `valid/glb/` — >= 20 valid `.glb` assets
- `valid/gltf/` — >= 20 valid `.gltf` assets (+ `.bin` / textures)
- `valid/obj/` — >= 20 valid `.obj` assets (+ `.mtl`)
- `valid/fbx/` — >= 20 valid `.fbx` assets
- `valid/ply/` — >= 20 valid `.ply` assets
- `valid/stl/` — >= 20 valid `.stl` assets (ASCII + binary)
- `malformed/` — truncated, NaN/Inf vertices, invalid indices, corrupted headers
- `hostile/` — zip bombs, `../` path traversal archives, extension-spoofed files, EICAR test files

## Safety Rules

- Never open `hostile/` fixtures in interactive desktop tools; only feed them to sandboxed parser/upload test suites.
- Every third-party asset added to `valid/` must have its license verified and logged in `/docs/licenses.md`.
