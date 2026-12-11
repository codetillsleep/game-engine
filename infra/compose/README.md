# Compose Notes

The primary local development stack lives at `/docker-compose.yml` in the repository root.

## Network Isolation

- `app_net`: standard bridge network for `web`, `api`, `postgres`, `redis`, and `minio`.
- `sandbox_net` (`internal: true`): outbound-network-isolated network for `worker-cpu`, `worker-blender`, and `worker-gpu`.
  Only internal service communication to `postgres`, `redis`, and `minio` is permitted; parsers and Blender have zero outbound internet access.
