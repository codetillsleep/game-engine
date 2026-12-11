export function getApiBaseUrl(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/v1";
  return raw.replace(/\/+$/, "");
}
