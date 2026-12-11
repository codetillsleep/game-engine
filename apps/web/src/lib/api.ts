import { getApiBaseUrl } from "./env";

export type OrgRole = "owner" | "admin" | "editor" | "viewer";

export type ProjectSort =
  | "updated_at_desc"
  | "updated_at_asc"
  | "created_at_desc"
  | "created_at_asc"
  | "name_asc"
  | "name_desc";

export interface UserOut {
  id: string;
  email: string;
  display_name: string;
  email_verified: boolean;
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserOut;
  default_org_id: string;
}

export interface OrgMembershipOut {
  org_id: string;
  org_name: string;
  org_slug: string;
  is_personal: boolean;
  role: OrgRole;
}

export interface MeResponse {
  user: UserOut;
  orgs: OrgMembershipOut[];
}

export interface ProjectOut {
  id: string;
  org_id: string;
  name: string;
  description: string;
  created_by: string;
  created_at: string;
  updated_at: string;
  deleted_at: string | null;
}

export interface ProjectListResponse {
  items: ProjectOut[];
  next_cursor: string | null;
  has_more: boolean;
}

export interface ProblemDetail {
  type?: string;
  title: string;
  status: number;
  detail?: string;
  instance?: string;
  trace_id?: string;
}

export class ProblemError extends Error {
  readonly status: number;
  readonly title: string;
  readonly detail?: string;
  readonly traceId?: string;

  constructor(problem: ProblemDetail) {
    super(problem.detail ?? problem.title);
    this.name = "ProblemError";
    this.status = problem.status;
    this.title = problem.title;
    this.detail = problem.detail;
    this.traceId = problem.trace_id;
  }
}

export interface ListProjectsParams {
  search?: string;
  sort?: ProjectSort;
  limit?: number;
  cursor?: string | null;
  includeDeleted?: boolean;
}

export function buildProjectsQuery(params: ListProjectsParams = {}): string {
  const qs = new URLSearchParams();
  if (params.search && params.search.trim().length > 0) {
    qs.set("search", params.search.trim());
  }
  qs.set("sort", params.sort ?? "updated_at_desc");
  qs.set("limit", String(params.limit ?? 24));
  if (params.cursor) {
    qs.set("cursor", params.cursor);
  }
  if (params.includeDeleted) {
    qs.set("include_deleted", "true");
  }
  return qs.toString();
}

async function apiFetch<T>(
  path: string,
  options: {
    method?: string;
    token?: string;
    orgId?: string;
    idempotencyKey?: string;
    body?: unknown;
  } = {},
): Promise<T> {
  const headers: Record<string, string> = {};
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (options.token) {
    headers["Authorization"] = `Bearer ${options.token}`;
  }
  if (options.orgId) {
    headers["X-Org-Id"] = options.orgId;
  }
  if (options.idempotencyKey) {
    headers["Idempotency-Key"] = options.idempotencyKey;
  }

  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    method: options.method ?? "GET",
    headers,
    credentials: "include",
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });

  if (!response.ok) {
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("application/problem+json") || contentType.includes("application/json")) {
      const data = (await response.json()) as Partial<ProblemDetail>;
      throw new ProblemError({
        title: data.title ?? response.statusText,
        status: data.status ?? response.status,
        detail: data.detail,
        trace_id: data.trace_id,
      });
    }
    throw new ProblemError({
      title: response.statusText || "Request Failed",
      status: response.status,
    });
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export function registerAccount(input: {
  email: string;
  password: string;
  display_name: string;
}): Promise<AuthTokenResponse> {
  return apiFetch<AuthTokenResponse>("/auth/register", {
    method: "POST",
    body: input,
  });
}

export function loginAccount(input: {
  email: string;
  password: string;
}): Promise<AuthTokenResponse> {
  return apiFetch<AuthTokenResponse>("/auth/login", {
    method: "POST",
    body: input,
  });
}

export function refreshSession(): Promise<AuthTokenResponse> {
  return apiFetch<AuthTokenResponse>("/auth/refresh", { method: "POST" });
}

export function logoutAccount(): Promise<void> {
  return apiFetch<void>("/auth/logout", { method: "POST" });
}

export function startOAuth(provider: "google" | "github"): Promise<{ authorization_url: string }> {
  return apiFetch<{ authorization_url: string }>(`/auth/oauth/${provider}/start`);
}

export function fetchMe(token: string): Promise<MeResponse> {
  return apiFetch<MeResponse>("/auth/me", { token });
}

export function listProjects(
  token: string,
  orgId: string,
  params: ListProjectsParams = {},
): Promise<ProjectListResponse> {
  const query = buildProjectsQuery(params);
  return apiFetch<ProjectListResponse>(`/projects?${query}`, { token, orgId });
}

export function createProject(
  token: string,
  orgId: string,
  input: { name: string; description: string },
  idempotencyKey?: string,
): Promise<ProjectOut> {
  return apiFetch<ProjectOut>("/projects", {
    method: "POST",
    token,
    orgId,
    idempotencyKey,
    body: input,
  });
}

export function deleteProject(token: string, orgId: string, projectId: string): Promise<void> {
  return apiFetch<void>(`/projects/${projectId}`, {
    method: "DELETE",
    token,
    orgId,
  });
}

export function restoreProject(
  token: string,
  orgId: string,
  projectId: string,
): Promise<ProjectOut> {
  return apiFetch<ProjectOut>(`/projects/${projectId}:restore`, {
    method: "POST",
    token,
    orgId,
  });
}

export interface SignedDownloadResponse {
  url: string;
  expires_in: number;
  filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string | null;
}

export function getAssetDownloadUrl(
  token: string,
  orgId: string,
  assetId: string,
): Promise<SignedDownloadResponse> {
  return apiFetch<SignedDownloadResponse>(`/assets/${assetId}/download`, {
    token,
    orgId,
  });
}
