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

export type RepairOpName =
  | "merge_duplicates"
  | "drop_degenerate"
  | "stitch_t_junctions"
  | "split_non_manifold"
  | "drop_loose_parts"
  | "fill_small_holes"
  | "fix_winding";

export interface AssetAnalysisOut {
  id: string;
  org_id: string;
  asset_id: string;
  asset_version_id: string;
  input_sha256: string;
  pipeline_version: string;
  schema_version: string;
  storage_key: string;
  compute_time_ms: number | null;
  report: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface AnalyzeAssetResponse {
  cached: boolean;
  job_id: string | null;
  status: string;
  analysis: AssetAnalysisOut | null;
}

export interface RepairAssetResponse {
  job_id: string;
  status: string;
  source_version_id: string;
  target_version_id: string;
  target_version_number: number;
  operations: string[];
}

export function getAssetAnalysis(
  token: string,
  orgId: string,
  assetId: string,
  versionId?: string,
): Promise<AssetAnalysisOut> {
  const qs = versionId ? `?version_id=${encodeURIComponent(versionId)}` : "";
  return apiFetch<AssetAnalysisOut>(`/assets/${assetId}/analysis${qs}`, {
    token,
    orgId,
  });
}

export function triggerAssetAnalyze(
  token: string,
  orgId: string,
  assetId: string,
  input: { version_id?: string; force?: boolean } = {},
  idempotencyKey?: string,
): Promise<AnalyzeAssetResponse> {
  return apiFetch<AnalyzeAssetResponse>(`/assets/${assetId}:analyze`, {
    method: "POST",
    token,
    orgId,
    idempotencyKey,
    body: input,
  });
}

export function triggerAssetRepair(
  token: string,
  orgId: string,
  assetId: string,
  input: {
    version_id?: string;
    operations?: RepairOpName[];
    max_hole_edges?: number;
    min_component_face_ratio?: number;
  } = {},
  idempotencyKey?: string,
): Promise<RepairAssetResponse> {
  return apiFetch<RepairAssetResponse>(`/assets/${assetId}:repair`, {
    method: "POST",
    token,
    orgId,
    idempotencyKey,
    body: input,
  });
}

export type AssetClassName =
  | "humanoid"
  | "stylized_humanoid"
  | "quadruped"
  | "creature"
  | "prop"
  | "vehicle"
  | "environment"
  | "unknown";

export interface LandmarkPointOut {
  id: string;
  xyz: [number, number, number];
  confidence: number;
  method: string;
}

export interface PoseSummaryOut {
  pose: string;
  pose_confidence: number;
  up_axis: string;
  up_axis_confidence: number;
  facing: string;
  facing_confidence: number;
}

export interface AssetLandmarksOut {
  id: string;
  org_id: string;
  asset_id: string;
  asset_version_id: string;
  landmarks: LandmarkPointOut[];
  pose: PoseSummaryOut;
  model_name: string;
  model_version: string;
  input_sha256: string;
  schema_version: string;
  created_at: string;
  updated_at: string;
}

export interface ClassificationOverrideRequest {
  classification: AssetClassName;
  version_id?: string;
  note?: string;
}

export interface AssetClassificationOut {
  id: string;
  org_id: string;
  asset_id: string;
  asset_version_id: string;
  effective_class: string;
  predicted_class: string;
  probabilities: Record<string, number>;
  confidence: number;
  temperature: number;
  is_ood: boolean;
  ood: Record<string, unknown>;
  user_override_class: string | null;
  is_user_override: boolean;
  override_by_user_id: string | null;
  override_note: string | null;
  model_name: string;
  model_version: string;
  input_sha256: string;
  schema_version: string;
  created_at: string;
  updated_at: string;
}

export function getAssetLandmarks(
  token: string,
  orgId: string,
  assetId: string,
  versionId?: string,
): Promise<AssetLandmarksOut> {
  const qs = versionId ? `?version_id=${encodeURIComponent(versionId)}` : "";
  return apiFetch<AssetLandmarksOut>(`/assets/${assetId}/landmarks${qs}`, {
    token,
    orgId,
  });
}

export function getAssetClassification(
  token: string,
  orgId: string,
  assetId: string,
  versionId?: string,
): Promise<AssetClassificationOut> {
  const qs = versionId ? `?version_id=${encodeURIComponent(versionId)}` : "";
  return apiFetch<AssetClassificationOut>(`/assets/${assetId}/classification${qs}`, {
    token,
    orgId,
  });
}

export function overrideAssetClassification(
  token: string,
  orgId: string,
  assetId: string,
  input: ClassificationOverrideRequest,
): Promise<AssetClassificationOut> {
  return apiFetch<AssetClassificationOut>(`/assets/${assetId}/classification`, {
    method: "PUT",
    token,
    orgId,
    body: input,
  });
}

export interface EligibilityReasonOut {
  code: string;
  severity: "error" | "warn";
  message: string;
}

export interface RigEligibilityOut {
  eligible: boolean;
  repairable: boolean;
  status: "eligible" | "repair_required" | "ineligible";
  effective_class: string | null;
  class_confidence: number | null;
  is_ood: boolean;
  readiness_score: number | null;
  readiness_grade: string | null;
  pose: string | null;
  pose_confidence: number | null;
  reasons: EligibilityReasonOut[];
  warnings: EligibilityReasonOut[];
}

export interface CreateRigResponse {
  rig_id: string;
  job_id: string;
  status: string;
  template: string;
  rollout_mode: string;
  eligibility: RigEligibilityOut;
}

export interface ConsentOut {
  id: string;
  org_id: string;
  user_id: string;
  scope: string;
  granted: boolean;
  policy_version: string;
  granted_at: string | null;
  revoked_at: string | null;
  updated_at: string;
}

export function getRigEligibility(
  token: string,
  orgId: string,
  assetId: string,
  versionId?: string,
): Promise<RigEligibilityOut> {
  const qs = versionId ? `?version_id=${encodeURIComponent(versionId)}` : "";
  return apiFetch<RigEligibilityOut>(`/assets/${assetId}/rig-eligibility${qs}`, {
    token,
    orgId,
  });
}

export function createRigJob(
  token: string,
  orgId: string,
  assetId: string,
  input: {
    version_id?: string;
    template?: "H-Core" | "H-Full";
    allow_repairable?: boolean;
    allow_non_canonical_pose?: boolean;
  },
  idempotencyKey?: string,
): Promise<CreateRigResponse> {
  return apiFetch<CreateRigResponse>(`/assets/${assetId}/rigs`, {
    method: "POST",
    token,
    orgId,
    idempotencyKey,
    body: input,
  });
}

export function getConsents(token: string, orgId: string): Promise<ConsentOut[]> {
  return apiFetch<ConsentOut[]>("/consents", { token, orgId });
}

export function updateConsent(
  token: string,
  orgId: string,
  input: { scope: string; granted: boolean; policy_version?: string },
): Promise<ConsentOut> {
  return apiFetch<ConsentOut>("/consents", {
    method: "PUT",
    token,
    orgId,
    body: input,
  });
}
