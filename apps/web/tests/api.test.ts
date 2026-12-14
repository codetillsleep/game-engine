import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildProjectsQuery,
  createProject,
  getAssetClassification,
  getAssetLandmarks,
  getRigEligibility,
  overrideAssetClassification,
  ProblemError,
  triggerAssetRepair,
  updateConsent,
} from "../src/lib/api";

describe("buildProjectsQuery", () => {
  it("defaults to updated_at_desc and 24 items per page", () => {
    expect(buildProjectsQuery()).toBe("sort=updated_at_desc&limit=24");
  });

  it("includes trimmed search, cursor, sort, and include_deleted", () => {
    const qs = buildProjectsQuery({
      search: "  hero rig ",
      sort: "name_asc",
      limit: 24,
      cursor: "abc123",
      includeDeleted: true,
    });
    expect(qs).toBe(
      "search=hero+rig&sort=name_asc&limit=24&cursor=abc123&include_deleted=true",
    );
  });
});

describe("api client error and idempotency handling", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("forwards Idempotency-Key and parses RFC 9457 ProblemError", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          title: "Conflict",
          status: 409,
          detail: "Idempotency-Key mismatch",
          trace_id: "0123456789abcdef0123456789abcdef",
        }),
        {
          status: 409,
          headers: { "content-type": "application/problem+json" },
        },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      createProject("tok", "org-1", { name: "Test", description: "" }, "idem-123"),
    ).rejects.toMatchObject({
      name: "ProblemError",
      status: 409,
      message: "Idempotency-Key mismatch",
      traceId: "0123456789abcdef0123456789abcdef",
    } satisfies Partial<ProblemError>);

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect((init.headers as Record<string, string>)["Idempotency-Key"]).toBe("idem-123");
    expect((init.headers as Record<string, string>)["X-Org-Id"]).toBe("org-1");
  });

  it("posts selected repair operations to /assets/{id}:repair with Idempotency-Key", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          job_id: "job-1",
          status: "queued",
          source_version_id: "v1",
          target_version_id: "v2",
          target_version_number: 2,
          operations: ["drop_degenerate", "fix_winding"],
        }),
        { status: 202, headers: { "content-type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const res = await triggerAssetRepair(
      "tok",
      "org-1",
      "asset-9",
      { operations: ["drop_degenerate", "fix_winding"] },
      "rep-idem-9",
    );
    expect(res.target_version_number).toBe(2);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain("/assets/asset-9:repair");
    expect((init.headers as Record<string, string>)["Idempotency-Key"]).toBe("rep-idem-9");
  });

  it("fetches asset landmarks, classification, and submits PUT classification overrides", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "lm-1",
            org_id: "org-1",
            asset_id: "asset-9",
            asset_version_id: "v2",
            landmarks: [{ id: "head_top", xyz: [0, 1.76, 0.01], confidence: 0.94, method: "predicted" }],
            pose: {
              pose: "t_pose",
              pose_confidence: 0.91,
              up_axis: "+Y",
              up_axis_confidence: 0.99,
              facing: "+Z",
              facing_confidence: 0.96,
            },
            model_name: "landmark_mlp",
            model_version: "0.1.0",
            input_sha256: "abc",
            schema_version: "1.0.0",
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "cls-1",
            org_id: "org-1",
            asset_id: "asset-9",
            asset_version_id: "v2",
            effective_class: "humanoid",
            predicted_class: "humanoid",
            probabilities: { humanoid: 0.92 },
            confidence: 0.92,
            temperature: 1.0,
            is_ood: false,
            ood: {},
            user_override_class: null,
            is_user_override: false,
            override_by_user_id: null,
            override_note: null,
            model_name: "pointnet2",
            model_version: "0.1.0",
            input_sha256: "abc",
            schema_version: "1.0.0",
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "cls-1",
            org_id: "org-1",
            asset_id: "asset-9",
            asset_version_id: "v2",
            effective_class: "stylized_humanoid",
            predicted_class: "humanoid",
            probabilities: { humanoid: 0.92 },
            confidence: 0.92,
            temperature: 1.0,
            is_ood: false,
            ood: {},
            user_override_class: "stylized_humanoid",
            is_user_override: true,
            override_by_user_id: "user-1",
            override_note: "Cartoon proportions",
            model_name: "pointnet2",
            model_version: "0.1.0",
            input_sha256: "abc",
            schema_version: "1.0.0",
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      );
    vi.stubGlobal("fetch", fetchMock);

    const lm = await getAssetLandmarks("tok", "org-1", "asset-9", "v2");
    expect(lm.pose.pose).toBe("t_pose");
    expect((fetchMock.mock.calls[0] as [string])[0]).toContain(
      "/assets/asset-9/landmarks?version_id=v2",
    );

    const cls = await getAssetClassification("tok", "org-1", "asset-9");
    expect(cls.effective_class).toBe("humanoid");
    expect((fetchMock.mock.calls[1] as [string])[0]).toContain(
      "/assets/asset-9/classification",
    );

    const overridden = await overrideAssetClassification("tok", "org-1", "asset-9", {
      classification: "stylized_humanoid",
      version_id: "v2",
      note: "Cartoon proportions",
    });
    expect(overridden.effective_class).toBe("stylized_humanoid");
    expect(overridden.is_user_override).toBe(true);
    const [, putInit] = fetchMock.mock.calls[2] as [string, RequestInit];
    expect(putInit.method).toBe("PUT");
  });

  it("queries rig eligibility and updates explicit opt-in consent state", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            eligible: true,
            repairable: false,
            status: "eligible",
            effective_class: "humanoid",
            class_confidence: 0.94,
            is_ood: false,
            readiness_score: 92,
            readiness_grade: "ready",
            pose: "t_pose",
            pose_confidence: 0.91,
            reasons: [],
            warnings: [],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "consent-1",
            org_id: "org-1",
            user_id: "user-1",
            scope: "rig_correction_capture",
            granted: true,
            policy_version: "2026-12-v1",
            granted_at: "2026-12-14T00:00:00Z",
            revoked_at: null,
            updated_at: "2026-12-14T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      );
    vi.stubGlobal("fetch", fetchMock);

    const elig = await getRigEligibility("tok", "org-1", "asset-7", "v3");
    expect(elig.eligible).toBe(true);
    expect(elig.status).toBe("eligible");
    expect((fetchMock.mock.calls[0] as [string])[0]).toContain(
      "/assets/asset-7/rig-eligibility?version_id=v3",
    );

    const consent = await updateConsent("tok", "org-1", {
      scope: "rig_correction_capture",
      granted: true,
    });
    expect(consent.granted).toBe(true);
    const [consentUrl, consentInit] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(consentUrl).toContain("/consents");
    expect(consentInit.method).toBe("PUT");
  });
});
