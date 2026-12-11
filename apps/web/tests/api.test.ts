import { afterEach, describe, expect, it, vi } from "vitest";
import { buildProjectsQuery, createProject, ProblemError } from "../src/lib/api";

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
});
