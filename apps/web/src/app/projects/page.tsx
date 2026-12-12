"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { type FormEvent, useCallback, useEffect, useState } from "react";
import {
  createProject,
  deleteProject,
  fetchMe,
  listProjects,
  logoutAccount,
  type OrgMembershipOut,
  ProblemError,
  type ProjectOut,
  type ProjectSort,
  refreshSession,
  restoreProject,
} from "@/lib/api";

export default function ProjectsPage() {
  const router = useRouter();
  const [token, setToken] = useState<string>("");
  const [orgs, setOrgs] = useState<OrgMembershipOut[]>([]);
  const [orgId, setOrgId] = useState<string>("");
  const [projects, setProjects] = useState<ProjectOut[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [hasMore, setHasMore] = useState(false);

  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<ProjectSort>("updated_at_desc");
  const [includeDeleted, setIncludeDeleted] = useState(false);

  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadProjects = useCallback(
    async (authToken: string, activeOrgId: string, cursor: string | null, append: boolean) => {
      const page = await listProjects(authToken, activeOrgId, {
        search,
        sort,
        limit: 24,
        cursor,
        includeDeleted,
      });
      setProjects((prev) => (append ? [...prev, ...page.items] : page.items));
      setNextCursor(page.next_cursor);
      setHasMore(page.has_more);
    },
    [includeDeleted, search, sort],
  );

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      setLoading(true);
      setError(null);
      try {
        let currentToken = window.sessionStorage.getItem("ai3d_access_token") ?? "";
        let storedOrg = window.sessionStorage.getItem("ai3d_org_id") ?? "";
        if (!currentToken) {
          const refreshed = await refreshSession();
          currentToken = refreshed.access_token;
          storedOrg = refreshed.default_org_id;
          window.sessionStorage.setItem("ai3d_access_token", currentToken);
          window.sessionStorage.setItem("ai3d_org_id", storedOrg);
        }
        const me = await fetchMe(currentToken);
        const resolvedOrg = storedOrg || me.orgs[0]?.org_id || "";
        if (!cancelled) {
          setToken(currentToken);
          setOrgs(me.orgs);
          setOrgId(resolvedOrg);
        }
      } catch {
        if (!cancelled) {
          router.push("/login");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [router]);

  useEffect(() => {
    if (!token || !orgId) return;
    let cancelled = false;
    async function refreshList() {
      setError(null);
      try {
        await loadProjects(token, orgId, null, false);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof ProblemError ? err.message : "Failed to load projects.");
        }
      }
    }
    void refreshList();
    return () => {
      cancelled = true;
    };
  }, [loadProjects, orgId, token]);

  async function handleCreate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!token || !orgId) return;
    setError(null);
    try {
      const idemKey = crypto.randomUUID();
      await createProject(token, orgId, { name: newName, description: newDesc }, idemKey);
      setNewName("");
      setNewDesc("");
      await loadProjects(token, orgId, null, false);
    } catch (err) {
      setError(err instanceof ProblemError ? err.message : "Failed to create project.");
    }
  }

  async function handleDelete(projectId: string) {
    if (!token || !orgId) return;
    setError(null);
    try {
      await deleteProject(token, orgId, projectId);
      await loadProjects(token, orgId, null, false);
    } catch (err) {
      setError(err instanceof ProblemError ? err.message : "Failed to delete project.");
    }
  }

  async function handleRestore(projectId: string) {
    if (!token || !orgId) return;
    setError(null);
    try {
      await restoreProject(token, orgId, projectId);
      await loadProjects(token, orgId, null, false);
    } catch (err) {
      setError(err instanceof ProblemError ? err.message : "Failed to restore project.");
    }
  }

  async function handleLogout() {
    await logoutAccount();
    window.sessionStorage.removeItem("ai3d_access_token");
    window.sessionStorage.removeItem("ai3d_org_id");
    router.push("/login");
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-6 px-6 py-10">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-800 pb-4">
        <div>
          <h1 className="text-2xl font-bold">Projects</h1>
          <p className="text-xs text-neutral-400">
            Org-scoped workspaces with 30-day soft-delete recovery.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Link
            href="/viewer"
            className="rounded-md border border-sky-700 bg-sky-950/50 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-900/50"
          >
            3D Viewport
          </Link>
          <Link
            href="/annotate"
            className="rounded-md border border-emerald-700 bg-emerald-950/50 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-900/50"
          >
            Annotate
          </Link>

          {orgs.length > 0 ? (
            <select
              aria-label="Active organization"
              value={orgId}
              onChange={(e) => {
                setOrgId(e.target.value);
                window.sessionStorage.setItem("ai3d_org_id", e.target.value);
              }}
              className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-1.5 text-xs"
            >
              {orgs.map((org) => (
                <option key={org.org_id} value={org.org_id}>
                  {org.org_name} ({org.role})
                </option>
              ))}
            </select>
          ) : null}

          <button
            type="button"
            onClick={handleLogout}
            className="rounded-md border border-neutral-700 px-3 py-1.5 text-xs hover:bg-neutral-800"
          >
            Sign out
          </button>
        </div>
      </header>

      {error ? (
        <div
          role="alert"
          className="rounded-md border border-red-800 bg-red-950/60 px-3 py-2 text-sm text-red-200"
        >
          {error}
        </div>
      ) : null}

      <form
        onSubmit={handleCreate}
        className="grid gap-3 rounded-lg border border-neutral-800 bg-neutral-900/50 p-4 sm:grid-cols-[1fr_1.5fr_auto]"
      >
        <input
          type="text"
          required
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          placeholder="New project name"
          className="rounded-md border border-neutral-700 bg-neutral-950 px-3 py-2 text-sm"
        />
        <input
          type="text"
          value={newDesc}
          onChange={(e) => setNewDesc(e.target.value)}
          placeholder="Description (optional)"
          className="rounded-md border border-neutral-700 bg-neutral-950 px-3 py-2 text-sm"
        />
        <button
          type="submit"
          className="rounded-md bg-neutral-100 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-neutral-200"
        >
          Create
        </button>
      </form>

      <div className="flex flex-wrap items-center gap-3">
        <input
          type="search"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search projects..."
          className="min-w-56 flex-1 rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-sm"
        />
        <select
          aria-label="Sort projects"
          value={sort}
          onChange={(e) => setSort(e.target.value as ProjectSort)}
          className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-sm"
        >
          <option value="updated_at_desc">Recently updated</option>
          <option value="created_at_desc">Newest created</option>
          <option value="name_asc">Name (A–Z)</option>
          <option value="name_desc">Name (Z–A)</option>
        </select>
        <label className="flex items-center gap-2 text-xs text-neutral-300">
          <input
            type="checkbox"
            checked={includeDeleted}
            onChange={(e) => setIncludeDeleted(e.target.checked)}
          />
          Show deleted (30-day trash)
        </label>
      </div>

      {loading ? (
        <p className="text-sm text-neutral-400">Loading workspace...</p>
      ) : projects.length === 0 ? (
        <div className="rounded-lg border border-dashed border-neutral-800 p-8 text-center text-sm text-neutral-400">
          No projects found. Create your first project above or{" "}
          <Link href="/login" className="underline">
            switch accounts
          </Link>
          .
        </div>
      ) : (
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {projects.map((project) => (
            <li
              key={project.id}
              className="flex flex-col justify-between gap-3 rounded-lg border border-neutral-800 bg-neutral-900/60 p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <h2 className="text-sm font-semibold">{project.name}</h2>
                  {project.deleted_at ? (
                    <span className="rounded bg-amber-950 px-1.5 py-0.5 text-[10px] text-amber-300">
                      Deleted
                    </span>
                  ) : null}
                </div>
                <p className="mt-1 text-xs text-neutral-400">
                  {project.description || "No description"}
                </p>
              </div>
              <div className="flex items-center justify-between text-xs text-neutral-500">
                <span>Updated {new Date(project.updated_at).toLocaleDateString()}</span>
                {project.deleted_at ? (
                  <button
                    type="button"
                    onClick={() => handleRestore(project.id)}
                    className="text-emerald-300 hover:underline"
                  >
                    Restore
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => handleDelete(project.id)}
                    className="text-red-300 hover:underline"
                  >
                    Delete
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}

      {hasMore && nextCursor ? (
        <button
          type="button"
          onClick={() => loadProjects(token, orgId, nextCursor, true)}
          className="self-center rounded-md border border-neutral-700 px-4 py-2 text-xs hover:bg-neutral-800"
        >
          Load more (24/page)
        </button>
      ) : null}
    </main>
  );
}
