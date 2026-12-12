import Link from "next/link";

export default function HomePage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col justify-center gap-6 px-6 py-16">
      <div className="space-y-2">
        <span className="inline-flex items-center rounded-full border border-emerald-700/70 bg-emerald-950/50 px-3 py-1 text-[11px] font-semibold uppercase tracking-widest text-emerald-300">
          Phase 1 &amp; 2 Complete
        </span>
        <h1 className="text-3xl font-bold tracking-tight">AI 3D Platform</h1>
        <p className="max-w-2xl text-sm text-neutral-300">
          Inspect geometry and topology in a Blender-style 3D viewport, run non-destructive
          mesh repairs, annotate 22 humanoid landmarks and skin weights, and manage
          org-scoped 3D projects.
        </p>
      </div>

      <div className="flex flex-wrap gap-3">
        <Link
          href="/viewer"
          className="rounded-md bg-sky-500 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-sky-400"
        >
          Open 3D Viewport
        </Link>
        <Link
          href="/annotate"
          className="rounded-md border border-emerald-600/80 bg-emerald-950/50 px-4 py-2 text-sm font-semibold text-emerald-200 hover:bg-emerald-900/50"
        >
          Annotation Studio
        </Link>
        <Link
          href="/projects"
          className="rounded-md bg-neutral-100 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-neutral-200"
        >
          Open Projects
        </Link>
        <Link
          href="/login"
          className="rounded-md border border-neutral-700 px-4 py-2 text-sm hover:bg-neutral-800"
        >
          Sign in
        </Link>
        <Link
          href="/register"
          className="rounded-md border border-neutral-700 px-4 py-2 text-sm hover:bg-neutral-800"
        >
          Create account
        </Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <Link
          href="/viewer"
          className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-4 transition hover:border-sky-600/70 hover:bg-neutral-900"
        >
          <h2 className="text-sm font-semibold text-neutral-100">Blender 3D Viewport</h2>
          <p className="mt-1 text-xs text-neutral-400">
            MMB/Shift+MMB navigation, 1/3/7/5 views, X-Ray &amp; wireframe overlays,
            precise 3D defect pins, floor grounding, and non-destructive Auto-fix.
          </p>
        </Link>
        <Link
          href="/annotate"
          className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-4 transition hover:border-emerald-600/70 hover:bg-neutral-900"
        >
          <h2 className="text-sm font-semibold text-neutral-100">Annotation Studio</h2>
          <p className="mt-1 text-xs text-neutral-400">
            Bounds-fitted 22 humanoid landmarks, L→R symmetry mirroring, skeleton
            joint rolls, K&le;4 skin weight painting, and automated QA export.
          </p>
        </Link>
        <Link
          href="/projects"
          className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-4 transition hover:border-neutral-600 hover:bg-neutral-900"
        >
          <h2 className="text-sm font-semibold text-neutral-100">Projects &amp; AI Pipeline</h2>
          <p className="mt-1 text-xs text-neutral-400">
            Org-scoped CRUD, search/sort/pagination, immutable asset versions, mesh
            classification, pose/up-axis detection, and landmarks API.
          </p>
        </Link>
      </div>
    </main>
  );
}
