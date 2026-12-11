"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { type FormEvent, useState } from "react";
import { ProblemError, registerAccount, startOAuth } from "@/lib/api";

export default function RegisterPage() {
  const router = useRouter();
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const auth = await registerAccount({
        display_name: displayName,
        email,
        password,
      });
      window.sessionStorage.setItem("ai3d_access_token", auth.access_token);
      window.sessionStorage.setItem("ai3d_org_id", auth.default_org_id);
      router.push("/projects");
    } catch (err) {
      setError(err instanceof ProblemError ? err.message : "Unable to register.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleOAuth(provider: "google" | "github") {
    setError(null);
    try {
      const { authorization_url } = await startOAuth(provider);
      window.location.assign(authorization_url);
    } catch (err) {
      setError(
        err instanceof ProblemError ? err.message : `Unable to start ${provider} sign-up.`,
      );
    }
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center gap-6 px-6 py-12">
      <div className="space-y-1">
        <h1 className="text-2xl font-bold">Create account</h1>
        <p className="text-sm text-neutral-400">
          Creates your personal workspace organization automatically.
        </p>
      </div>

      {error ? (
        <div
          role="alert"
          className="rounded-md border border-red-800 bg-red-950/60 px-3 py-2 text-sm text-red-200"
        >
          {error}
        </div>
      ) : null}

      <form onSubmit={handleSubmit} className="space-y-4">
        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-300">Display name</span>
          <input
            type="text"
            required
            value={displayName}
            onChange={(e) => setDisplayName(e.target.value)}
            className="w-full rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-sm"
            placeholder="Alex Rivera"
          />
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-300">Email</span>
          <input
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-sm"
            placeholder="you@studio.com"
          />
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-300">
            Password (min 8 characters)
          </span>
          <input
            type="password"
            required
            minLength={8}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-sm"
          />
        </label>

        <button
          type="submit"
          disabled={submitting}
          className="w-full rounded-md bg-neutral-100 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-neutral-200 disabled:opacity-60"
        >
          {submitting ? "Creating account..." : "Create account"}
        </button>
      </form>

      <div className="grid grid-cols-2 gap-3">
        <button
          type="button"
          onClick={() => handleOAuth("google")}
          className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-xs font-medium hover:bg-neutral-800"
        >
          Sign up with Google
        </button>
        <button
          type="button"
          onClick={() => handleOAuth("github")}
          className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2 text-xs font-medium hover:bg-neutral-800"
        >
          Sign up with GitHub
        </button>
      </div>

      <p className="text-center text-xs text-neutral-400">
        Already registered?{" "}
        <Link href="/login" className="text-neutral-100 underline">
          Sign in
        </Link>
      </p>
    </main>
  );
}
