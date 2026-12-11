import { afterEach, describe, expect, it } from "vitest";
import { getApiBaseUrl } from "../src/lib/env";

describe("getApiBaseUrl", () => {
  const original = process.env.NEXT_PUBLIC_API_URL;

  afterEach(() => {
    if (original === undefined) {
      delete process.env.NEXT_PUBLIC_API_URL;
    } else {
      process.env.NEXT_PUBLIC_API_URL = original;
    }
  });

  it("defaults to localhost /v1 when unset", () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    expect(getApiBaseUrl()).toBe("http://localhost:8000/v1");
  });

  it("trims trailing slashes", () => {
    process.env.NEXT_PUBLIC_API_URL = "https://api.example.com/v1///";
    expect(getApiBaseUrl()).toBe("https://api.example.com/v1");
  });
});
