import { beforeEach, vi } from "vitest";

type FetchRes = {
  ok?: boolean;
  status?: number;
  body?: unknown;
};

export const mockFetch = (resOrHandler: FetchRes | ((url: string) => FetchRes) = {}) => {
  const fn = vi.fn(async (url: string) => {
    const res =
      typeof resOrHandler === "function" ? await resOrHandler(url) : resOrHandler;
    return {
      ok: res.ok ?? true,
      status: res.status ?? 200,
      json: async () => res.body ?? {},
    } as unknown as Response;
  });
  globalThis.fetch = fn;
  return fn;
};

beforeEach(() => {
  mockFetch();
});
