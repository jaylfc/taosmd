import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import type { A2AMessage, Channel } from "../types";
import { MessageThread } from "./A2AView";
import { getMessages } from "../api";

vi.mock("../api", () => ({
  getMessages: vi.fn(),
  getChannels: vi.fn(),
  getMembers: vi.fn(),
}));

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  closed = false;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  close() {
    this.closed = true;
  }
}

function makeChannel(name: string): Channel {
  return { channel: name, message_count: 1, members: [], created_ts: 900, last_ts: 1000 };
}

function makeMsg(id: number, body: string): A2AMessage {
  return { id, ts: 1000 + id, from: "agent", body, thread: "t" };
}

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  FakeEventSource.instances = [];
  vi.unstubAllGlobals();
});

describe("MessageThread channel switch", () => {
  it("keeps the current channel when an earlier channel resolves late", async () => {
    const a = deferred<A2AMessage[]>();
    const b = deferred<A2AMessage[]>();
    const getMessagesMock = vi.mocked(getMessages);
    getMessagesMock.mockImplementation((channel: string) => {
      if (channel === "a") return a.promise;
      if (channel === "b") return b.promise;
      return Promise.resolve([]);
    });
    vi.stubGlobal("EventSource", FakeEventSource);
    const onStatusChange = vi.fn();

    const { rerender } = render(
      <MessageThread channel={makeChannel("a")} onStatusChange={onStatusChange} />,
    );
    rerender(<MessageThread channel={makeChannel("b")} onStatusChange={onStatusChange} />);

    b.resolve([makeMsg(2, "from b")]);
    await waitFor(() => {
      expect(screen.getByText("from b")).toBeTruthy();
    });

    a.resolve([makeMsg(1, "from a")]);
    await act(async () => {});

    expect(screen.getByText("from b")).toBeTruthy();
    expect(screen.queryByText("from a")).toBeNull();
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(FakeEventSource.instances[0].url).toContain("thread=b");
    expect(FakeEventSource.instances[0].closed).toBe(false);
  });

  it("keeps the current channel when an earlier channel rejects late", async () => {
    const a = deferred<A2AMessage[]>();
    const b = deferred<A2AMessage[]>();
    const getMessagesMock = vi.mocked(getMessages);
    getMessagesMock.mockImplementation((channel: string) => {
      if (channel === "a") return a.promise;
      if (channel === "b") return b.promise;
      return Promise.resolve([]);
    });
    vi.stubGlobal("EventSource", FakeEventSource);
    const onStatusChange = vi.fn();

    const { rerender } = render(
      <MessageThread channel={makeChannel("a")} onStatusChange={onStatusChange} />,
    );
    rerender(<MessageThread channel={makeChannel("b")} onStatusChange={onStatusChange} />);

    b.resolve([makeMsg(2, "from b")]);
    await waitFor(() => {
      expect(screen.getByText("from b")).toBeTruthy();
    });

    a.reject(new Error("late a"));
    await act(async () => {});

    expect(screen.getByText("from b")).toBeTruthy();
    expect(screen.queryByText("late a")).toBeNull();
  });

  it("does not open a stream when unmounted before history resolves", async () => {
    const a = deferred<A2AMessage[]>();
    const getMessagesMock = vi.mocked(getMessages);
    getMessagesMock.mockImplementation(() => a.promise);
    vi.stubGlobal("EventSource", FakeEventSource);
    const onStatusChange = vi.fn();

    const { unmount } = render(
      <MessageThread channel={makeChannel("a")} onStatusChange={onStatusChange} />,
    );
    unmount();

    a.resolve([makeMsg(1, "from a")]);
    await act(async () => {});

    expect(FakeEventSource.instances).toHaveLength(0);
    expect(getMessagesMock).toHaveBeenCalledTimes(1);
  });
});
