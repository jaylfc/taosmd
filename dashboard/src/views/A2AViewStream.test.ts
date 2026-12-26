import { describe, expect, it, vi } from "vitest";
import { A2AMessage } from "../types";
import { handleStreamMessage, streamStart } from "./A2AView";

const T = 1000;

function streamMessage(id: string | number, ts: number): MessageEvent {
  return {
    data: JSON.stringify({ id, ts, from: "agent-a", body: "body-" + id, thread: "t-1" }),
  } as unknown as MessageEvent;
}

describe("streamStart", () => {
  it("entries (id 11, ts 1001) and then (id 10, ts 1002) with now 5000 give afterId 11 and since 1002", () => {
    const msgs = [{ id: 11, ts: 1001, from: "agent-a", body: "body-11", thread: "t-1" }, { id: 10, ts: 1002, from: "agent-a", body: "body-10", thread: "t-1" }];
    const result = streamStart(msgs, 5000);
    expect(result.afterId).toBe(11);
    expect(result.since).toBe(1002);
  });

  it("ids 11, \"abc\", 10 give afterId 11", () => {
    const msgs = [
      { id: 11, ts: 1001, from: "agent-a", body: "body-11", thread: "t-1" },
      { id: "abc", ts: 1002, from: "agent-a", body: "body-abc", thread: "t-1" },
      { id: 10, ts: 1003, from: "agent-a", body: "body-10", thread: "t-1" },
    ] as unknown as A2AMessage[];
    const result = streamStart(msgs, 5000);
    expect(result.afterId).toBe(11);
    expect(result.since).toBe(1003);
  });

  it("a list with only the id \"abc\" gives afterId null and since the ts of that entry", () => {
    const msgs = [{ id: "abc", ts: 1002, from: "agent-a", body: "body-abc", thread: "t-1" }] as unknown as A2AMessage[];
    const result = streamStart(msgs, 5000);
    expect(result.afterId).toBeNull();
    expect(result.since).toBe(1002);
  });

  it("an empty list with now 5000 gives afterId null and since 5000", () => {
    const msgs: A2AMessage[] = [];
    const result = streamStart(msgs, 5000);
    expect(result.afterId).toBeNull();
    expect(result.since).toBe(5000);
  });
});

describe("handleStreamMessage", () => {
  it("shows both live messages when ids arrive out of timestamp order", () => {
    const shownIdsRef = { current: new Set<string | number>() };
    const setMessages = vi.fn();
    const setNewIds = vi.fn();
    const scrollToBottom = vi.fn();

    // id 10 arrives at ts T+2, then id 11 arrives at ts T+1 (earlier ts).
    handleStreamMessage(streamMessage(10, T + 2), shownIdsRef, setMessages, setNewIds, scrollToBottom);
    handleStreamMessage(streamMessage(11, T + 1), shownIdsRef, setMessages, setNewIds, scrollToBottom);

    expect(setMessages).toHaveBeenCalledTimes(2);
    expect(setNewIds).toHaveBeenCalledTimes(2);
    expect(scrollToBottom).toHaveBeenCalledTimes(2);
    expect(shownIdsRef.current.has(10)).toBe(true);
    expect(shownIdsRef.current.has(11)).toBe(true);
  });

  it("shows a history message that arrives again on the stream only once", () => {
    const shownIdsRef = { current: new Set<string | number>([10]) }; // id 10 already in history
    const setMessages = vi.fn();
    const setNewIds = vi.fn();
    const scrollToBottom = vi.fn();

    handleStreamMessage(streamMessage(10, T + 2), shownIdsRef, setMessages, setNewIds, scrollToBottom);

    expect(setMessages).not.toHaveBeenCalled();
    expect(setNewIds).not.toHaveBeenCalled();
    expect(scrollToBottom).not.toHaveBeenCalled();
    expect(shownIdsRef.current.has(10)).toBe(true);
  });

  it("keeps showing newer ids after an older-id history message repeats", () => {
    const shownIdsRef = { current: new Set<string | number>([10]) };
    const setMessages = vi.fn();
    const setNewIds = vi.fn();
    const scrollToBottom = vi.fn();

    handleStreamMessage(streamMessage(10, T + 2), shownIdsRef, setMessages, setNewIds, scrollToBottom); // repeat: dropped
    handleStreamMessage(streamMessage(11, T + 1), shownIdsRef, setMessages, setNewIds, scrollToBottom); // new: shown despite earlier ts

    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(setNewIds).toHaveBeenCalledTimes(1);
    expect(scrollToBottom).toHaveBeenCalledTimes(1);
    expect(shownIdsRef.current.has(11)).toBe(true);
  });
});
