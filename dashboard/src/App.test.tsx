import { beforeEach, describe, it, expect } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { App } from "./App";
import { mockFetch } from "../tests/setup";

function tab(id: string) {
  return document.getElementById(`tab-${id}`)!;
}

function panel(id: string) {
  return document.getElementById(`panel-${id}`);
}

describe("App sidebar keyboard nav", () => {
  beforeEach(() => {
    mockFetch((url) => {
      if (String(url).includes("/graph")) {
        return {
          body: {
            nodes: [
              { id: "n1", name: "Alice", type: "person", degree: 2 },
              { id: "n2", name: "Bob", type: "project", degree: 1 },
            ],
            edges: [],
            capped: false,
            total_nodes: 2,
            total_edges: 0,
          },
        };
      }
      return { body: { status: "ok", version: "0.1.0" } };
    });
  });

  it("moves focus between tabs with arrow keys and changes the view", () => {
    render(<App />);
    const home = tab("home");
    const memory = tab("memory");
    home.focus();
    expect(document.activeElement).toBe(home);

    fireEvent.keyDown(home, { key: "ArrowDown" });
    expect(document.activeElement).toBe(memory);
    expect(panel("memory")).not.toBeNull();
    expect(panel("home")).toBeNull();

    fireEvent.keyDown(memory, { key: "ArrowUp" });
    expect(document.activeElement).toBe(home);
    expect(panel("home")).not.toBeNull();
  });

  it("Home jumps to the first tab and End to the last", () => {
    render(<App />);
    tab("memory").focus();
    fireEvent.keyDown(tab("memory"), { key: "End" });
    expect(document.activeElement).toBe(tab("settings"));
    expect(panel("settings")).not.toBeNull();

    fireEvent.keyDown(tab("settings"), { key: "Home" });
    expect(document.activeElement).toBe(tab("home"));
    expect(panel("home")).not.toBeNull();
  });

  it("ArrowUp from the first tab wraps to the last", () => {
    render(<App />);
    tab("home").focus();
    fireEvent.keyDown(tab("home"), { key: "ArrowUp" });
    expect(document.activeElement).toBe(tab("settings"));
    expect(panel("settings")).not.toBeNull();
  });

  it("clicking a tab focuses it and opens its view", () => {
    render(<App />);
    fireEvent.click(tab("explorer"));
    expect(document.activeElement).toBe(tab("explorer"));
    expect(panel("explorer")).not.toBeNull();
  });
});
