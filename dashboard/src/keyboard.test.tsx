import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { App } from "./App";

const GRAPH = {
  nodes: [
    { id: "n 1", name: "Rex", type: "dog", degree: 2 },
    { id: "n2", name: "Ann", type: "person", degree: 1 },
  ],
  edges: [],
  capped: false,
  total_nodes: 2,
  total_edges: 0,
};

beforeEach(() => {
  window.matchMedia ??= (() => ({
    matches: false, addEventListener() {}, removeEventListener() {},
  })) as unknown as typeof window.matchMedia;
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const path = String(url).split("?")[0];
    const body = path === "/graph" ? GRAPH : path === "/health" ? { status: "ok", version: "0" } : {};
    return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const press = (key: string) => fireEvent.keyDown(document.activeElement!, { key });
const tabs = () => within(screen.getByRole("tablist")).getAllByRole("tab");
const focusedTab = () => document.activeElement?.id;

it("moves between sidebar views with the arrow keys, Home and End", () => {
  render(<App />);
  tabs()[0].focus();
  press("ArrowDown");
  expect(focusedTab()).toBe("tab-memory");
  expect(document.getElementById("panel-memory")).not.toBeNull();
  press("End");
  expect(focusedTab()).toBe("tab-settings");
  press("ArrowDown");
  expect(focusedTab()).toBe("tab-home");
  press("ArrowUp");
  expect(focusedTab()).toBe("tab-settings");
  press("Home");
  expect(focusedTab()).toBe("tab-home");
});

it("keeps one sidebar tab in the page Tab order", () => {
  render(<App />);
  tabs()[0].focus();
  press("ArrowDown");
  expect(tabs().filter((t) => t.tabIndex === 0).map((t) => t.id)).toEqual(["tab-memory"]);
});

async function openExplorer() {
  render(<App />);
  fireEvent.click(document.getElementById("tab-explorer")!);
  const graph = await screen.findByRole("application", { name: "Knowledge graph view" });
  const view = () => graph.querySelector("svg g")!.getAttribute("transform");
  return { graph, view };
}

it("pans, zooms and resets the graph from the keyboard", async () => {
  const { graph, view } = await openExplorer();
  expect(graph.tabIndex).toBe(0);
  graph.focus();
  press("ArrowRight");
  press("ArrowDown");
  expect(view()).toBe("translate(40,40) scale(1)");
  press("+");
  expect(view()).toBe("translate(40,40) scale(1.15)");
  press("-");
  press("ArrowLeft");
  press("ArrowUp");
  expect(view()).toMatch(/^translate\(0,0\) scale\((1|0\.9999\d*)\)$/);
  press("+");
  press("0");
  expect(view()).toBe("translate(0,0) scale(1)");
});

it("never traps Tab, and leaves browser shortcuts alone", async () => {
  const { graph, view } = await openExplorer();
  // fireEvent returns false when the handler called preventDefault.
  expect(fireEvent.keyDown(graph, { key: "Tab" })).toBe(true);
  expect(fireEvent.keyDown(graph, { key: "Tab", shiftKey: true })).toBe(true);
  expect(fireEvent.keyDown(graph, { key: "+", ctrlKey: true })).toBe(true);
  expect(view()).toBe("translate(0,0) scale(1)");
});

it("opens an entity from the Entity list and clears it with Escape", async () => {
  const { graph } = await openExplorer();
  const picker = screen.getByRole("combobox", { name: "Entity" }) as HTMLSelectElement;
  expect([...picker.options].map((o) => o.text)).toEqual([
    "None selected", "Ann (person, 1 links)", "Rex (dog, 2 links)"]);
  fireEvent.change(picker, { target: { value: "n 1" } });
  expect(picker.value).toBe("n 1");
  expect(graph.querySelector('circle[stroke="var(--ink)"]')).not.toBeNull();
  graph.focus();
  press("Escape");
  expect(picker.value).toBe("");
  expect(graph.querySelector('circle[stroke="var(--ink)"]')).toBeNull();
});
