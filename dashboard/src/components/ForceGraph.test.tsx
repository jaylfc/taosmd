import { describe, it, expect, vi } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { ForceGraph } from "./ForceGraph";
import type { GraphNode, GraphEdge } from "../types";

const nodes: GraphNode[] = [
  { id: "n1", name: "Alice", type: "person", degree: 2 },
  { id: "n2", name: "Bob", type: "project", degree: 1 },
];
const edges: GraphEdge[] = [];

function transformOf(svg: SVGSVGElement) {
  return svg.querySelector("g")?.getAttribute("transform") ?? null;
}

function scaleOf(svg: SVGSVGElement) {
  const m = /scale\(([^)]+)\)/.exec(transformOf(svg) ?? "");
  return m ? parseFloat(m[1]) : null;
}

function node(container: HTMLElement, id: string) {
  return container.querySelector(`#${id}`)!;
}

describe("ForceGraph keyboard", () => {
  it("pans with arrow keys", () => {
    const { container } = render(
      <ForceGraph nodes={nodes} edges={edges} onSelect={vi.fn()} />
    );
    const svg = container.querySelector("svg") as SVGSVGElement;
    svg.focus();
    expect(transformOf(svg)).toBe("translate(0,0) scale(1)");
    fireEvent.keyDown(svg, { key: "ArrowRight" });
    expect(transformOf(svg)).toBe("translate(40,0) scale(1)");
    fireEvent.keyDown(svg, { key: "ArrowDown" });
    expect(transformOf(svg)).toBe("translate(40,40) scale(1)");
    fireEvent.keyDown(svg, { key: "ArrowLeft" });
    expect(transformOf(svg)).toBe("translate(0,40) scale(1)");
    fireEvent.keyDown(svg, { key: "ArrowUp" });
    expect(transformOf(svg)).toBe("translate(0,0) scale(1)");
  });

  it("zooms with plus and minus", () => {
    const { container } = render(
      <ForceGraph nodes={nodes} edges={edges} onSelect={vi.fn()} />
    );
    const svg = container.querySelector("svg") as SVGSVGElement;
    expect(scaleOf(svg)).toBe(1);
    fireEvent.keyDown(svg, { key: "=" });
    expect(scaleOf(svg)).toBe(1.15);
    fireEvent.keyDown(svg, { key: "-" });
    expect(Math.abs(scaleOf(svg) ?? 0 - 1)).toBeLessThan(1e-6);
  });

  it("gives each node an accessible name", () => {
    const { container } = render(
      <ForceGraph nodes={nodes} edges={edges} onSelect={vi.fn()} />
    );
    const n1 = node(container, "node-n1");
    expect(n1.getAttribute("role")).toBe("button");
    expect(n1.getAttribute("aria-label")).toBe("Alice, person, 2 links");
    expect(n1.getAttribute("tabindex")).toBe("-1");
    expect(n1.getAttribute("aria-selected")).toBe("false");

    const n2 = node(container, "node-n2");
    expect(n2.getAttribute("aria-label")).toBe("Bob, project, 1 links");
  });

  it("cycles node focus with Tab and opens the focused node on Enter", () => {
    const onSelect = vi.fn();
    const { container } = render(
      <ForceGraph nodes={nodes} edges={edges} onSelect={onSelect} />
    );
    const svg = container.querySelector("svg") as SVGSVGElement;
    svg.focus();

    fireEvent.keyDown(svg, { key: "Tab" });
    expect(document.activeElement).toBe(node(container, "node-n1"));
    expect(node(container, "node-n1").getAttribute("tabindex")).toBe("0");

    fireEvent.keyDown(node(container, "node-n1"), { key: "Tab" });
    expect(document.activeElement).toBe(node(container, "node-n2"));

    fireEvent.keyDown(node(container, "node-n2"), { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith(nodes[1]);
  });

  it("clears the selection on Escape", () => {
    const onClear = vi.fn();
    const { container } = render(
      <ForceGraph nodes={nodes} edges={edges} onSelect={vi.fn()} onClear={onClear} />
    );
    const svg = container.querySelector("svg") as SVGSVGElement;
    fireEvent.keyDown(svg, { key: "Escape" });
    expect(onClear).toHaveBeenCalled();
  });
});
