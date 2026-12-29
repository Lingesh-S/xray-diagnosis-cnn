import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// Browser features that jsdom lacks and the app or Radix needs.
globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
window.scrollTo = () => {};
URL.createObjectURL = () => "blob:test";
URL.revokeObjectURL = () => {};
HTMLImageElement.prototype.decode = () => Promise.resolve();

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
