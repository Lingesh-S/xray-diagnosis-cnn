import { expect, test, vi } from "vitest";

import { fetchModels, type ModelInfo } from "@/lib/api";
import { readImage } from "@/lib/image";
import { defaultThreshold, readScore } from "@/lib/prediction";

test("readScore follows the threshold rule of the Python package", () => {
  expect(readScore(0.7, 0.5)).toMatchObject({ label: "Pneumonia", confidence: 0.7 });
  expect(readScore(0.8, 0.8).label).toBe("Pneumonia");
  const below = readScore(0.7, 0.8);
  expect(below.label).toBe("Normal");
  expect(below.confidence).toBeCloseTo(0.3);
});

test("defaultThreshold fits the slider", () => {
  const model = (value: number) => ({ default_threshold: value }) as ModelInfo;
  expect(defaultThreshold(model(0.8137))).toBe(0.81);
  expect(defaultThreshold(model(0.99))).toBe(0.95);
});

test("readImage rejects other file types", async () => {
  const pdf = new File(["x"], "scan.pdf", { type: "application/pdf" });
  await expect(readImage(pdf)).rejects.toThrow("scan.pdf is not a JPEG or PNG image.");
});

test("API failures carry a readable message", async () => {
  vi.stubGlobal("fetch", async () =>
    Response.json({ error: { code: "x", message: "Told by the server" } }, { status: 500 }),
  );
  await expect(fetchModels()).rejects.toThrow("Told by the server");

  vi.stubGlobal("fetch", async () => new Response("bad gateway", { status: 502 }));
  await expect(fetchModels()).rejects.toThrow("not responding");

  vi.stubGlobal("fetch", async () => {
    throw new TypeError("Failed to fetch");
  });
  await expect(fetchModels()).rejects.toThrow("not responding");
});
