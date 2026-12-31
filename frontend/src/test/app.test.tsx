import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";

import { App } from "@/App";
import type { ModelInfo } from "@/lib/api";

const model: ModelInfo = {
  id: "mobilenetv2_ft",
  name: "MobileNetV2 (fine-tuned)",
  size_bytes: 1,
  modified_at: "2026-01-01T00:00:00Z",
  default_threshold: 0.81,
  threshold_tuned: true,
  evaluation: null,
};

function stubServer(models: ModelInfo[], predict: () => Response) {
  vi.stubGlobal("fetch", async (path: string) => {
    if (path === "/api/models") return Response.json({ models, pretrained_release: "v1.0.0" });
    if (path === "/api/models/pretrained") {
      return Response.json({ models: [model], pretrained_release: "v1.0.0" });
    }
    return predict();
  });
}

const xray = () => new File(["x"], "xray.png", { type: "image/png" });

test("upload, analyze, then move the threshold past the score", async () => {
  const user = userEvent.setup();
  stubServer([model], () =>
    Response.json({
      model_id: model.id,
      label: "PNEUMONIA",
      confidence: 0.82,
      pneumonia_probability: 0.82,
      threshold: 0.81,
      heatmap: { image: "data:image/png;base64,", explains: "PNEUMONIA" },
    }),
  );
  render(<App />);

  await user.upload(await screen.findByLabelText("Chest X-ray image"), xray());
  await user.click(await screen.findByRole("button", { name: "Analyze X-ray" }));
  expect(await screen.findByText("Pneumonia")).toBeTruthy();
  expect(screen.getByText("82.0% confidence")).toBeTruthy();

  screen.getByRole("slider", { name: "Pneumonia threshold" }).focus();
  await user.keyboard("{ArrowRight}{ArrowRight}");
  expect(screen.getByText("Normal")).toBeTruthy();
  expect(screen.getByText("18.0% confidence")).toBeTruthy();

  await user.click(screen.getByRole("button", { name: "Reset to 81%" }));
  expect(screen.getByText("Pneumonia")).toBeTruthy();
});

test("a failed analysis explains itself and can be retried", async () => {
  const user = userEvent.setup();
  stubServer([model], () =>
    Response.json({ error: { code: "x", message: "This image is damaged." } }, { status: 422 }),
  );
  render(<App />);

  await user.upload(await screen.findByLabelText("Chest X-ray image"), xray());
  await user.click(await screen.findByRole("button", { name: "Analyze X-ray" }));
  expect(await screen.findByText("This image is damaged.")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
});

test("without a model, offers the download and then the upload", async () => {
  const user = userEvent.setup();
  stubServer([], () => Response.error());
  render(<App />);

  await user.click(await screen.findByRole("button", { name: "Download pretrained model" }));
  expect(await screen.findByLabelText("Chest X-ray image")).toBeTruthy();
});
