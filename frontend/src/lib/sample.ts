export type Sample = "pneumonia" | "normal";

/** Two X-rays from the test set (Kermany et al., 2018, CC BY 4.0). */
export const SAMPLE_URLS: Record<Sample, string> = {
  pneumonia: "/samples/pneumonia.jpeg",
  normal: "/samples/normal.jpeg",
};

/** A bundled X-ray as a file, so that it goes through the same path as an upload. */
export async function fetchSample(sample: Sample): Promise<File> {
  const response = await fetch(SAMPLE_URLS[sample]);
  if (!response.ok) throw new Error("The sample X-ray could not be loaded.");
  return new File([await response.blob()], `sample-${sample}.jpeg`, { type: "image/jpeg" });
}
