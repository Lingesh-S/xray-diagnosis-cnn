export const ACCEPTED_TYPES = ["image/jpeg", "image/png"];
export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;

export interface XrayImage {
  file: File;
  /** Object URL of the file. Release it with `URL.revokeObjectURL`. */
  url: string;
  width: number;
  height: number;
}

/** Check and decode a chosen file. Rejects with a message that can be shown as is. */
export async function readImage(file: File): Promise<XrayImage> {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    throw new Error(`${file.name} is not a JPEG or PNG image.`);
  }
  if (file.size > MAX_IMAGE_BYTES) {
    throw new Error(`${file.name} is larger than 20 MB.`);
  }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return { file, url, width: image.naturalWidth, height: image.naturalHeight };
  } catch {
    URL.revokeObjectURL(url);
    throw new Error(`${file.name} is damaged and could not be opened.`);
  }
}
