const MAX_BYTES = 10 * 1024 * 1024;
const ACCEPTED = new Map([
  ['.jpg', 'image/jpeg'],
  ['.jpeg', 'image/jpeg'],
  ['.png', 'image/png'],
]);

export function validateImageFile(file) {
  if (!file) return 'Choose an image to continue.';
  const extension = `.${file.name.split('.').pop()?.toLowerCase() || ''}`;
  const expectedMime = ACCEPTED.get(extension);
  if (!expectedMime || file.type !== expectedMime) return 'Choose a valid JPG, JPEG, or PNG image.';
  if (file.size <= 0) return 'This image file is empty.';
  if (file.size > MAX_BYTES) return 'Image must be 10 MB or smaller.';
  return null;
}

export function validateImageDimensions(width, height, maxPixels = 25_000_000) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return 'The image dimensions could not be read.';
  }
  if (width * height > maxPixels) return `Image dimensions exceed the supported ${maxPixels.toLocaleString()}-pixel limit.`;
  return null;
}

export const MAX_IMAGE_BYTES = MAX_BYTES;
