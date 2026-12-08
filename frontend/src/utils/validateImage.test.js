import { describe, expect, it } from 'vitest';
import { validateImageDimensions, validateImageFile } from './validateImage.js';

const file = (name, type, size = 100) => ({ name, type, size });

describe('validateImageFile', () => {
  it('accepts JPEG and PNG files under the upload limit', () => {
    expect(validateImageFile(file('retina.JPG', 'image/jpeg'))).toBeNull();
    expect(validateImageFile(file('retina.png', 'image/png'))).toBeNull();
  });

  it('rejects unsupported extensions and mismatched MIME types', () => {
    expect(validateImageFile(file('retina.gif', 'image/gif'))).toMatch(/JPG, JPEG, or PNG/);
    expect(validateImageFile(file('retina.png', 'image/jpeg'))).toMatch(/JPG, JPEG, or PNG/);
  });

  it('rejects empty files and files over 10 MB', () => {
    expect(validateImageFile(file('empty.png', 'image/png', 0))).toMatch(/empty/);
    expect(validateImageFile(file('large.png', 'image/png', 10 * 1024 * 1024 + 1))).toMatch(/10 MB/);
  });

  it('rejects invalid and excessively large image dimensions', () => {
    expect(validateImageDimensions(224, 224)).toBeNull();
    expect(validateImageDimensions(0, 224)).toMatch(/could not be read/);
    expect(validateImageDimensions(5000, 5001, 25_000_000)).toMatch(/pixel limit/);
  });
});
