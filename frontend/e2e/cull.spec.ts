import { expect, test } from '@playwright/test';

test('scan a folder, then cull it with the keyboard', async ({ page, request }) => {
  const problems: string[] = [];
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  page.on('response', (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));

  await page.goto('/');
  await page.getByLabel('Folder path').fill((await (await request.get('/test/folder')).json()) as string);
  await page.getByRole('button', { name: 'Scan folder' }).click();

  const frames = page.locator('.frame');
  await expect(page.getByRole('button', { name: /^All photos/ })).toContainText('41');
  await expect(page.getByRole('heading', { name: /^Sunday,? 1 March 2026$/ })).toBeVisible();
  // Pictures must really load, not only be requested.
  await expect.poll(() => frames.first().locator('img').evaluate((i: HTMLImageElement) => i.naturalWidth)).toBeGreaterThan(100);

  await frames.first().click();
  await page.keyboard.press('p');
  await page.keyboard.press('x');
  await expect(page.locator('.frame[data-mark=pick]')).toHaveCount(1);
  await expect(page.locator('.frame[data-mark=reject]')).toHaveCount(1);
  await expect(page.locator('.frame:focus')).toHaveAttribute('aria-current', 'true'); // focus moves with the selection
  await page.keyboard.press('z');
  await expect(page.locator('.frame[data-mark=reject]')).toHaveCount(0);

  await page.keyboard.press(' ');
  const loupe = page.getByRole('dialog');
  await expect(loupe).toBeVisible();
  await expect.poll(() => loupe.locator('img').evaluate((i: HTMLImageElement) => i.naturalWidth)).toBeGreaterThan(500);
  await page.keyboard.press('Escape');
  await expect(loupe).toBeHidden();

  await page.getByRole('button', { name: /^Soft/ }).click();
  await expect(frames).toHaveCount(1);
  await page.getByRole('button', { name: /^Similar shots/ }).click();
  await expect(frames).toHaveCount(2);

  await page.getByRole('button', { name: /^Picks/ }).click();
  const download = page.waitForEvent('download');
  await page.getByLabel(/^Export/).selectOption('csv');
  expect((await download).suggestedFilename()).toBe('lightsift.csv');

  await page.reload(); // decisions are stored, not only shown
  await expect(page.locator('.frame[data-mark=pick]')).toHaveCount(1);
  expect(problems).toEqual([]);
});

test('a wrong folder gives a useful message', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Add folder' }).click();
  await page.getByLabel('Folder path').fill('Z:\\does\\not\\exist');
  await page.getByRole('button', { name: 'Scan folder' }).click();
  await expect(page.getByRole('alert')).toContainText('does not exist');
});

for (const [width, height] of [[390, 844], [820, 1180]] as const) {
  test(`no sideways scrolling at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto('/');
    await expect(page.locator('.frame').first()).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  });
}
