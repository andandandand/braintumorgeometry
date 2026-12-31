// Run with Node and Playwright. This fixture requires no images or study data.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

test('one playback clock advances every view, pauses on seek and stops at the endpoint',
  async t => {
    const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
    t.after(() => browser.close());
    const page = await browser.newPage();
    await page.setContent(`
      <section id="brains"><label for="d">Day
        <input id="d" type="range" min="0" max="56" step="1" value="56">
      </label></section>
      <section id="rates"><label for="r">Day</label>
        <input id="r" type="range" min="1" max="56" step="1" value="56">
      </section>`);
    await page.addScriptTag({ path: path.join(__dirname, 'day_playback.js') });
    await page.clock.install();
    await page.clock.pauseAt(new Date(Date.now() + 2000));
    await page.evaluate(() => {
      const deck = new EventTarget();
      deck.on = deck.addEventListener;
      deck.getCurrentSlide = () => document.querySelector('section');
      const playback = createDayPlayback(deck);
      const slider = document.querySelector('#d');
      window.fixture = { deck, playback, ready: false, days: [] };
      playback.attach(slider, { ready: () => fixture.ready });
      playback.attach(document.querySelector('#r'));
      slider.addEventListener('input', () => fixture.days.push(slider.valueAsNumber));
    });
    const run = script => page.evaluate(script);
    const toggle = () => run(() => document.querySelector('#brains button').click());
    const days = () => run(() => fixture.days);
    await toggle();
    await page.clock.runFor(500);
    assert.deepEqual(await days(), []);
    await run(() => { fixture.ready = true; });
    await page.clock.runFor(450);
    assert.deepEqual(await days(), [0, 1, 2]);
    await toggle();
    await page.clock.runFor(450);
    assert.deepEqual(await days(), [0, 1, 2]);
    await run(() => {
      const speed = document.querySelector('#brains select');
      speed.value = '4';
      speed.dispatchEvent(new Event('change'));
    });
    assert.equal(await page.locator('#rates select').inputValue(), '4');
    await toggle();
    await page.clock.runFor(2800);
    assert.deepEqual(await days(), Array.from({ length: 57 }, (_, i) => i));
    assert.equal(await run(() => fixture.playback.playing), false);
    await toggle();
    await page.clock.runFor(40);
    assert.equal((await days()).at(-1), 0);
    await run(() => {
      const slider = document.querySelector('#d');
      slider.value = '30';
      slider.dispatchEvent(new Event('input'));
    });
    await page.clock.runFor(300);
    assert.equal((await days()).at(-1), 30);
    assert.equal(await run(() => fixture.playback.playing), false);
    await toggle();
    await run(() => fixture.deck.dispatchEvent(new Event('slidechanged')));
    assert.equal(await run(() => fixture.playback.playing), false);
  });
