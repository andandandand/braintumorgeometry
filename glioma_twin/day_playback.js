// One clock for all views of a slide. A tick goes through the same day input
// as a manual seek, so geometry, volume and cutoff stay on the same frame.
function createDayPlayback(deck) {
  const speeds = [0.25, 0.5, 1, 2, 4];
  const selectors = [];
  const stepMs = 200;
  let speed = 1, active = null, frame = 0, deadline = 0, stepping = false;

  function display(player, playing) {
    const { button, range, container } = player;
    const action = playing ? 'Pause' : 'Play';
    const restart = !playing && range.valueAsNumber === +range.max;
    button.setAttribute('aria-label', action + (restart ? ' from day ' + range.min : ''));
    button.title = button.getAttribute('aria-label');
    container.dataset.playing = String(playing);
  }

  function pause() {
    if (!active) return;
    const player = active;
    active = null;
    cancelAnimationFrame(frame);
    display(player, false);
    if (deck.getCurrentSlide() === player.slide) player.finish();
  }

  function seek(player, day) {
    stepping = true;
    try {
      player.range.valueAsNumber = day;
      player.range.dispatchEvent(new Event('input', { bubbles: true }));
    } finally {
      stepping = false;
    }
  }

  function tick(now) {
    if (!active) return;
    const { slide, range } = active;
    if (document.hidden || deck.getCurrentSlide() !== slide) return pause();
    // Let a newly selected brain finish loading. Never jump past a day to
    // catch up with the wall clock on slower hardware.
    if (active.ready() && now >= deadline) {
      const current = range.valueAsNumber;
      const day = current === +range.max ? +range.min : current + 1;
      seek(active, day);
      if (day === +range.max) return pause();
      // Retain sub-frame timing error without a burst of frames after a stall.
      const interval = stepMs / speed;
      deadline = (deadline && now - deadline < interval ? deadline : now) + interval;
    }
    if (active) frame = requestAnimationFrame(tick);
  }

  function toggle(player) {
    if (active === player) return pause();
    pause();
    if (deck.getCurrentSlide() !== player.slide || document.hidden) return;
    active = player;
    display(player, true);
    deadline = player.range.valueAsNumber === +player.range.max ? 0 : performance.now() + stepMs / speed;
    frame = requestAnimationFrame(tick);
  }

  function attach(range, { ready = () => true, finish = () => {} } = {}) {
    const slide = range.closest('section');
    const label = range.labels[0];
    const container = document.createElement('div');
    container.className = 'day-player';
    container.setAttribute('role', 'group');
    container.setAttribute('aria-label', 'Simulation playback');
    const button = document.createElement('button');
    button.className = 'day-toggle';
    button.type = 'button';
    button.setAttribute('aria-controls', range.id);
    button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path class="play-icon" d="M7 4L20 12 7 20Z"/><path class="pause-icon" d="M5 4H10V20H5ZM14 4H19V20H14Z"/></svg>';
    const select = document.createElement('select');
    select.className = 'day-speed';
    select.setAttribute('aria-label', 'Playback speed');
    select.title = 'Playback speed (1× plays five simulated days per second)';
    for (const n of speeds) select.add(new Option(n + '×', String(n)));
    select.value = String(speed);
    selectors.push(select);
    label.before(container);
    container.append(button, label);
    if (!label.contains(range)) container.append(range);
    container.append(select);
    const player = { range, button, container, slide, ready, finish };
    display(player, false);
    const interrupt = () => { if (active === player) pause(); };
    button.addEventListener('click', () => toggle(player));
    range.addEventListener('pointerdown', interrupt);
    range.addEventListener('input', () => {
      if (!stepping) {
        interrupt();
        display(player, false);
      }
    }, true);
    select.addEventListener('change', () => {
      speed = Number(select.value);
      for (const control of selectors) control.value = select.value;
      if (active) deadline = performance.now() + stepMs / speed;
    });
    for (const event of ['pointerdown', 'touchstart', 'touchmove', 'touchend']) {
      container.addEventListener(event, e => e.stopPropagation(), { passive: true });
    }
    for (const event of ['keydown', 'keyup']) {
      container.addEventListener(event, e => {
        if (/^( |Enter|Arrow\w+|PageUp|PageDown|Home|End)$/.test(e.key)) e.stopPropagation();
      });
    }
    range.addEventListener('keydown', e => {
      if (e.key === ' ') {
        e.preventDefault();
        if (!e.repeat) toggle(player);
      }
    });
    return () => display(player, player === active);
  }

  for (const event of ['slidechanged', 'overviewshown', 'paused']) deck.on(event, pause);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  window.addEventListener('pagehide', pause);
  return { attach, pause, get playing() { return !!active; }, get stepping() { return stepping; } };
}
