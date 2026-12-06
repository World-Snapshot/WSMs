# Task List

<aside class="task-list-translation-banner" data-translation-banner aria-label="Translation notice">
  <p><span class="task-list-translation-icon" aria-hidden="true">🌐</span>Feel free to use your browser’s built-in translation—this page is optimized for it.</p>
  <button type="button" data-dismiss-translation aria-label="Dismiss translation notice" title="Dismiss translation notice">&times;</button>
</aside>

This inventory exposes the directed visual-task graph declared by the three current WSM configuration files. A listed route is a concrete input–output definition, not a claim that every configured route has equal maturity or performance.

The default view shows only tasks with direct training evidence: dense Heads in the frozen 1,148-Head evaluation registry, plus sparse or custom Heads with an explicit recommended checkpoint. Clear the checkbox to inspect the full configured graph.

Use **Random** to shuffle the entire current inventory. Select it again, or press **Shuffle**, for a new full ordering.

<div class="task-list-app" data-task-list-root>
  <div class="task-list-stats" aria-live="polite"></div>
  <div class="task-list-toolbar">
    <div class="task-list-classifiers" role="group" aria-label="Classify tasks">
      <button type="button" data-group-mode="input" aria-pressed="false">By input</button>
      <button type="button" data-group-mode="output" aria-pressed="true">By output</button>
      <button type="button" data-group-mode="interface" aria-pressed="false">By four interfaces</button>
      <button type="button" data-group-mode="random" aria-pressed="false">Random</button>
    </div>
    <div class="task-list-toolbar-secondary">
      <label class="task-list-trained-filter">
        <input type="checkbox" data-trained-only checked>
        Trained tasks only
      </label>
      <label class="task-list-trained-filter">
        <input type="checkbox" data-paper-only>
        Paper qualitative examples only
      </label>
      <div class="task-list-actions">
        <button type="button" data-randomize hidden>Shuffle</button>
        <button type="button" data-expand-all aria-pressed="true">Expand all</button>
        <button type="button" data-collapse-all aria-pressed="false">Collapse all</button>
      </div>
    </div>
  </div>
  <div class="task-list-status" role="status">Loading task registry…</div>
  <div class="task-list-groups"></div>
</div>

<script>
(() => {
  const root = document.querySelector('[data-task-list-root]');
  if (!root || root.dataset.initialized) return;
  root.dataset.initialized = 'true';

  const translationBanner = document.querySelector('[data-translation-banner]');
  translationBanner?.querySelector('[data-dismiss-translation]')?.addEventListener('click', () => {
    translationBanner.hidden = true;
  });

  const stats = root.querySelector('.task-list-stats');
  const status = root.querySelector('.task-list-status');
  const groupsHost = root.querySelector('.task-list-groups');
  const trainedOnly = root.querySelector('[data-trained-only]');
  const paperOnly = root.querySelector('[data-paper-only]');
  const modeButtons = [...root.querySelectorAll('[data-group-mode]')];
  const randomizeButton = root.querySelector('[data-randomize]');
  const expandAllButton = root.querySelector('[data-expand-all]');
  const collapseAllButton = root.querySelector('[data-collapse-all]');
  let mode = 'output';
  let inventory = null;

  const graphLabel = { dense: 'Dense', sparse: 'Sparse', custom: 'Custom' };
  const graphPriority = { dense: 0, sparse: 1, custom: 2 };

  function groupLabel(task) {
    if (mode === 'random') return 'Random discovery';
    if (mode === 'output') return task.output;
    if (mode === 'interface') return task.interface;
    return task.input;
  }

  function compareGroups(a, b) {
    if (mode !== 'random') {
      const priorityA = Math.min(...a[1].map(task => graphPriority[task.graph] ?? 3));
      const priorityB = Math.min(...b[1].map(task => graphPriority[task.graph] ?? 3));
      if (priorityA !== priorityB) return priorityA - priorityB;
    }
    if (mode === 'interface') return a[0].localeCompare(b[0], 'en', { numeric: true });
    return a[0].localeCompare(b[0], 'en', { numeric: true, sensitivity: 'base' });
  }

  function orderedGroupTasks(tasks) {
    if (mode === 'random') return tasks;
    return [...tasks].sort((a, b) => {
      const priority = (graphPriority[a.graph] ?? 3) - (graphPriority[b.graph] ?? 3);
      if (priority !== 0) return priority;
      return a.head.localeCompare(b.head, 'en', { numeric: true, sensitivity: 'base' });
    });
  }

  function shuffledTasks(tasks) {
    const shuffled = [...tasks];
    for (let index = shuffled.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [shuffled[index], shuffled[swapIndex]] = [shuffled[swapIndex], shuffled[index]];
    }
    return shuffled;
  }

  function syncExpansionControls() {
    const groups = [...groupsHost.querySelectorAll('details')];
    const allExpanded = groups.length > 0 && groups.every(group => group.open);
    const allCollapsed = groups.length > 0 && groups.every(group => !group.open);
    expandAllButton.setAttribute('aria-pressed', String(allExpanded));
    collapseAllButton.setAttribute('aria-pressed', String(allCollapsed));
  }

  function taskRow(task, ordinal) {
    const row = document.createElement('article');
    row.className = 'task-list-row';
    const head = document.createElement('div');
    head.className = 'task-list-row-head';
    head.dataset.taskOrderLabel = `Task ${ordinal.toLocaleString('en-US')}`;
    const code = document.createElement('code');
    code.textContent = task.head.replace(/^Channel_Head_/, 'Task ');
    const badges = document.createElement('span');
    badges.className = 'task-list-badges';
    const graphBadge = document.createElement('span');
    graphBadge.className = `task-list-badge task-list-badge-${task.graph}`;
    graphBadge.textContent = graphLabel[task.graph] || task.graph;
    const statusBadge = document.createElement('span');
    statusBadge.className = `task-list-badge task-list-badge-${task.trained ? 'trained' : 'configured'}`;
    statusBadge.textContent = task.trained ? 'Trained' : 'Configured';
    badges.append(graphBadge, statusBadge);
    head.append(code, badges);

    const route = document.createElement('div');
    route.className = 'task-list-route';
    const input = document.createElement('span');
    input.className = 'task-list-route-node task-list-route-input';
    input.dataset.routeLabel = 'INPUT';
    input.textContent = task.input;
    const arrow = document.createElement('span');
    arrow.className = 'task-list-arrow';
    arrow.textContent = '→';
    const output = document.createElement('span');
    output.className = 'task-list-route-node task-list-route-output';
    output.dataset.routeLabel = 'OUTPUT';
    output.textContent = task.output;
    route.append(input, arrow, output);

    const interfaceLine = document.createElement('div');
    interfaceLine.className = 'task-list-interface';
    interfaceLine.textContent = task.interface;

    const description = document.createElement('div');
    description.className = 'task-list-description';
    const descriptionFields = [
      ['Task', task.description.task],
      ['Commentary', task.description.commentary],
      ['Applications', task.description.applications],
    ];
    descriptionFields.forEach(([label, value]) => {
      const line = document.createElement('div');
      line.className = `task-list-description-line task-list-description-${label.toLowerCase()}`;
      const name = document.createElement('strong');
      name.textContent = label;
      const copy = document.createElement('span');
      copy.textContent = value;
      line.append(name, copy);
      description.append(line);
    });
    row.append(head, route, interfaceLine, description);
    if (
      task.qualitative_example
      && (!paperOnly.checked || task.qualitative_example.source === 'paper')
    ) {
      const example = document.createElement('figure');
      example.className = 'task-list-example';
      const caption = document.createElement('figcaption');
      caption.textContent = 'Qualitative example';
      const image = document.createElement('img');
      image.src = `${task.qualitative_example.asset}?v=20261206-semantic-legends`;
      image.alt = task.qualitative_example.alt;
      image.loading = 'lazy';
      image.decoding = 'async';
      example.append(caption, image);
      row.append(example);
    }
    return row;
  }

  function render() {
    if (!inventory) return;
    const eligible = inventory.tasks.filter(task => !trainedOnly.checked || task.trained);
    const visible = mode === 'random'
      ? shuffledTasks(eligible)
      : eligible;
    const grouped = new Map();
    visible.forEach(task => {
      const label = groupLabel(task);
      if (!grouped.has(label)) grouped.set(label, []);
      grouped.get(label).push(task);
    });

    groupsHost.replaceChildren();
    let ordinal = 0;
    [...grouped.entries()].sort(compareGroups).forEach(([label, tasks]) => {
      const numberedTasks = orderedGroupTasks(tasks).map(task => ({
        task,
        ordinal: ++ordinal,
      }));
      const details = document.createElement('details');
      details.className = 'task-list-group';
      const summary = document.createElement('summary');
      const title = document.createElement('span');
      title.className = 'task-list-group-title';
      title.textContent = label;
      const count = document.createElement('span');
      count.className = 'task-list-group-count';
      count.textContent = `${tasks.length.toLocaleString()} ${tasks.length === 1 ? 'task' : 'tasks'}`;
      summary.append(title, count);

      const rows = document.createElement('div');
      rows.className = 'task-list-rows';
      let populated = false;
      const populateRows = () => {
        if (populated) return;
        const fragment = document.createDocumentFragment();
        numberedTasks.forEach(item => fragment.append(taskRow(item.task, item.ordinal)));
        rows.append(fragment);
        populated = true;
      };
      details.addEventListener('toggle', () => {
        if (details.open) populateRows();
        syncExpansionControls();
      });
      details.append(summary, rows);
      details.open = true;
      populateRows();
      groupsHost.append(details);
    });

    const trainedCount = visible.filter(task => task.trained).length;
    stats.textContent = mode === 'random'
      ? `${visible.length.toLocaleString()} tasks · entire inventory randomly ordered`
      : `${visible.length.toLocaleString()} visible tasks · ${grouped.size.toLocaleString()} groups`;
    if (mode === 'random') {
      status.textContent = trainedOnly.checked
        ? `All ${eligible.length.toLocaleString()} tasks with direct training evidence, in random order.`
        : `All ${eligible.length.toLocaleString()} configured routes, in random order.`;
    } else {
      status.textContent = trainedOnly.checked
        ? `Showing ${trainedCount.toLocaleString()} tasks with direct training evidence.`
        : `Showing all ${visible.length.toLocaleString()} configured routes; ${trainedCount.toLocaleString()} have direct training evidence.`;
    }
    if (paperOnly.checked) {
      status.textContent += ' Images are limited to the paper qualitative examples.';
    }
    syncExpansionControls();
  }

  modeButtons.forEach(button => button.addEventListener('click', () => {
    mode = button.dataset.groupMode;
    modeButtons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    randomizeButton.hidden = mode !== 'random';
    render();
  }));
  trainedOnly.addEventListener('change', render);
  paperOnly.addEventListener('change', render);
  randomizeButton.addEventListener('click', render);
  expandAllButton.addEventListener('click', () => {
    groupsHost.querySelectorAll('details').forEach(details => { details.open = true; });
    syncExpansionControls();
  });
  collapseAllButton.addEventListener('click', () => {
    groupsHost.querySelectorAll('details').forEach(details => { details.open = false; });
    syncExpansionControls();
  });

  fetch('assets/v1/data/task_list.json', { cache: 'no-store' })
    .then(response => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then(data => {
      inventory = data;
      render();
    })
    .catch(error => {
      status.textContent = `Task registry failed to load: ${error.message}`;
      status.classList.add('task-list-error');
    });
})();
</script>
