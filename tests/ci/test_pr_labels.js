// Run the workflow's own github-script block with in-memory GitHub responses.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const { Script } = require('node:vm');

const workflows = join(__dirname, '../../.github/workflows');
const prTests = readFileSync(join(workflows, 'pr-tests.yml'), 'utf8')
  .split(/\r?\n/).map(line => line.trim());

// Read the single literal block without requiring an npm install on the runner.
function loadScript() {
  const filename = join(workflows, 'pr-labels.yml');
  const lines = readFileSync(filename, 'utf8').split(/\r?\n/);
  const marker = line => line.trim() === 'script: |';
  assert.equal(lines.filter(marker).length, 1, 'Expected one PR Labels script');
  const start = lines.findIndex(marker) + 1;
  const indent = lines[start].match(/^ +/)[0];
  const body = [];
  for (const line of lines.slice(start)) {
    if (line.trim() && !line.startsWith(indent)) break;
    body.push(line.slice(indent.length));
  }
  return new Script(`(async () => {\n${body.join('\n')}\n})()`, { filename, lineOffset: start - 1 });
}

const script = loadScript();
const number = 42;
const head = { repo: { id: 10 }, ref: 'feature', sha: 'current' };
const opened = '2026-01-01T00:00:00Z';
const reviewed = '2026-01-02T00:00:00Z';
const updated = '2026-01-03T00:00:00Z';
const passed = {
  id: 100, run_number: 1, run_attempt: 1, created_at: updated,
  head_repository: head.repo, head_branch: head.ref, head_sha: head.sha,
  pull_requests: [{ number }], status: 'completed', conclusion: 'success',
};
const failed = { ...passed, conclusion: 'failure' };
const maintainer = { id: 2, login: 'reviewer' };
const changes = { user: maintainer, state: 'CHANGES_REQUESTED', submitted_at: reviewed };
const handoff = ['+needs-review', '-needs-author'];

function failedStep(name) {
  // Catch CI step renames that would silently change failure classification.
  assert.ok(prTests.includes(`- name: ${name}`), `Missing PR Tests step: ${name}`);
  return { steps: [{ name, conclusion: 'failure' }] };
}

async function check({
  labels = [], fields = {}, reviews = [], requestedAt, runs = [], jobs = [],
  nextHead = head, eventName = 'pull_request_target', payload = { number },
}, expectedWrites, expectedSummary) {
  const pr = {
    number, head, base: { ref: 'flash' }, user: { id: 1 }, state: 'open', draft: false,
    created_at: opened, updated_at: updated, requested_reviewers: [],
    labels: ['bug', ...labels].map(name => ({ name })), ...fields,
  };
  const writes = [];
  let reads = 0;
  let summary = '';
  const context = { repo: { owner: 'example', repo: 'sim' }, eventName, payload };
  const core = {
    setFailed(message) { assert.fail(message); },
    summary: { addHeading() {}, addRaw(text) { summary += text; }, write() {} },
  };
  const github = {
    paginate: (method, params) => method(params),
    graphql: () => ({
      repository: { pullRequest: { timelineItems: {
        nodes: requestedAt ? [{ createdAt: requestedAt }] : [],
      } } },
    }),
    rest: {
      pulls: {
        get({ pull_number }) {
          assert.equal(pull_number, number);
          return { data: reads++ === 0 ? pr : { ...pr, head: nextHead } };
        },
        listReviews: () => reviews,
      },
      repos: {
        getCollaboratorPermissionLevel: ({ username }) => ({
          data: { permission: username === 'visitor' ? 'read' : 'write' },
        }),
      },
      actions: {
        listWorkflowRuns({ workflow_id, event, head_sha }) {
          assert.equal(workflow_id, 'pr-tests.yml');
          assert.equal(event, 'pull_request');
          assert.equal(head_sha, head.sha);
          return runs;
        },
        listJobsForWorkflowRun({ run_id }) {
          assert.ok(runs.some(run => run.id === run_id), 'Unexpected workflow run');
          return jobs;
        },
      },
      issues: {
        addLabels({ issue_number, labels }) {
          assert.equal(issue_number, number);
          writes.push('+' + labels.join(','));
        },
        removeLabel({ issue_number, name }) {
          assert.equal(issue_number, number);
          writes.push('-' + name);
        },
      },
    },
  };

  await script.runInNewContext({ context, github, core });
  assert.deepEqual(writes.sort(), [...expectedWrites].sort());
  assert.ok(summary.includes(`#${number} `), 'Missing PR decision in the summary');
  if (expectedSummary) assert.match(summary, expectedSummary);
}

test('a new PR starts in review before CI runs', () =>
  check({}, ['+needs-review']));

test('draft and closed PRs lose queue and stale labels only', async () => {
  for (const fields of [{ draft: true }, { state: 'closed' }]) {
    await check({ fields, labels: ['needs-author', 'stale'] }, ['-needs-author', '-stale']);
  }
});

test('functional failures return the PR to the author', async () => {
  for (const name of ['Check SASS medium regression gate', 'Run simulation tests in container']) {
    await check({ labels: ['needs-review'], runs: [failed], jobs: [failedStep(name)] },
      ['+needs-author', '-needs-review']);
  }
});

test('a performance failure alone does not require author action', () =>
  check({ labels: ['needs-author'], runs: [failed], jobs: [
    failedStep('Run cycle validation in container'), { name: 'verify-status', conclusion: 'success' },
  ] }, handoff));

test('a CI image pull failure needs maintainer attention', () =>
  check({ runs: [failed], jobs: [failedStep('Pull CI Docker image')] }, ['+needs-review']));

test('passing CI clears a test-only failure', () =>
  check({ labels: ['needs-author'], runs: [passed] }, handoff));

test('a late failure on an old commit cannot override the current result', () => {
  const old = { ...failed, id: 99, head_sha: 'previous' };
  // Even with a matching SHA, a run on another fork or branch is unrelated.
  const other = { ...failed, run_number: 2, pull_requests: [] };
  return check({
    eventName: 'workflow_run', payload: { workflow_run: old },
    labels: ['needs-author'],
    runs: [
      { ...other, id: 101, head_repository: { id: 11 } },
      { ...other, id: 102, run_number: 3, head_branch: 'another-feature' },
      passed,
    ],
    jobs: [failedStep('Run simulation tests in container')],
  }, handoff);
});

test('a maintainer change request sends the PR to the author', () =>
  check({ labels: ['needs-review'], reviews: [changes] }, ['+needs-author', '-needs-review']));

test('a new commit and green CI do not clear a pending change request', () =>
  check({ labels: ['needs-author'], reviews: [{ ...changes, commit_id: 'previous' }],
    requestedAt: opened, runs: [passed] }, []));

test('requesting review again hands the PR back after CI passes', async () => {
  const pending = { labels: ['needs-author'], reviews: [changes], runs: [passed] };
  await check({ ...pending, fields: { requested_reviewers: [maintainer] } }, handoff);
  await check({ ...pending, requestedAt: updated }, handoff);
});

test('a later approval by another maintainer hands off once CI passes', async () => {
  const approval = { user: { id: 3, login: 'second' }, state: 'APPROVED', submitted_at: updated };
  const approved = { labels: ['needs-author'], reviews: [changes, approval] };
  await check({ ...approved, runs: [{ ...passed, status: 'in_progress', conclusion: null }] }, []);
  await check({ ...approved, runs: [passed] }, handoff);
});

test('a read-only reviewer cannot move a PR to the author queue', () =>
  check({ reviews: [{ ...changes, user: { id: 4, login: 'visitor' } }] }, ['+needs-review']));

test('an outstanding change request preserves an existing stale warning', () =>
  check({ labels: ['needs-author', 'stale'], reviews: [changes] }, []));

test('returning to review clears the stale warning', () =>
  check({ labels: ['needs-author', 'stale'], runs: [passed] }, [...handoff, '-stale']));

test('a head change before writing defers the update', () =>
  check({ nextHead: { ...head, sha: 'newer' } }, [], /deferred/));

test('manual dry runs preview a label swap without writing', async () => {
  for (const inputs of [{ number: '42' }, { number: '42', dry_run: 'true' }]) {
    await check({ eventName: 'workflow_dispatch', payload: { inputs },
      labels: ['needs-author'], runs: [passed] }, [], /needs-author → needs-review/);
  }
});
