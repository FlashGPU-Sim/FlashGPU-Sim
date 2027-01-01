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
const author = { id: 1, login: 'contributor' };
const maintainer = { id: 2, login: 'reviewer' };
const changes = { user: maintainer, state: 'CHANGES_REQUESTED', submitted_at: reviewed };
const handoff = ['+needs-review', '-needs-author'];
const toAuthor = ['+needs-author', '-needs-review'];

const ask = { user: maintainer, body: 'Please clarify.\r\n\r\n/needs-author', created_at: reviewed };
const ready = { user: author, body: '/needs-review\nUpdated the PR.', created_at: updated };

function posted(comment) {
  return {
    eventName: 'issue_comment',
    payload: { action: 'created', issue: { number, pull_request: {}, user: author }, comment },
    comments: [comment],
  };
}

function failedStep(name) {
  // Catch CI step renames that would silently change failure classification.
  assert.ok(prTests.includes(`- name: ${name}`), `Missing PR Tests step: ${name}`);
  return { steps: [{ name, conclusion: 'failure' }] };
}

async function check({
  labels = [], fields = {}, reviews = [], comments = [], requestedAt, runs = [], jobs = [],
  nextHead = head, eventName = 'pull_request_target', payload = { number },
}, expectedWrites, expectedSummary) {
  const pr = {
    number, head, base: { ref: 'flash' }, user: author, state: 'open', draft: false,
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
        list: () => [pr],
        get({ pull_number }) {
          assert.equal(pull_number, number);
          return { data: reads++ === 0 ? pr : { ...pr, head: nextHead } };
        },
        listReviews: () => reviews,
      },
      repos: {
        getCollaboratorPermissionLevel: ({ username }) => ({
          data: { permission: ['reviewer', 'second'].includes(username) ? 'write' : 'read' },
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
        listForRepo: () => [],
        listComments({ issue_number }) {
          assert.equal(issue_number, number);
          return [...comments];
        },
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
  if (expectedSummary === null) {
    assert.equal(reads, 0, 'Ignored events must not fetch a PR');
    assert.equal(summary, '');
    return;
  }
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

test('conversation commands update only the target PR and clear stale on handoff', async () => {
  await check({ ...posted(ask), labels: ['needs-review'] }, toAuthor, /\/needs-author/);
  for (const user of [author, maintainer]) {
    await check({ ...posted({ ...ready, user }), labels: ['needs-author', 'stale'],
      reviews: [changes], runs: [passed] }, [...handoff, '-stale'], /\/needs-review/);
  }
});

test('ignore issues, ordinary discussion, quotes, code and ambiguous commands', async () => {
  const issue = posted(ask);
  delete issue.payload.issue.pull_request;
  await check(issue, [], null);
  for (const body of [
    'Thanks!', 'Use /needs-author here', '/needs-review later', '> /needs-author',
    '    /needs-author', '```text\n/needs-author\n```', '~~~\n/needs-author\n~~~',
    '<!--\n/needs-author\n-->', '/needs-author\n/needs-review',
  ]) {
    await check(posted({ ...ask, body }), [], null);
  }
});

test('apply permissions to both live commands and replayed discussion', async () => {
  const visitor = { id: 4, login: 'visitor' };
  const bot = { ...maintainer, type: 'Bot' };
  for (const comment of [{ ...ask, user: author }, { ...ask, user: visitor },
    { ...ask, user: bot }, { ...ready, user: visitor }, { ...ready, user: bot }]) {
    await check(posted(comment), [], null);
    const toReview = comment.body === ready.body;
    await check({ comments: [comment], runs: [passed], reviews: toReview ? [changes] : [],
      labels: [toReview ? 'needs-author' : 'needs-review'] }, []);
  }
});

test('hourly sync replays commands but ordinary replies and pushes do not hand off', async () => {
  const pending = { eventName: 'schedule', payload: {}, runs: [passed],
    comments: [ask, { ...ready, body: 'Thanks!' }], labels: ['needs-author', 'stale'] };
  await check(pending, [], /\/needs-author/);
  await check({ ...pending, comments: [ask, ready] }, [...handoff, '-stale']);
  await check({ ...pending, labels: ['needs-review'], comments: [ask] }, toAuthor);
  await check({ ...pending, labels: ['needs-review'], comments: [{ ...ask, created_at: updated }],
    reviews: [{ ...changes, state: 'COMMENTED', body: ready.body, user: author }] }, toAuthor);
});

test('submitted Comment summaries can hand off in either direction', async () => {
  const question = { ...changes, state: 'COMMENTED', body: ask.body };
  const reply = { ...question, user: author, body: ready.body, submitted_at: updated };
  await check({ labels: ['needs-review'], reviews: [question] }, toAuthor);
  await check({ labels: ['needs-author'], reviews: [question, reply], runs: [passed] }, handoff);
  for (const review of [{ ...question, body: 'Clarification?' }, { ...question, state: 'PENDING' },
    { ...question, state: 'DISMISSED' }, { ...question, user: author }]) {
    await check({ labels: ['needs-review'], reviews: [review] }, []);
  }
});

test('newer decisions and review requests supersede older commands', async () => {
  const pending = { comments: [ask], labels: ['needs-author'], runs: [passed] };
  await check({ ...pending, requestedAt: opened, fields: { requested_reviewers: [maintainer] } }, []);
  await check({ ...pending, requestedAt: updated }, handoff);
  await check({ ...pending, reviews: [{ ...changes, state: 'APPROVED', submitted_at: updated }] }, handoff);
  await check({ labels: ['needs-review'], comments: [{ ...ready, created_at: opened }],
    reviews: [changes], runs: [passed] }, toAuthor);
  await check({ labels: ['needs-review'], comments: [ask],
    reviews: [{ ...changes, state: 'APPROVED', submitted_at: opened }] }, toAuthor);
  await check({ labels: ['needs-review'], comments: [{ ...ready, created_at: reviewed }],
    reviews: [changes] }, toAuthor);
});

test('/needs-review cannot bypass pending tests or functional failures', async () => {
  const pr = { labels: ['needs-author'], reviews: [changes], comments: [ready] };
  await check(pr, []);
  await check({ ...pr, runs: [{ ...passed, status: 'in_progress', conclusion: null }] }, []);
  await check({ ...pr, runs: [failed], jobs: [failedStep('Run simulation tests in container')] },
    [], /Run simulation tests in container failed/);
  await check({ ...pr, runs: [passed] }, handoff);
});

test('a failed run with no job details still needs maintainer triage after /needs-review', () =>
  check({ labels: ['needs-author'], reviews: [changes], comments: [ready], runs: [failed] },
    handoff, /check workflow run/));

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
    await check({ eventName: 'workflow_dispatch', payload: { inputs },
      labels: ['needs-review'], comments: [ask] }, [], /needs-review → needs-author/);
  }
});
