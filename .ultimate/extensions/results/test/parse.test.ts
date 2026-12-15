import assert from 'node:assert/strict'
import { mkdtemp, mkdir, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { parseReceipt, readReceiptDetail, readResultsSummary } from '../reader.ts'

test('classifies historical baselines and keeps historical flag true', () => {
  const { receipt, baseline } = parseReceipt(
    'baseline-ds.json',
    JSON.stringify({
      name: 'deepseek-scratch-r93',
      model: 'current',
      timestamp: '2026-11-27T21:27:50-0800',
      correctness: [{ id: 'py_fib' }, { id: 'math_exact' }],
      sweep: [
        { concurrency: 1, aggregate_e2e_tps: 116.7, per_stream_e2e_tps: 116.7, mean_decode_tps: 123.85, mean_ttft_ms: 196.7, mean_itl_ms: 8.07 },
        { concurrency: 8, aggregate_e2e_tps: 466.84, per_stream_e2e_tps: 58.35, mean_decode_tps: 63.49, mean_ttft_ms: 417.58, mean_itl_ms: 15.75 },
      ],
    }),
    1000,
  )
  assert.equal(receipt.kind, 'baseline')
  assert.ok(baseline)
  assert.equal(baseline.historical, true)
  assert.equal(baseline.correctnessPrompts, 2)
  assert.deepEqual(baseline.sweep.map((s) => s.concurrency), [1, 8])
  assert.equal(baseline.sweep[0].meanDecodeTps, 123.85)
})

test('classifies Probe separately from real full-model Gb300 cycles', () => {
  const probe = parseReceipt(
    'cycle-1795875430.json',
    JSON.stringify({
      timestamp_unix: 1795875430,
      mode: 'Probe',
      elapsed_seconds: 9.7,
      timed_out: false,
      gb300_free_gib: 246.3,
      gb300_total_gib: 249.5,
      coherence: null,
      kernels: [{ name: 'mxfp4_expert_w1', tier: 'HBM3e', avg_us: 5.7, effective_gb_s: 1094.6 }],
      layer0_probe: [{ batch_size: 1, projected_tps_per_stream: 233.7, projected_aggregate_tps: 233.7 }],
      responses_api: [{ concurrency: 1, aggregate_tps: 1210.6, mean_per_stream_tps: 1211.5, mean_ttft_ms: 12.6 }],
    }),
    2000,
  ).receipt
  assert.equal(probe.kind, 'probe')
  assert.equal(probe.realModelSweep.length, 0)
  assert.equal(probe.hasProbeApi, true)
  assert.equal(probe.probeLayer0.length, 1)

  const full = parseReceipt(
    'cycle-20261128-160000.json',
    JSON.stringify({
      timestamp_unix: 1795880000,
      mode: 'Gb300',
      elapsed_seconds: 42.1,
      timed_out: false,
      coherence: { passed: true },
      kernels: [],
      responses_api: [
        { concurrency: 1, aggregate_tps: 185.2, mean_per_stream_tps: 185.2, mean_ttft_ms: 140.0 },
        { concurrency: 4, aggregate_tps: 410.0, mean_per_stream_tps: 102.5, mean_ttft_ms: 210.0 },
      ],
    }),
    3000,
  ).receipt
  assert.equal(full.kind, 'full_model')
  assert.equal(full.coherence, 'passed')
  assert.equal(full.realModelSweep.length, 2)
  assert.equal(full.realModelSweep[1].aggregateE2eTps, 410.0)
})

test('classifies agent_eval, verification, failed, and malformed receipts', () => {
  const tb = parseReceipt(
    'cycle-20261128-145608.json',
    JSON.stringify({
      benchmark: 'terminal-bench@2.0',
      task: 'polyglot-c-py',
      status: 'agent_timed_out',
      exception: 'AgentTimeoutError',
      valid_suite_score: false,
      exit_code: 1,
      preflight: { status: 'passed' },
    }),
    4000,
  ).receipt
  assert.equal(tb.kind, 'agent_eval')
  assert.equal(tb.status, 'timeout')
  assert.ok(tb.blockers.some((b) => b.includes('AgentTimeoutError')))

  const verify = parseReceipt(
    'cycle-20261128-145824.json',
    JSON.stringify({ kind: 'worktree-setup', result: 'pass', measurement_gap: 'No performance claim.' }),
    5000,
  ).receipt
  assert.equal(verify.kind, 'verification')
  assert.equal(verify.status, 'pass')

  const failed = parseReceipt(
    'cycle-20261128-030157-failed.json',
    JSON.stringify({ timestamp: '2026-11-28T03:01:57Z', failure: 'CLI fixture mismatch' }),
    6000,
  ).receipt
  assert.equal(failed.kind, 'failed')
  assert.equal(failed.status, 'fail')

  const malformed = parseReceipt('cycle-broken.json', '{not valid json', 7000).receipt
  assert.equal(malformed.kind, 'malformed')
  assert.equal(malformed.status, 'error')
  assert.ok(malformed.parseError)
})

test('handles empty/missing results dir, latest.md classification, and detail path safety', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ds-results-test-'))
  try {
    const empty = await readResultsSummary(dir)
    assert.equal(empty.receipts.length, 0)
    assert.equal(empty.latestRealModel, null)
    assert.equal(empty.latestMd, null)

    await mkdir(join(dir, 'results'))
    await writeFile(join(dir, 'results', 'latest.md'), '# Worktree setup verification — 20261128\n- No benchmarks run.\n')
    await writeFile(join(dir, 'results', 'cycle-bad.json'), '{oops')
    const summary = await readResultsSummary(dir)
    assert.equal(summary.counts.malformed, 1)
    assert.equal(summary.latestMd?.isRealModelResult, false)
    assert.match(summary.latestMd?.kindHint ?? '', /Worktree setup/i)

    const badDetail = await readReceiptDetail(dir, 'cycle-bad.json')
    assert.ok(badDetail.parseError)
    assert.equal(badDetail.raw, '{oops')

    await assert.rejects(() => readReceiptDetail(dir, '../AGENTS.md'), /safe JSON filename/)
    await assert.rejects(() => readReceiptDetail(dir, 'sub/cycle.json'), /safe JSON filename/)
    await assert.rejects(() => readReceiptDetail(dir, 'latest.md'), /safe JSON filename/)

    // Symlink confinement: symlinks inside results/ must be ignored by summary and rejected by detail.
    await writeFile(join(dir, 'secret.txt'), 'not-a-receipt')
    await symlink(join(dir, 'secret.txt'), join(dir, 'results', 'cycle-link.json'))
    const withLink = await readResultsSummary(dir)
    assert.equal(withLink.receipts.some((r) => r.file === 'cycle-link.json'), false)
    await assert.rejects(() => readReceiptDetail(dir, 'cycle-link.json'), /symlink/)

    // Directory-level symlink confinement: symlinked results/ directory must be ignored and rejected.
    const linkedProject = await mkdtemp(join(tmpdir(), 'ds-results-dirlink-'))
    try {
      await symlink(join(dir, 'results'), join(linkedProject, 'results'))
      const linkedSummary = await readResultsSummary(linkedProject)
      assert.equal(linkedSummary.receipts.length, 0)
      await assert.rejects(() => readReceiptDetail(linkedProject, 'cycle-bad.json'), /symlink/)
    } finally {
      await rm(linkedProject, { recursive: true, force: true })
    }

    // ds-bench markdown mode line recognition (`- **Mode**: \`Gb300\`` gpu-only, coherence-only, full, and \`Mock\`)
    await writeFile(join(dir, 'results', 'latest.md'), '# Cycle Report\n\n- **Mode**: `Gb300`\n\n## Kernel Benchmarks\n')
    const gpuOnlyMd = (await readResultsSummary(dir)).latestMd
    assert.equal(gpuOnlyMd?.isRealModelResult, false)
    assert.match(gpuOnlyMd?.kindHint ?? '', /inference not recorded/i)
    await writeFile(
      join(dir, 'results', 'latest.md'),
      '# Cycle Report\n\n- **Mode**: `Gb300`\n- **Output Coherence Check (Python AST + Exec)**: PASSED\n',
    )
    const cohOnlyMd = (await readResultsSummary(dir)).latestMd
    assert.equal(cohOnlyMd?.isRealModelResult, false)
    assert.match(cohOnlyMd?.kindHint ?? '', /coherence recorded; throughput not measured/i)
    await writeFile(
      join(dir, 'results', 'latest.md'),
      '# Cycle Report\n\n- **Mode**: `Gb300`\n\n## OpenAI Responses API Sweep\n',
    )
    assert.equal((await readResultsSummary(dir)).latestMd?.isRealModelResult, true)
    await writeFile(join(dir, 'results', 'latest.md'), '# Cycle Report\n\n- **Mode**: `Mock`\n')
    const mockMd = (await readResultsSummary(dir)).latestMd
    assert.equal(mockMd?.isRealModelResult, false)
    assert.match(mockMd?.kindHint ?? '', /Mock/)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('rejects modeless sweeps as full_model, parses fixed-UUID gpu_state, and flags partial sweeps', () => {
  const modeless = parseReceipt(
    'cycle-mystery.json',
    JSON.stringify({ sweep: [{ concurrency: 1, aggregate_tps: 500 }], precision: 'MXFP4' }),
    8000,
  ).receipt
  assert.equal(modeless.kind, 'unknown')
  assert.equal(modeless.realModelSweep.length, 0)
  assert.equal(modeless.contextKvValidation, 'not recorded in receipt')

  const modelPath = parseReceipt(
    'cycle-20261128-065438.json',
    JSON.stringify({
      timestamp: '20261128-065438',
      scope: 'fixed-model-path',
      mode: 'cpu/mock',
      exit_code: 0,
      gpu_state: 'GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00, 15811 MiB, 18 MiB\nGPU-266a22fe-380a-3200-afa4-40faf996ff4a, 2597 MiB, 252892 MiB',
    }),
    9000,
  ).receipt
  assert.ok(modelPath.gb300FreeGib !== null && Math.abs(modelPath.gb300FreeGib - 2597 / 1024) < 0.01)

  const partial = parseReceipt(
    'cycle-partial.json',
    JSON.stringify({
      mode: 'Gb300',
      timed_out: false,
      responses_api: [{ concurrency: 8, requests_ok: 2, aggregate_tps: 100, mean_per_stream_tps: 50, mean_ttft_ms: 90 }],
    }),
    10000,
  ).receipt
  assert.equal(partial.kind, 'full_model')
  assert.equal(partial.status, 'partial')
  assert.equal(partial.realModelSweep[0].requestsOk, 2)
  assert.ok(partial.blockers.some((b) => b.includes('2/8 requests ok')))

  const partialProbe = parseReceipt(
    'cycle-partial-probe.json',
    JSON.stringify({
      mode: 'Probe',
      timed_out: false,
      responses_api: [{ concurrency: 4, requests_ok: 2, aggregate_tps: 900, mean_per_stream_tps: 450, mean_ttft_ms: 10 }],
    }),
    10001,
  ).receipt
  assert.equal(partialProbe.kind, 'probe')
  assert.equal(partialProbe.status, 'partial')
  assert.equal(partialProbe.realModelSweep.length, 0)
  assert.ok(partialProbe.blockers.some((b) => b.includes('2/4 requests ok')))

  const failedVerify = parseReceipt(
    'cycle-20261128-065350.json',
    JSON.stringify({ scope: 'fixed-model-path', mode: 'cpu/mock', build: 'failed', exit_code: 101 }),
    10002,
  ).receipt
  assert.equal(failedVerify.kind, 'verification')
  assert.equal(failedVerify.status, 'fail')
  assert.ok(failedVerify.blockers.some((b) => b.includes('build failed') && b.includes('exit 101')))

  const gpuOnlyJson = parseReceipt(
    'cycle-gb300-gpu-only.json',
    JSON.stringify({
      mode: 'Gb300',
      coherence: null,
      kernels: [{ name: 'mxfp4_expert_w1', tier: 'HBM3e', avg_us: 5.7, effective_gb_s: 1094.6 }],
      responses_api: [],
    }),
    10003,
  ).receipt
  assert.equal(gpuOnlyJson.kind, 'probe')
  assert.match(gpuOnlyJson.label, /kernel-only/i)
  assert.equal(gpuOnlyJson.realModelSweep.length, 0)
})
