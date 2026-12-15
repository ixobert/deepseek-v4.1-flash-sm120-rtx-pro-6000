import {
  ChevronRightIcon,
  FileTextIcon,
  GaugeIcon,
  RefreshCwIcon,
  TriangleAlertIcon,
} from '@lucide/solid'
import { createMemo, For, Show } from 'solid-js'
import { Button } from '@/components/ui/button.solid.tsx'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible.solid.tsx'
import {
  SegmentedControl,
  SegmentedControlItem,
} from '@/components/ui/segmented-control.solid.tsx'
import {
  actionRef,
  cn,
  Conversation,
  defineWebExtension,
  Dock,
  formatAgo,
  Header,
  StatusLine,
  useAction,
  useExtensionUiState,
} from '@/sdk/solid'
import { fmtNum, KIND_LABEL, pointAt, ReceiptInspector, statusTone } from './detail.solid.tsx'
import type {
  ConcurrencyPoint,
  QueueBannerSummary,
  ReceiptSummary,
  ResultsSummary,
} from './types.shared.ts'

const SummaryAction = actionRef<null, ResultsSummary>('results', 'summary')
const QueueStatusAction = actionRef<null, QueueBannerSummary>('bench-queue', 'status')
const CONCURRENCIES = [1, 4, 6, 8] as const

const FILTERS = [
  { value: 'all', label: 'All', aria: 'Show all receipts' },
  { value: 'full_model', label: 'Full', aria: 'Show full-model receipts' },
  { value: 'baseline', label: 'Base', aria: 'Show historical baselines' },
  { value: 'probe', label: 'Probe', aria: 'Show SM103 probes' },
  { value: 'agent_eval', label: 'Eval', aria: 'Show agent evaluations' },
  { value: 'issues', label: 'Issues', aria: 'Show failed, timeout, or malformed receipts' },
] as const

function matchesFilter(r: ReceiptSummary, f: string): boolean {
  if (f === 'all') return true
  if (f === 'issues')
    return (
      r.kind === 'failed' ||
      r.kind === 'malformed' ||
      r.status === 'fail' ||
      r.status === 'timeout' ||
      r.status === 'error' ||
      (r.status === 'partial' && r.blockers.length > 0)
    )
  return r.kind === f
}

function SweepCell(props: { point: ConcurrencyPoint | undefined }) {
  return (
    <td class="px-2.5 py-2 align-top font-mono">
      <Show when={props.point} fallback={<span class="text-muted-foreground">—</span>}>
        {(pt) => (
          <div>
            <div class="text-[12px] text-foreground">{fmtNum(pt().aggregateE2eTps)} agg</div>
            <div class="text-[10px] text-muted-foreground">
              {fmtNum(pt().perStreamE2eTps)}/s
              {pt().meanTtftMs !== null ? ` · ${fmtNum(pt().meanTtftMs, 0)}ms` : ''}
              {pt().requestsOk !== null && pt().requestsOk! < pt().concurrency
                ? ` · ${pt().requestsOk}/${pt().concurrency} ok`
                : ''}
            </div>
          </div>
        )}
      </Show>
    </td>
  )
}

function QueueStatusBanner(props: { queue: QueueBannerSummary }) {
  const badge = createMemo(() => {
    const q = props.queue
    if (q.blockedReason) return { label: 'blocked', cls: 'border-error/40 bg-error/10 text-error' }
    if (q.paused) return { label: 'paused', cls: 'border-warning/30 bg-warning/10 text-warning' }
    if (q.running) return { label: 'running', cls: 'border-brand/40 bg-brand/10 text-brand' }
    return { label: 'idle', cls: 'border-border/70 bg-muted text-muted-foreground' }
  })

  const detail = createMemo(() => {
    const q = props.queue
    if (q.running) {
      return `${q.running.id} (${q.running.kind} · ${q.running.commit.slice(0, 7)})`
    }
    if (q.blockedReason) return q.blockedReason
    if (q.paused) return q.pauseReason ?? 'Paused'
    const last = q.recentFinished[0]
    if (last) {
      const reason = last.status === 'failed' && last.result?.reason ? ` (${last.result.reason})` : ''
      return `last ${last.id} ${last.status}${reason}`
    }
    return 'no active jobs'
  })

  const lastFailed = createMemo(() => {
    const q = props.queue
    if (!q.paused && !q.blockedReason) return null
    const last = q.recentFinished[0]
    return last && last.status === 'failed' ? last : null
  })

  return (
    <div
      aria-label="GB300 benchmark queue status"
      class="flex min-w-0 max-w-full flex-col gap-1 rounded-md border border-border/70 bg-card px-3 py-1.5 text-[11px] sm:flex-row sm:items-center sm:justify-between sm:gap-x-3"
    >
      <div class="flex min-w-0 items-center gap-2">
        <span class="shrink-0 font-medium text-foreground">GB300 queue</span>
        <span class={cn('shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px]', badge().cls)}>
          {badge().label}
        </span>
        <span class="min-w-0 truncate font-mono text-muted-foreground">{detail()}</span>
      </div>
      <div class="flex min-w-0 shrink-0 flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[10px] text-muted-foreground">
        <span class="shrink-0">{props.queue.queuedCount} queued</span>
        <Show when={lastFailed()}>
          {(f) => (
            <span class="min-w-0 break-all text-error">
              · last {f().id} failed
              {f().result?.reason ? ` (${f().result!.reason})` : ''}
            </span>
          )}
        </Show>
      </div>
    </div>
  )
}

function ResultsSurface() {
  const summary = useAction(SummaryAction, null, { every: 10_000, focus: true })
  const queueStatus = useAction(QueueStatusAction, null, {
    every: 5_000,
    focus: true,
    onError: () => {},
  })
  const filterState = useExtensionUiState('filter', 'all')
  const [selected, setSelected] = useExtensionUiState<string | null>('selected', null)
  const latestMdOpen = useExtensionUiState('latestMdOpen', false)

  const receipts = createMemo(() => summary.data()?.receipts ?? [])
  const filtered = createMemo(() => receipts().filter((r) => matchesFilter(r, filterState[0]())))
  const selectedFile = createMemo(() => {
    const cur = selected()
    const list = filtered()
    return cur && list.some((r) => r.file === cur) ? cur : (list[0]?.file ?? null)
  })
  const selectedReceipt = createMemo(() => {
    const file = selectedFile()
    return file ? receipts().find((r) => r.file === file) : undefined
  })
  const latestHbm = createMemo(() => receipts().find((r) => r.gb300FreeGib !== null) ?? null)
  const activeBlockers = createMemo(() => {
    const d = summary.data()
    if (!d) return [] as string[]
    const out: string[] = []
    const push = (src: string, items: string[]) => {
      for (const b of items) {
        const entry = `${b} (${src})`
        if (!out.includes(entry)) out.push(entry)
      }
    }
    if (d.latestRealModel) push(d.latestRealModel.file, d.latestRealModel.blockers)
    if (d.latestAgentEval) push(d.latestAgentEval.file, d.latestAgentEval.blockers)
    const newest = d.receipts[0]
    if (
      newest &&
      (newest.status === 'fail' ||
        newest.status === 'timeout' ||
        (newest.status === 'partial' && newest.blockers.length > 0))
    ) {
      push(newest.file, newest.blockers.length ? newest.blockers : [`${newest.label} (${newest.status})`])
    }
    for (const r of d.receipts) {
      if (r.kind === 'malformed') push(r.file, r.blockers)
    }
    return out
  })

  return (
    <>
      <Header />
      <div class="flex min-h-0 min-w-0 flex-1 overflow-x-hidden">
        <div class="flex min-h-0 min-w-0 flex-1 flex-col md:flex-row">
          <nav
            aria-label="Receipt history"
            class="flex max-h-56 w-full min-w-0 shrink-0 flex-col border-b border-border/70 bg-sidebar md:max-h-none md:w-72 md:border-r md:border-b-0"
          >
          <div class="flex items-center justify-between gap-2 border-b border-border/70 px-3 py-2">
            <div class="min-w-0">
              <div class="text-[12px] font-medium text-foreground">Receipts</div>
              <div class="font-mono text-[10px] text-muted-foreground">
                {receipts().length} JSON
                <Show when={summary.data()?.scannedAtMs}>
                  {(ts) => ` · ${formatAgo(ts(), undefined, { ago: true })}`}
                </Show>
              </div>
            </div>
            <Button
              aria-label="Refresh results"
              onClick={() => {
                void summary.refetch()
                void queueStatus.refetch()
              }}
              size="sm"
              variant="ghost"
            >
              <RefreshCwIcon class={cn('size-3.5', summary.loading() && 'animate-spin')} />
            </Button>
          </div>

          <div class="overflow-x-auto border-b border-border/70 px-2 py-1.5">
            <SegmentedControl aria-label="Filter receipts" bind={filterState} class="w-full justify-between">
              <For each={FILTERS} keyed={(f) => f.value}>
                {(f) => (
                  <SegmentedControlItem aria-label={f().aria} value={f().value}>
                    {f().label}
                  </SegmentedControlItem>
                )}
              </For>
            </SegmentedControl>
          </div>

          <div class="min-h-0 flex-1 overflow-y-auto py-1">
            <Show when={summary.loading() && !summary.data()}>
              <p class="px-3 py-2 font-mono text-[11px] text-muted-foreground">Loading…</p>
            </Show>
            <Show when={summary.error()}>
              {(err) => <p class="px-3 py-2 font-mono text-[11px] text-error">Error: {String(err())}</p>}
            </Show>
            <Show when={summary.data() && filtered().length === 0}>
              <p class="px-3 py-4 text-[12px] text-muted-foreground">
                {receipts().length === 0 ? 'No JSON receipts in results/ yet.' : 'No receipts match this filter.'}
              </p>
            </Show>
            <For each={filtered()} keyed={(r) => r.file}>
              {(r) => (
                <Button
                  aria-label={`Inspect receipt ${r().file}`}
                  class={cn(
                    'block h-auto w-full rounded-none px-3 py-2 text-left font-normal whitespace-normal hover:bg-accent/60',
                    r().file === selectedFile() && 'bg-accent',
                  )}
                  onClick={() => setSelected(r().file)}
                  size={null}
                  variant={null}
                >
                  <div class="flex items-center justify-between gap-2">
                    <span class="truncate text-[12px] font-medium text-foreground">{r().label}</span>
                    <span class={cn('shrink-0 rounded border px-1 font-mono text-[10px]', statusTone(r().status))}>
                      {r().status}
                    </span>
                  </div>
                  <div class="mt-0.5 flex items-center justify-between gap-2 font-mono text-[10px] text-muted-foreground">
                    <span class="truncate">{r().file}</span>
                    <span class="shrink-0">
                      {r().timestampMs ? formatAgo(r().timestampMs!) : KIND_LABEL[r().kind]}
                    </span>
                  </div>
                </Button>
              )}
            </For>
          </div>
        </nav>

        <main class="min-w-0 flex-1 overflow-x-hidden overflow-y-auto px-4 py-4 md:px-6 md:py-5">
          <div class="mx-auto min-w-0 max-w-4xl space-y-5">
            <section class="space-y-3">
              <div class="flex flex-wrap items-baseline justify-between gap-2">
                <h1 class="text-[15px] font-medium text-foreground">DeepSeek-V4.1-Flash-1017 · GB300 Results</h1>
                <span class="font-mono text-[11px] text-muted-foreground">Read-only · C=1, 4, 6, 8 full-model TPS</span>
              </div>

              <Show when={!queueStatus.error() && queueStatus.data()}>
                {(q) => <QueueStatusBanner queue={q()} />}
              </Show>

              <Show when={summary.data() && !summary.data()!.latestRealModel}>
                <div class="flex items-start gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-[12px] text-warning">
                  <TriangleAlertIcon class="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    No new real full-model cycle yet. SM103 Probe, Mock, worktree-setup, and terminal-bench
                    smoke receipts are never counted as real full-model TPS.
                  </span>
                </div>
              </Show>

              <Show
                when={summary.data()?.latestRealModel || (summary.data()?.baselines.length ?? 0) > 0}
                fallback={
                  <div class="rounded-md border border-border/70 bg-card px-3 py-3 text-[12px] text-muted-foreground">
                    No full-model sweeps or historical baselines found in <code class="font-mono">results/</code> yet.
                  </div>
                }
              >
                <div class="space-y-1.5">
                  <div class="overflow-x-auto rounded-md border border-border/70 bg-card">
                    <table class="w-full border-collapse text-left">
                      <thead class="border-b border-border/70 bg-muted/50 font-mono text-[11px] text-muted-foreground">
                        <tr>
                          <th class="px-3 py-1.5 font-medium">Run / Baseline</th>
                          <For each={CONCURRENCIES} keyed={(c) => c}>
                            {(c) => <th class="px-2.5 py-1.5 font-medium">C={c()}</th>}
                          </For>
                        </tr>
                      </thead>
                      <tbody class="divide-y divide-border/60 text-[12px]">
                        <tr>
                          <td class="px-3 py-2 align-top">
                            <div class="font-medium text-foreground">Latest full-model</div>
                            <div class="font-mono text-[10px] text-muted-foreground">
                              {summary.data()?.latestRealModel?.file ?? 'not run yet'}
                            </div>
                          </td>
                          <For each={CONCURRENCIES} keyed={(c) => c}>
                            {(c) => (
                              <SweepCell point={pointAt(summary.data()?.latestRealModel?.realModelSweep ?? [], c())} />
                            )}
                          </For>
                        </tr>
                        <For each={summary.data()?.baselines} keyed={(b) => b.file}>
                          {(b) => (
                            <tr>
                              <td class="px-3 py-2 align-top">
                                <div class="flex items-center gap-1.5">
                                  <span class="font-medium text-foreground">{b().name}</span>
                                  <Show when={b().historical}>
                                    <span class="rounded border border-warning/30 bg-warning/10 px-1 font-mono text-[10px] text-warning">
                                      Historical
                                    </span>
                                  </Show>
                                </div>
                                <div class="font-mono text-[10px] text-muted-foreground">{b().file}</div>
                              </td>
                              <For each={CONCURRENCIES} keyed={(c) => c}>
                                {(c) => <SweepCell point={pointAt(b().sweep, c())} />}
                              </For>
                            </tr>
                          )}
                        </For>
                      </tbody>
                    </table>
                  </div>
                  <Show when={(summary.data()?.baselines.length ?? 0) > 0}>
                    <p class="text-[11px] text-muted-foreground">
                      Historical reported baselines — not newly validated for correctness, quality, or full context.
                    </p>
                  </Show>
                </div>
              </Show>

              <div class="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                <div class="rounded-md border border-border/70 bg-card px-3 py-2">
                  <div class="text-[11px] text-muted-foreground">Quality / Coherence</div>
                  <div class="mt-0.5 text-[12px] text-foreground">
                    {summary.data()?.latestRealModel?.qualitySummary ??
                      summary.data()?.latestAgentEval?.qualitySummary ??
                      'not run'}
                  </div>
                </div>
                <div class="rounded-md border border-border/70 bg-card px-3 py-2">
                  <div class="text-[11px] text-muted-foreground">Context / KV</div>
                  <div class="mt-0.5 font-mono text-[12px] text-foreground">
                    {summary.data()?.latestRealModel?.contextKvValidation ?? 'not recorded'}
                  </div>
                </div>
                <div class="rounded-md border border-border/70 bg-card px-3 py-2">
                  <div class="text-[11px] text-muted-foreground">GB300 HBM (last recorded)</div>
                  <div class="mt-0.5 font-mono text-[12px] text-foreground">
                    <Show when={latestHbm()} fallback="not recorded">
                      {(h) => (
                        <>
                          <div>
                            {h().gb300FreeGib!.toFixed(1)}
                            {h().gb300TotalGib != null ? ` / ${h().gb300TotalGib!.toFixed(1)}` : ''} GiB free
                          </div>
                          <div class="truncate text-[10px] text-muted-foreground">
                            {h().file}
                            {h().timestampMs ? ` · ${formatAgo(h().timestampMs!, undefined, { ago: true })}` : ''}
                          </div>
                        </>
                      )}
                    </Show>
                  </div>
                </div>
                <div class="rounded-md border border-border/70 bg-card px-3 py-2">
                  <div class="text-[11px] text-muted-foreground">Active blockers</div>
                  <div class={cn('mt-0.5 text-[12px]', activeBlockers().length > 0 ? 'text-error' : 'text-muted-foreground')}>
                    {activeBlockers().length > 0
                      ? `${activeBlockers().length} active · ${activeBlockers()[0]}`
                      : receipts().length === 0
                        ? 'no receipts yet'
                        : 'none reported'}
                  </div>
                </div>
              </div>

              <Show when={summary.data()?.latestMd}>
                {(md) => (
                  <Collapsible bind={latestMdOpen} class="rounded-md border border-border/70 bg-card px-3 py-2">
                    <CollapsibleTrigger
                      aria-label="Toggle results/latest.md"
                      class="flex w-full items-center justify-between gap-2 text-left"
                    >
                      <span class="flex min-w-0 items-center gap-1.5 text-[12px]">
                        <ChevronRightIcon
                          class={cn('size-3.5 shrink-0 text-muted-foreground transition-transform', latestMdOpen[0]() && 'rotate-90')}
                        />
                        <FileTextIcon class="size-3.5 shrink-0 text-muted-foreground" />
                        <span class="font-mono text-foreground">results/latest.md</span>
                        <Show when={md().firstHeading}>
                          {(h) => <span class="truncate text-muted-foreground">· {h()}</span>}
                        </Show>
                      </span>
                      <span class="flex shrink-0 items-center gap-2 font-mono text-[10px]">
                        <span
                          class={cn(
                            'rounded border px-1.5 py-0.5',
                            md().isRealModelResult
                              ? 'border-border/70 bg-muted text-muted-foreground'
                              : 'border-warning/30 bg-warning/10 text-warning',
                          )}
                        >
                          {md().kindHint}
                        </span>
                        <span class="text-muted-foreground">{formatAgo(md().mtimeMs, undefined, { ago: true })}</span>
                      </span>
                    </CollapsibleTrigger>
                    <CollapsibleContent class="mt-2">
                      <pre class="max-h-72 overflow-auto rounded border border-border/70 bg-terminal p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-foreground/90">
                        {md().text}
                      </pre>
                    </CollapsibleContent>
                  </Collapsible>
                )}
              </Show>
            </section>

            <Show keyed when={selectedFile()}>
              {(file) => <ReceiptInspector file={file} receipt={selectedReceipt()} />}
            </Show>
          </div>
        </main>
        </div>

        <div class="hidden lg:flex">
          <Dock>
            <Conversation variant="dock" />
          </Dock>
        </div>
      </div>
      <StatusLine />
    </>
  )
}

export default defineWebExtension({
  surfaces: [
    {
      id: 'results',
      title: 'Results',
      order: 20,
      icon: GaugeIcon,
      description: 'DeepSeek-V4.1-Flash GB300 autoresearch throughput, baselines, and receipts',
      component: ResultsSurface,
    },
  ],
})
